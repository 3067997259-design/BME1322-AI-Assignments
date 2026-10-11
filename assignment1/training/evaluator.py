# -*- coding: utf-8 -*-
"""批量推理、版本缓存与叶估值接口。

对外接口按 TRAINING_IMPLEMENTATION_PLAN.md §3.2：
``evaluator(states, model_id) -> (合法策略先验, 当前方价值)``。

- 模型按内容哈希缓存（``ModelRegistry``）：文件被替换但路径相同也不会复用错误权重。
- 先验/价值缓存键包含 N/K、棋盘字节、行棋方与模型内容哈希。
- 非法动作在 softmax 前屏蔽；无合法动作时拒绝评估（终局不应进入搜索）。
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .encoding import (NUM_ACTIONS, encode, has_legal, legal_action_mask,
                       masked_softmax)  # re-export: 历史调用方仍可从 evaluator 导入
from .network import build_network, state_dict_hash, ARCH_SCHEMA
from .adapter import SearchAdapter  # noqa: F401  re-export（actor 从 adapter 直接导入）


class ModelHandle:
    def __init__(self, model_id, model, arch, device, content_hash):
        self.model_id = model_id
        self.model = model
        self.arch = arch
        self.device = device
        self.content_hash = content_hash

    def eval_mode(self):
        self.model.eval()


class ModelRegistry:
    """按文件内容哈希缓存已加载模型；也支持从内存模型注册。"""

    def __init__(self, device="cpu", max_models=4):
        self.device = torch.device(device)
        self.max_models = max(1, int(max_models))
        self._by_hash = OrderedDict()
        self._by_id = {}

    def _touch(self, handle):
        self._by_hash.pop(handle.content_hash, None)
        self._by_hash[handle.content_hash] = handle
        while len(self._by_hash) > self.max_models:
            _, evicted = self._by_hash.popitem(last=False)
            # 淘汰内容时同步清理该 handle 的全部别名，避免悬空映射
            for alias, mapped in list(self._by_id.items()):
                if mapped is evicted:
                    del self._by_id[alias]

    def _alias(self, model_id, handle):
        self._by_id[model_id] = handle

    def register(self, model_id, model, arch=None):
        arch = arch or model.arch_config()
        content_hash = state_dict_hash(model)
        handle = ModelHandle(model_id, model, arch, self.device, content_hash)
        handle.model.to(self.device)
        handle.eval_mode()
        self._alias(model_id, handle)
        self._touch(handle)
        return handle

    def load(self, path, model_id=None):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"model file not found: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        model_id = model_id or f"model-{digest[:12]}"
        # 内容复用与 ID 映射分开维护：命中缓存也必须登记新别名
        for handle in self._by_hash.values():
            if handle.content_hash == digest:
                self._alias(model_id, handle)
                self._touch(handle)
                return handle
        payload = torch.load(path, map_location="cpu", weights_only=False)
        arch = payload.get("arch") or {}
        if arch.get("schema") != ARCH_SCHEMA:
            raise ValueError(f"unsupported network arch schema: {arch.get('schema')!r}")
        model = build_network(arch)
        model.load_state_dict(payload["state_dict"])
        handle = ModelHandle(model_id, model, arch, self.device, digest)
        handle.model.to(self.device)
        handle.eval_mode()
        self._alias(model_id, handle)
        self._touch(handle)
        return handle

    def get(self, model_id):
        return self._by_id.get(model_id)


class Evaluator:
    """批量推理 + 有界先验缓存。"""

    def __init__(self, registry, *, cache_size=200000, max_batch=64):
        self.registry = registry
        self.max_batch = max(1, int(max_batch))
        self._cache = OrderedDict()
        self.cache_size = max(0, int(cache_size))
        self.stats = {"batches": 0, "states": 0, "cache_hits": 0}

    # -- 低层：已编码状态批量 --
    def evaluate_encoded(self, encoded, model_id):
        """encoded: (B,5,15,15) float32。返回 (logits (B,225), value (B,))。"""
        handle = self.registry.get(model_id)
        if handle is None:
            raise KeyError(f"unknown model_id: {model_id}")
        arr = np.asarray(encoded, dtype=np.float32)
        if arr.ndim != 4 or arr.shape[1:] != (5, 15, 15):
            raise ValueError(f"expected (B,5,15,15), got {arr.shape}")
        outs_logits = []
        outs_value = []
        for start in range(0, len(arr), self.max_batch):
            chunk = torch.from_numpy(arr[start:start + self.max_batch]).to(handle.device)
            with torch.no_grad():
                logits, value = handle.model(chunk)
            outs_logits.append(logits.detach().cpu().numpy())
            outs_value.append(value.detach().cpu().numpy())
        self.stats["batches"] += 1
        self.stats["states"] += len(arr)
        return (np.concatenate(outs_logits, axis=0),
                np.concatenate(outs_value, axis=0))

    # -- 单状态：返回屏蔽并归一化后的先验与标量价值 --
    def evaluate_state(self, board, player, n, k, model_id, *, use_cache=True):
        return self.evaluate_batch([(board, player, n, k)], model_id,
                                   use_cache=use_cache)[0]

    # -- 批量状态：返回与请求同序的 (priors, value) 列表 --
    def evaluate_batch(self, requests, model_id, *, use_cache=True):
        """requests: [(board, player, n, k), ...]；逐项缓存，仅对未命中项做前向。"""
        handle = self.registry.get(model_id)
        if handle is None:
            raise KeyError(f"unknown model_id: {model_id}")
        results = [None] * len(requests)
        misses = []
        for i, (board, player, n, k) in enumerate(requests):
            mask = legal_action_mask(board, n)
            if not has_legal(mask):
                raise ValueError("cannot evaluate a terminal/full position")
            if use_cache and self.cache_size:
                key = self._cache_key(handle.content_hash, board, player, n, k)
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    self.stats["cache_hits"] += 1
                    results[i] = hit
                    continue
            else:
                key = None
            misses.append((i, board, player, n, k, mask, key))
        if misses:
            encoded = np.stack([encode(b, p, n, k)
                                for _, b, p, n, k, _, _ in misses])
            logits, values = self.evaluate_encoded(encoded, model_id)
            for row, (i, board, player, n, k, mask, key) in enumerate(misses):
                priors = masked_softmax(logits[row], mask)
                result = (priors, float(values[row]))
                results[i] = result
                if key is not None:
                    self._cache[key] = result
                    if len(self._cache) > self.cache_size:
                        self._cache.popitem(last=False)
        return results

    @staticmethod
    def _cache_key(content_hash, board, player, n, k):
        grid = np.asarray(board, dtype=np.int8)
        return (content_hash, n, k, int(player), grid.tobytes())

    def clear_cache(self):
        self._cache.clear()
