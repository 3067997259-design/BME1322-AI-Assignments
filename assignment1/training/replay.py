# -*- coding: utf-8 -*-
"""有界回放缓存：来源分层采样、容量淘汰与坏样本隔离。

- 容量以“局面的 position 数”计；超过上限按加入顺序淘汰最旧分片。
- 来源分层：按 self / matchup / teacher 的目标比例抽取；某层为空时按可用层重归一化。
- 隔离：可疑/故障分支分片移入 quarantine/ 并停止采样，但保留文件供排查。
- 回滚：按 checkpoint 记录的 shard 索引精确保留；不能只恢复网络而保留故障数据。

内存中以 float16 保存 state 以降低占用，采样时转回 float32。
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np

from .samples import SHARD_SCHEMA, SampleError, verify_shard, write_shard
from .encoding import transform_board, transform_mask, transform_action

_HALF = np.float16
_SOURCES = ("self", "matchup", "teacher", "endgame")


class ReplayError(RuntimeError):
    pass


class _Shard:
    __slots__ = ("file", "sha256", "count", "sources", "checkpoint_id",
                 "states", "pis", "actions", "zs", "meta", "source_idx")

    def __init__(self, entry, arrays, checkpoint_id, meta):
        self.file = entry["file"]
        self.sha256 = entry["sha256"]
        self.count = entry["count"]
        self.sources = dict(entry.get("sources", {}))
        self.checkpoint_id = checkpoint_id
        self.states = arrays["states"]
        self.pis = arrays["pis"]
        self.actions = arrays["actions"]
        self.zs = arrays["zs"]
        self.meta = meta
        self.source_idx = {}
        for j, m in enumerate(meta):
            self.source_idx.setdefault(m["source"], []).append(j)


class ReplayBuffer:
    def __init__(self, capacity_positions, *, default_source_weights=None, on_evict=None,
                 augment_d4=False):
        self.capacity = int(capacity_positions)
        self.shards: list[_Shard] = []
        self._by_sha = {}
        self.on_evict = on_evict
        self.isolated: list[dict] = []
        self.default_source_weights = dict(default_source_weights or {})
        self.augment_d4 = augment_d4

    # ---- 写入 ----
    @property
    def total_positions(self):
        return sum(s.count for s in self.shards)

    def save_and_add(self, shard_dir, samples, *, checkpoint_id, name_hint="shard"):
        """把样本写成已发布分片并加入缓存；返回 manifest 条目。"""
        shard_dir = Path(shard_dir)
        entry = write_shard(shard_dir, samples, name_hint=name_hint)
        self.add_shard(shard_dir / entry["file"], entry, checkpoint_id=checkpoint_id)
        return entry

    def add_shard(self, path, entry, *, checkpoint_id):
        path = Path(path)
        if entry["sha256"] in self._by_sha:
            return
        count, sources = verify_shard(path)
        if count != entry["count"]:
            raise ReplayError(f"shard count mismatch for {path.name}")
        with np.load(path, allow_pickle=False) as data:
            arrays = {
                "states": np.asarray(data["states"], dtype=_HALF),
                "pis": np.asarray(data["pis"], dtype=np.float32),
                "actions": np.asarray(data["actions"], dtype=np.int64),
                "zs": np.asarray(data["zs"], dtype=np.float32),
            }
            meta = json.loads(str(data["meta_json"]))
        if arrays["states"].shape[0] != count:
            raise ReplayError("shard state count mismatch")
        # Checkpoint indexes omit source counts; rebuild them from verified data.
        shard = _Shard({**entry, "sources": sources}, arrays, checkpoint_id, meta)
        self.shards.append(shard)
        self._by_sha[entry["sha256"]] = shard
        self._enforce_capacity()
        return shard

    def _enforce_capacity(self):
        while self.total_positions > self.capacity and self.shards:
            evicted = self.shards.pop(0)
            self._by_sha.pop(evicted.sha256, None)
            if self.on_evict:
                self.on_evict(evicted.file)

    # ---- 隔离与回滚 ----
    def quarantine(self, sha256, quarantine_dir):
        """按哈希隔离：分片在内存中时移除，文件（若仍在活动目录）移入隔离目录。"""
        shard = self._by_sha.get(sha256)
        if shard is not None:
            self.shards.remove(shard)
            self._by_sha.pop(sha256, None)
            self.isolated.append({"file": shard.file, "sha256": sha256,
                                  "checkpoint_id": shard.checkpoint_id})
            return self._move_file(shard.file, quarantine_dir)
        return False

    def _move_file(self, filename, quarantine_dir):
        quarantine_dir = Path(quarantine_dir)
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        src = quarantine_dir.parent / filename
        dst = quarantine_dir / filename
        if src.exists():
            shutil.move(str(src), str(dst))
            return True
        return dst.exists()

    def snapshot_index(self):
        return [{"file": s.file, "sha256": s.sha256, "count": s.count,
                 "checkpoint_id": s.checkpoint_id} for s in self.shards]

    def retain_only(self, sha256_set):
        """回滚：只保留给定哈希的分片，返回被移除的分片信息（含文件名）。

        返回的每个元素形如 ``{"file","sha256","checkpoint_id"}``，调用方据此把
        文件移动到 quarantine；即使 keep 为空也会清空内存，绝不跳过清理。
        """
        keep = set(sha256_set)
        dropped = [s for s in self.shards if s.sha256 not in keep]
        self.shards = [s for s in self.shards if s.sha256 in keep]
        self._by_sha = {s.sha256: s for s in self.shards}
        return [{"file": s.file, "sha256": s.sha256,
                 "checkpoint_id": s.checkpoint_id} for s in dropped]

    def quarantine_files(self, dropped, quarantine_dir):
        """把回滚移除的分片文件移入隔离目录；按文件名移动，不依赖内存索引。"""
        moved = []
        for item in dropped:
            if self._move_file(item["file"], quarantine_dir):
                moved.append(item["file"])
            self.isolated.append({"file": item["file"], "sha256": item["sha256"],
                                  "checkpoint_id": item.get("checkpoint_id")})
        return moved

    # ---- 采样 ----
    def source_counts(self):
        counts = {src: 0 for src in _SOURCES}
        for s in self.shards:
            for src, n in s.sources.items():
                counts[src] = counts.get(src, 0) + n
        return counts

    def sample_batch(self, batch_size, rng, *, source_weights=None):
        """按来源分层抽取 batch_size 条样本，返回训练批次 dict。"""
        if self.total_positions <= 0:
            raise ReplayError("replay buffer is empty")
        counts = self.source_counts()
        if source_weights is not None:
            weights = dict(source_weights)
        elif self.default_source_weights:
            weights = dict(self.default_source_weights)
        else:
            weights = {k: 1.0 for k in counts if counts[k] > 0}
        available = {k: counts.get(k, 0) for k in weights
                     if counts.get(k, 0) > 0 and weights[k] > 0}
        if not available:
            # 指定层为空时回退到全部可用层
            available = {k: v for k, v in counts.items() if v > 0}
            weights = {k: 1.0 for k in available}
        total_w = sum(weights[k] for k in available)
        probs = {k: weights[k] / total_w for k in available}
        # 每个来源的 (shard, local_index) 候选
        pools = {k: [] for k in available}
        for shard in self.shards:
            for src, n in shard.sources.items():
                if src in pools and n > 0:
                    pools[src].append((shard, n))
        srcs = list(probs)
        chosen_src = rng.choice(srcs, size=batch_size, p=[probs[k] for k in srcs])

        idx_states, idx_pis, idx_actions, idx_zs = [], [], [], []
        policy_mask = np.zeros(batch_size, dtype=bool)
        value_mask = np.zeros(batch_size, dtype=bool)
        meta = []
        for i, src in enumerate(chosen_src):
            pool = pools[src]
            if not pool:
                # 该来源在本批内被抽到但实际为空（并发隔离）：退化为可用其他层
                pool = [p for s in pools.values() for p in s]
            sizes = np.asarray([count for _, count in pool], dtype=np.float64)
            shard, n = pool[int(rng.choice(len(pool), p=sizes/sizes.sum()))]
            offsets = shard.source_idx.get(src) or list(range(shard.count))
            local = offsets[int(rng.integers(len(offsets)))]
            state = shard.states[local].astype(np.float32, copy=True)
            pi = shard.pis[local].copy()
            action = int(shard.actions[local])
            m = dict(shard.meta[local])
            if self.augment_d4:
                sym = int(rng.integers(8)); board_n = m['n']
                for channel in range(5):
                    state[channel, :board_n, :board_n] = transform_board(
                        state[channel, :board_n, :board_n], board_n, sym)
                pi = transform_mask(pi, board_n, sym)
                action = transform_action(action, board_n, sym)
                m['augmentation_symmetry'] = sym
            idx_states.append(state)
            idx_pis.append(pi)
            idx_actions.append(action)
            idx_zs.append(float(shard.zs[local]))
            meta.append(m)
            kind = m["policy_target_kind"]
            has_pi = kind != "none" and float(shard.pis[local].sum()) > 0.0
            policy_mask[i] = has_pi
            value_mask[i] = np.isfinite(shard.zs[local])
        return {
            "states": np.stack(idx_states).astype(np.float32),
            "pis": np.stack(idx_pis).astype(np.float32),
            "actions": np.asarray(idx_actions, dtype=np.int64),
            "zs": np.asarray(idx_zs, dtype=np.float32),
            "policy_mask": policy_mask,
            "value_mask": value_mask,
            "meta": meta,
        }
