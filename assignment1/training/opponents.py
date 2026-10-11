# -*- coding: utf-8 -*-
"""简单对手池：当前 / 历史 / B1 抽样与版本固定。

规则（TRAINING_IMPLEMENTATION_PLAN.md §4）：

- 起始比例 self/history/B1 = 0.70/0.20/0.10，可调。
- 历史池为空时把 history 份额转给 self，绝不静默转给 B1。
- 历史池内均匀抽取；每局抽一次。
- 历史池只加入通过评估晋级的快照，文件保持不可变（按内容哈希引用）。
- 若 accepted 也在历史清单中，采样时排除，避免放大 self 比例。
- 后台双循环默认关闭；本模块只提供清理作业接口与 manifest 字段。
"""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path

from ..gomoku_ai import BLACK, WHITE
from .config import ConfigError


class PoolError(RuntimeError):
    pass


class HistoryEntry:
    __slots__ = ("checkpoint_id", "path", "sha256", "n", "k", "created_update")

    def __init__(self, checkpoint_id, path, sha256, n, k, created_update):
        self.checkpoint_id = checkpoint_id
        self.path = str(path)
        self.sha256 = sha256
        self.n = int(n)
        self.k = int(k)
        self.created_update = int(created_update)

    def to_dict(self):
        return {"checkpoint_id": self.checkpoint_id, "path": self.path,
                "sha256": self.sha256, "n": self.n, "k": self.k,
                "created_update": self.created_update}


class OpponentPool:
    def __init__(self, cfg, *, self_version=None, history=None):
        self.self_version = self_version
        self.b1_path = str(Path(cfg["b1_path"]))
        self.pool_max = int(cfg["history_pool_max"])
        self.add_interval = int(cfg["history_add_interval"])
        # 同源教练：只在最新 top_n 个晋级快照里抽（0 = 旧行为，全池均匀）。
        # 均匀抽会让平均教练落后很多代 → 白方拿不到"被强手惩罚"的学习信号。
        self.history_recent_top_n = int(cfg.get("history_recent_top_n", 0) or 0)
        # 学生执白概率（仅非自对弈局；0.5 = 旧行为，严格交替）。
        self.self_white_prob = float(cfg.get("self_white_prob", 0.5))
        w = {"self": float(cfg["self"]), "history": float(cfg["history"]),
             "b1": float(cfg["b1"])}
        self.weights = w
        self.history: list[HistoryEntry] = list(history or [])
        self.league_enabled = False
        self.league_keep_top_n = 0

    # ---- 历史池维护 ----
    def add_history(self, entry, *, update_step):
        if self.add_interval > 1 and update_step % self.add_interval:
            return False
        if any(h.checkpoint_id == entry.checkpoint_id for h in self.history):
            return False
        self.history.append(entry)
        if len(self.history) > self.pool_max:
            # 淘汰最旧；B1 永久在池外，不参与淘汰
            self.history.sort(key=lambda h: h.created_update)
            self.history = self.history[-self.pool_max:]
        return True

    def manifest(self):
        return {"pool_max": self.pool_max, "weights": dict(self.weights),
                "history_recent_top_n": self.history_recent_top_n,
                "self_white_prob": self.self_white_prob,
                "entries": [h.to_dict() for h in self.history]}

    # ---- 抽样 ----
    def _effective_weights(self):
        w = dict(self.weights)
        if not self.history:
            w["self"] += w["history"]
            w["history"] = 0.0
        return w

    def sample(self, rng: random.Random, *, current_checkpoint_id=None):
        """返回对手描述 dict：{kind, model_id, path, sha256, n, k, side?}。"""
        w = self._effective_weights()
        kinds = ["self", "history", "b1"]
        total = sum(w[k] for k in kinds)
        if total <= 0:
            raise PoolError("no opponent weight available")
        r = rng.random() * total
        pick = "self"
        for k in kinds:
            if r < w[k]:
                pick = k
                break
            r -= w[k]
        if pick == "history":
            pool = [h for h in self.history
                    if h.checkpoint_id != current_checkpoint_id]
            if pool and self.history_recent_top_n > 0:
                pool = sorted(pool, key=lambda h: h.created_update)[-self.history_recent_top_n:]
            if not pool:
                pick = "self"
            else:
                entry = rng.choice(pool)
                return {"kind": "history", "checkpoint_id": entry.checkpoint_id,
                        "path": entry.path, "sha256": entry.sha256,
                        "n": entry.n, "k": entry.k}
        if pick == "b1":
            return {"kind": "b1", "path": self.b1_path, "checkpoint_id": "B1"}
        return {"kind": "self", "checkpoint_id": current_checkpoint_id}


def choose_self_side(rng: random.Random, self_white_prob: float, index: int):
    """非自对弈局里学生执哪一方。

    ``self_white_prob == 0.5`` 时保持旧的严格交替（index 偶数执黑），旧配置逐局一致；
    偏离 0.5 时按概率抽，用来给较弱的白方更多练习机会。
    """
    prob = float(self_white_prob)
    if prob == 0.5:
        return BLACK if index % 2 == 0 else WHITE
    return WHITE if rng.random() < prob else BLACK


def load_b1_class(path):
    """按路径加载课程 B1 的 GomokuAI 类（不依赖工作目录）。"""
    path = Path(path).resolve()
    if not path.is_file():
        raise PoolError(f"B1 AI not found: {path}")
    name = f"_training_b1_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PoolError(f"cannot load B1 from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "GomokuAI", None)
    if cls is None:
        raise PoolError("B1 module has no GomokuAI class")
    return cls
