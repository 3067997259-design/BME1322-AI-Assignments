# -*- coding: utf-8 -*-
"""把训练好的网络作为竞技协议 AI（``GomokuAI``）。

协议（与 ``gomoku_ai.py`` 一致，``vendor/arena.py`` 按路径加载）：

    class GomokuAI:
        def __init__(self, player_id, board_size, win_length)
        def get_move(self, board, last_opponent_move, time_limit) -> (r, c)

用法（仓库根目录）：

    python assignment1/vendor/arena.py assignment1/net_ai/gomoku_ai.py assignment1/gomoku_ai.py \
        --board 9 --win 4 --time 1.0 --games 2 --quiet

依赖：torch + numpy（评测环境允许时）。权重是同目录的 ``model.pt``，来源与哈希见
``MANIFEST.json``。搜索/编码/网络实现**直接复用** ``assignment1/training/`` 下已测试的模块，
不在此文件里复制一份，避免与训练时的语义漂移。
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent


def _find_repo_root() -> Path:
    for base in (_HERE, *_HERE.parents):
        if (base / "assignment1" / "training" / "puct.py").is_file():
            return base
    raise RuntimeError(
        f"找不到仓库根（应在其中找到 assignment1/training/puct.py）；当前文件位于 {_HERE}")


_ROOT = _find_repo_root()
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from assignment1.training.encoding import action_to_rc, legal_action_mask  # noqa: E402
from assignment1.training.evaluator import Evaluator, ModelRegistry, SearchAdapter  # noqa: E402
from assignment1.training.puct import search  # noqa: E402

NAME = "net-pilot09-u2802"
WEIGHTS = _HERE / "model.pt"

# 决策在软截止前完成，给返回与裁判调度留余量（与 gomoku_ai.py 同策略）。
SOFT_FRACTION = 0.90
# 上限；实际由 time_limit 决定停在哪一步（实测对固定对手约 128 模拟即饱和）。
MAX_SIMULATIONS = 512
C_PUCT = 1.5
MAX_NODES = 20000
BATCH_EVAL = True
BATCH_LEAVES = 8

_CACHE: dict = {}


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _adapter(device: str):
    """按 (权重路径, 设备) 缓存：同一进程内多局复用，避免每局重新读盘。"""
    key = (str(WEIGHTS), device)
    cached = _CACHE.get(key)
    if cached is None:
        if not WEIGHTS.is_file():
            raise FileNotFoundError(f"缺少权重文件: {WEIGHTS}")
        registry = ModelRegistry(device=device)
        registry.load(str(WEIGHTS), model_id=NAME)
        cached = SearchAdapter(Evaluator(registry), NAME)
        _CACHE[key] = cached
    return cached


class GomokuAI:
    """网络版 AI。每局由裁判新建实例；权重与推理缓存跨实例复用。"""

    NAME = NAME

    def __init__(self, player_id, board_size, win_length):
        if any(isinstance(v, bool) or not isinstance(v, int)
               for v in (player_id, board_size, win_length)):
            raise ValueError("player_id, board_size and win_length must be integers")
        if player_id not in (1, 2) or not 3 <= win_length <= board_size:
            raise ValueError("invalid player or N/K configuration")
        self.player_id = int(player_id)
        self.board_size = int(board_size)
        self.win_length = int(win_length)
        self.device = _device()
        self.last_search_info = None
        self._adapter = _adapter(self.device)
        _warmup_once()

    # ------------------------------------------------------------------ 决策
    def get_move(self, board, last_opponent_move, time_limit):
        grid = np.asarray(board, dtype=np.int8)
        n, k = self.board_size, self.win_length
        legal = legal_action_mask(grid, n)
        if not legal.any():
            raise ValueError("no legal move on board")
        budget = max(0.02, float(time_limit) * SOFT_FRACTION)
        # 用局面内容定种，保证同一局面可复现；平局打破不引入随机漂移。
        seed = int.from_bytes(
            hashlib.sha256(grid.tobytes() + bytes([self.player_id, n, k])).digest()[:4], "big")
        started = time.perf_counter()
        try:
            result = search(grid, self.player_id, n, k, self._adapter,
                            simulations=MAX_SIMULATIONS, c_puct=C_PUCT,
                            temperature=0.0, add_noise=False,
                            tactical_checks=True, max_nodes=MAX_NODES,
                            time_limit_s=budget,
                            batch_eval=BATCH_EVAL, batch_leaves=BATCH_LEAVES,
                            rng=np.random.default_rng(seed))
            action = int(result.action)
            info = dict(result.stats or {})
            info.update({"decision": result.decision, "visits": int(result.visits.sum()),
                         "complete": bool(result.complete),
                         "elapsed_s": time.perf_counter() - started})
        except Exception as exc:  # noqa: BLE001 - 任何异常都必须给出合法着法
            action = int(np.flatnonzero(legal)[0])
            info = {"decision": "exception_fallback", "error": repr(exc),
                    "elapsed_s": time.perf_counter() - started}
        if not legal[action]:
            action = int(np.flatnonzero(legal)[0])
            info["decision"] = "illegal_fallback"
        r, c = action_to_rc(action)
        self.last_search_info = info
        return (int(r), int(c))


def _warmup():
    """预热：让首次 get_move 不承担 CUDA/权重加载的延迟。"""
    device = _device()
    adapter = _adapter(device)
    board = np.zeros((5, 5), dtype=np.int8)
    search(board, 1, 5, 3, adapter, simulations=2, temperature=0.0,
           tactical_checks=False, time_limit_s=5.0)


_WARMED = False


def _warmup_once():
    global _WARMED
    if not _WARMED:
        _warmup()
        _WARMED = True


if __name__ == "__main__":  # 便于手工自检：python gomoku_ai.py
    _warmup()
    ai = GomokuAI(1, 5, 3)
    print(json.dumps({"name": NAME, "device": ai.device,
                      "move": ai.get_move([[0] * 5 for _ in range(5)], None, 1.0),
                      "info": ai.last_search_info}, ensure_ascii=False, default=str))
