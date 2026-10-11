# -*- coding: utf-8 -*-
"""网络 AI（net_ai/gomoku_ai.py）的协议与权重一致性回归。

覆盖：按路径加载、返回合法着法、同局面可复现、遵守时间预算、权重哈希与 MANIFEST 一致。
"""
import hashlib
import json
import time
import unittest
from pathlib import Path

import numpy as np

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False

NET_DIR = Path(__file__).resolve().parents[1] / "net_ai"
AI_PATH = NET_DIR / "gomoku_ai.py"
MANIFEST = NET_DIR / "MANIFEST.json"


@unittest.skipUnless(HAS_TORCH, "torch not available")
@unittest.skipUnless(AI_PATH.is_file() and (NET_DIR / "model.pt").is_file(),
                     "net_ai weights not present")
class NetAIProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from assignment1.ai_runner import load_ai
        cls.cls, cls.name = load_ai(str(AI_PATH))

    def test_loads_with_name(self):
        self.assertEqual(self.name, "net-pilot07-u5000")

    def test_weights_match_manifest(self):
        digest = hashlib.sha256((NET_DIR / "model.pt").read_bytes()).hexdigest()
        self.assertEqual(digest, json.loads(MANIFEST.read_text(encoding="utf8"))["weights"]["sha256"])

    def test_empty_board_move_is_legal_and_repeatable(self):
        ai = self.cls(1, 5, 3)
        board = [[0] * 5 for _ in range(5)]
        first = ai.get_move(board, None, 1.0)
        self.assertEqual(len(first), 2)
        r, c = first
        self.assertTrue(0 <= r < 5 and 0 <= c < 5)
        self.assertEqual(ai.get_move(board, None, 1.0), first, "同局面应可复现")

    def test_respects_time_budget(self):
        ai = self.cls(2, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        board[7][7], board[7][8] = 1, 2
        started = time.perf_counter()
        move = ai.get_move(board, (7, 8), 0.3)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 3.0, "0.3s 预算不应超时到 3s")
        self.assertTrue(0 <= move[0] < 15 and 0 <= move[1] < 15)
        self.assertEqual(board[move[0]][move[1]], 0, "不能落在已占用点")

    def test_returns_immediate_win_when_available(self):
        # 黑方在 (7,3)-(7,6) 已连四（K=5），两端空：必须直接走成五连胜，而不是慢慢搜。
        ai = self.cls(1, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        for c in (3, 4, 5, 6):
            board[7][c] = 1
        board[8][8] = 2
        move = ai.get_move(board, (8, 8), 1.0)
        self.assertIn(move, [(7, 2), (7, 7)], "战术检查应给出一步胜")
        info = ai.last_search_info or {}
        self.assertEqual(info.get("root_tactic"), "immediate_win")

    def test_blocks_unique_threat(self):
        # 黑方四连但一端已被白子占住 → 唯一成五点，白方必须挡。
        ai = self.cls(2, 15, 5)
        board = [[0] * 15 for _ in range(15)]
        for c in (3, 4, 5, 6):
            board[7][c] = 1
        board[7][2] = 2
        move = ai.get_move(board, (7, 6), 1.0)
        self.assertEqual(move, (7, 7), "应挡住唯一成五点")
        info = ai.last_search_info or {}
        self.assertEqual(info.get("root_tactic"), "forced_block")


if __name__ == "__main__":
    unittest.main()
