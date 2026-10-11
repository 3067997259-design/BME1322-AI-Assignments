# -*- coding: utf-8 -*-
"""test_protocol.py — AI 协议与独立加载测试（PLAN.md §8.1 协议清单）。

覆盖：返回元组/列表与 Python int、首回合 None、先后手两色各 get_move、只读输入
（传入 board 不被修改）、外部工作目录按绝对路径加载、每局新实例、近满盘唯一
空位仍返回合法落点。
"""

import copy
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from assignment1.gomoku_ai import (
    EMPTY, BLACK, WHITE, GomokuAI, legal_moves, winning_moves, is_winning_move,
)

AI_PATH = Path(__file__).resolve().parents[1] / "gomoku_ai.py"


def empty_board(n):
    return [[EMPTY] * n for _ in range(n)]


class ReturnShapeTests(unittest.TestCase):
    def test_returns_pair_of_int(self):
        ai = GomokuAI(BLACK, 9, 4)
        mv = ai.get_move(empty_board(9), None, 5.0)
        self.assertIsInstance(mv, (tuple, list))
        self.assertEqual(len(mv), 2)
        r, c = mv
        self.assertIs(type(r), int)
        self.assertIs(type(c), int)
        self.assertNotIsInstance(r, bool)

    def test_first_move_none_and_center(self):
        # §5.1：空盘取靠中心；首手 last_opponent_move=None
        ai = GomokuAI(BLACK, 15, 5)
        mv = ai.get_move(empty_board(15), None, 5.0)
        self.assertEqual(mv, (7, 7))

    def test_center_even_board_legal(self):
        # 偶数 N 无唯一格点中心：仍返回某个合法空位即可
        ai = GomokuAI(BLACK, 6, 3)
        mv = ai.get_move(empty_board(6), None, 5.0)
        self.assertIn(mv, legal_moves(empty_board(6)))

    def test_both_colors_first_move_legal(self):
        # 黑白双方都能做出一手合法动作（协议：实例按 player_id 构造）
        for color, sz, k in [(BLACK, 5, 3), (WHITE, 9, 5), (BLACK, 15, 5), (WHITE, 7, 7)]:
            ai = GomokuAI(color, sz, k)
            mv = ai.get_move(empty_board(sz), None, 2.0)
            self.assertIn(mv, legal_moves(empty_board(sz)))


class ReadOnlyInputTests(unittest.TestCase):
    def test_board_not_mutated(self):
        b = empty_board(9)
        b[4][4] = BLACK
        snapshot = copy.deepcopy(b)
        ai = GomokuAI(WHITE, 9, 4)
        _ = ai.get_move(b, (4, 4), 5.0)
        self.assertEqual(b, snapshot, "AI 不应修改传入的 board（仅私有副本上搜索）")


class StandaloneLoadTests(unittest.TestCase):
    """从外部工作目录按绝对路径加载，验证不依赖 cwd/包结构（§3.1）。"""

    def _script(self, cwd):
        return f"""
import importlib.util, sys, os
os.chdir({cwd!r})
spec = importlib.util.spec_from_file_location("sa", {str(AI_PATH)!r})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)          # import 时不得启动游戏/进程/窗口
assert hasattr(m, "GomokuAI") and hasattr(m, "NAME")
board = [[0]*5 for _ in range(5)]
mv = m.GomokuAI(1, 5, 3).get_move(board, None, 1.0)
assert isinstance(mv, (tuple, list)) and len(mv) == 2
print("ok", mv)
"""

    def test_load_from_other_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            code = self._script(td)
            out = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, cwd=td, timeout=30)
            self.assertEqual(out.returncode, 0, msg=out.stderr)
            self.assertIn("ok", out.stdout)

    def test_only_stdlib_imports(self):
        # gomoku_ai.py 顶层只应 import 标准库
        src = AI_PATH.read_text(encoding="utf-8")
        bad = [u for u in ("import numpy", "import tkinter", "requests", "torch",
                           "socket", "subprocess") if u in src]
        self.assertFalse(bad, f"gomoku_ai.py 不应包含以下导入: {bad}")

    def test_per_game_new_instance_no_state_leak(self):
        ai1 = GomokuAI(WHITE, 5, 3)
        b = empty_board(5)
        b[2][2] = BLACK
        ai1.get_move(b, (2, 2), 5.0)
        name1 = ai1.NAME
        # 新实例不应从前局继承轮次/搜索/已有落点
        ai2 = GomokuAI(WHITE, 5, 3)
        self.assertIsNone(ai2.last_search_info)
        mv2 = ai2.get_move(empty_board(5), None, 5.0)
        self.assertIn(mv2, legal_moves(empty_board(5)))
        self.assertEqual(ai2.NAME, name1)  # NAME 是唯一实现标识


class TacticsTests(unittest.TestCase):
    """P1 阶段的一步战术：胜>堵，双胜点不易同时堵仍返回合法（§5.1/§5.2）。"""

    def test_win_now_beats_block(self):
        # 黑有 3 连 4 待[补 (0,3) 成 4]，白离 4 还远；黑应直接取胜
        b = empty_board(9)
        for c in range(3):
            b[0][c] = BLACK
        b[5][5] = WHITE; b[5][6] = WHITE
        ai = GomokuAI(BLACK, 9, 4)
        self.assertEqual(ai.get_move(b, (5, 6), 5.0), (0, 3))

    def test_block_unique_threat(self):
        # 白走了一步开放四连的点；黑必须封堵唯一胜点 (0,3)
        b = empty_board(9)
        for c in range(3):
            b[0][c] = WHITE
        b[8][8] = BLACK
        ai = GomokuAI(BLACK, 9, 4)
        self.assertEqual(ai.get_move(b, (0, 0), 5.0), (0, 3))

    def test_two_distinct_opp_wins_returns_legal(self):
        # 白两个不同的一步胜点；黑无法同时堵、也不能立刻胜 —— 仍须返回合法落子
        b = empty_board(9)
        for c in range(3):
            b[0][c] = WHITE  # 威胁点 (0,3)
        for r in range(3):
            b[r][5] = WHITE  # 威胁点 (3,5)
        b[8][8] = BLACK
        opp_wins = winning_moves(b, WHITE, 4)
        self.assertGreaterEqual(len(opp_wins), 2)
        ai = GomokuAI(BLACK, 9, 4)
        mv = ai.get_move(b, (2, 5), 5.0)
        self.assertIn(mv, legal_moves(b), "强制败势下也要返回合法落点")

    def test_near_full_unique_cell(self):
        # §8.1：临近满盘唯一空位时返回该唯一落点
        n, k = 5, 5
        ai = GomokuAI(BLACK, n, k)
        b = [[1,1,2,2,1],[2,2,1,1,2],[1,1,2,2,1],
             [2,2,1,1,2],[1,2,1,2,0]]
        self.assertEqual(ai.get_move(b, (4,3), 5.0), (4,4))

    def test_full_board_raises(self):
        # §4.6：满盘/已胜局不应有合法落点；AI 不伪造落点（RuntimeError 域内语义）
        n = 5
        ai = GomokuAI(BLACK, n, 5)
        b = [[BLACK] * n for _ in range(n)]
        with self.assertRaises(RuntimeError):
            ai.get_move(b, (4, 4), 5.0)


if __name__ == "__main__":
    unittest.main()
