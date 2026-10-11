# -*- coding: utf-8 -*-
"""战术扫描：向量化 winning_actions 与逐点参考实现精确等价。"""
import unittest

import numpy as np

from assignment1.gomoku_ai import check_win_after_placed
from assignment1.training.tactics import search_mask, winning_actions

BLACK, WHITE = 1, 2


def brute_winning_actions(board, player, n, k):
    grid = np.asarray(board, dtype=np.int8).copy()
    out = []
    for r, c in np.argwhere(grid[:n, :n] == 0):
        r, c = int(r), int(c)
        grid[r, c] = player
        if check_win_after_placed(grid, r, c, player, k):
            out.append(r * 15 + c)
        grid[r, c] = 0
    return out


class TacticsEquivalenceTests(unittest.TestCase):
    def test_random_boards_match_brute_force(self):
        rng = np.random.default_rng(123)
        for trial in range(40):
            n = int(rng.integers(5, 16))
            k = int(rng.integers(3, min(5, n) + 1))
            board = np.zeros((n, n), dtype=np.int8)
            for _ in range(int(rng.integers(0, n * n // 2))):
                r = int(rng.integers(0, n))
                c = int(rng.integers(0, n))
                if board[r, c] == 0:
                    board[r, c] = int(rng.integers(1, 3))
            for player in (BLACK, WHITE):
                expected = brute_winning_actions(board, player, n, k)
                got = winning_actions(board, player, n, k)
                self.assertEqual(sorted(got), sorted(expected),
                                 f"trial {trial} n={n} k={k} p={player}")

    def test_runs_up_to_and_beyond_k(self):
        for n, k in ((15, 5), (9, 4), (5, 3)):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                for run in (k - 1, k, k + 1, k + 2):
                    board = np.zeros((n, n), dtype=np.int8)
                    c0 = 0 if dc >= 0 else run - 1
                    cells = [(2 + i * dr, c0 + i * dc) for i in range(run)]
                    if any(not (0 <= r < n and 0 <= c < n) for r, c in cells):
                        continue
                    for r, c in cells:
                        board[r, c] = BLACK
                    for player in (BLACK, WHITE):
                        expected = brute_winning_actions(board, player, n, k)
                        got = winning_actions(board, player, n, k)
                        self.assertEqual(sorted(got), sorted(expected),
                                         f"n={n} k={k} d=({dr},{dc}) run={run} p={player}")

    def test_stacked_windows_share_cell(self):
        # 两段同向四子共享一个空点：该点同时完成两个窗口，只应返回一次。
        n, k = 15, 5
        board = np.zeros((n, n), dtype=np.int8)
        for c in (3, 4, 6, 7):
            board[7, c] = BLACK
        expected = brute_winning_actions(board, BLACK, n, k)
        got = winning_actions(board, BLACK, n, k)
        self.assertEqual(sorted(got), sorted(expected))
        self.assertIn(7 * 15 + 5, got)

    def test_edge_and_corner_windows(self):
        n, k = 5, 3
        board = np.zeros((n, n), dtype=np.int8)
        board[0, 0] = BLACK
        board[0, 1] = BLACK
        expected = brute_winning_actions(board, BLACK, n, k)
        got = winning_actions(board, BLACK, n, k)
        self.assertEqual(sorted(got), sorted(expected))
        self.assertIn(0 * 15 + 2, got)


class SearchMaskTests(unittest.TestCase):
    def test_immediate_win_shrinks_to_winning_points(self):
        n, k = 15, 5
        board = np.zeros((n, n), dtype=np.int8)
        for c in range(3, 7):
            board[7, c] = BLACK
        allowed, kind = search_mask(board, BLACK, n, k)
        self.assertEqual(kind, "immediate_win")
        self.assertEqual(sorted(np.flatnonzero(allowed).tolist()),
                         [7 * 15 + 2, 7 * 15 + 7])

    def test_single_threat_forces_block(self):
        n, k = 15, 5
        board = np.zeros((n, n), dtype=np.int8)
        for c in range(3, 7):
            board[7, c] = WHITE
        board[7, 2] = BLACK  # 一端已堵，只剩一个挡点
        allowed, kind = search_mask(board, BLACK, n, k)
        self.assertEqual(kind, "forced_block")
        self.assertEqual(np.flatnonzero(allowed).tolist(), [7 * 15 + 7])

    def test_double_threat_is_not_forced(self):
        n, k = 15, 5
        board = np.zeros((n, n), dtype=np.int8)
        for c in range(3, 7):
            board[7, c] = WHITE
        allowed, kind = search_mask(board, BLACK, n, k)
        self.assertEqual(kind, "none")
        self.assertGreater(int(allowed.sum()), 2)


if __name__ == "__main__":
    unittest.main()
