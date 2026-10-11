# -*- coding: utf-8 -*-
"""test_rules.py — 通用规则测试（PLAN.md §8.1 规则清单）。

覆盖四方向、边角、断线不算连线、长连获胜、满盘和棋、满盘最后一手获胜，
并参数化覆盖合法 N/K。规则唯一实现是 `gomoku_ai.py`（被 gomoku_game 复用，
依赖方向有意）；这里同时也对控制器 GameState 的终局结果做断言。
"""

import unittest

from assignment1.gomoku_ai import (
    EMPTY, BLACK, WHITE, is_winning_move, winning_moves, legal_moves,
)
from assignment1 import gomoku_game as gg


def make_board(n, stones):
    """stones: dict[(r,c)] -> player"""
    b = [[EMPTY] * n for _ in range(n)]
    for (r, c), p in stones.items():
        b[r][c] = p
    return b


class WinDetectionTests(unittest.TestCase):
    def test_horizontal_win(self):
        # 横 4 连，K=4；放在 (r,3) 落子即成 4 连
        b = make_board(9, {(2, 0): BLACK, (2, 1): BLACK, (2, 2): BLACK})
        self.assertTrue(is_winning_move(b, 2, 3, BLACK, 4))
        self.assertFalse(is_winning_move(b, 2, 5, BLACK, 4))

    def test_vertical_win(self):
        b = make_board(9, {(0, 4): WHITE, (1, 4): WHITE, (2, 4): WHITE})
        self.assertTrue(is_winning_move(b, 3, 4, WHITE, 4))

    def test_main_diagonal_win(self):
        b = make_board(9, {(1, 1): BLACK, (2, 2): BLACK, (3, 3): BLACK})
        self.assertTrue(is_winning_move(b, 4, 4, BLACK, 4))

    def test_anti_diagonal_win(self):
        b = make_board(9, {(1, 5): BLACK, (2, 4): BLACK, (3, 3): BLACK})
        self.assertTrue(is_winning_move(b, 4, 2, BLACK, 4))

    def test_broken_line_is_not_win(self):
        # 4 子中有一断，K=4，且该点不会另成其它方向 4 连
        b = make_board(9, {(0, 0): BLACK, (1, 1): BLACK, (2, 2): BLACK, (4, 4): BLACK})
        # 在 (3,3) 补上，主只对角被 (4,4) 前的断点隔开，只有 (0,0)-(2,2)+(3,3)=4ｉ？
        # 实际：补上后 (0,0)(1,1)(2,2)(3,3) = 4 连，会胜；为测“断线不算”，应分开两条候选。
        # 使用水平断线：(0,0)(0,1)(0,2) + (0,4) 空 (0,3)，填 (0,3) 才是 4；
        # 这里填 (0,6) 不与上面相连，证明断线不连成 4。
        b = make_board(9, {(0, 0): BLACK, (0, 1): BLACK, (0, 2): BLACK,
                           (0, 6): BLACK, (0, 7): BLACK, (0, 8): BLACK})
        self.assertFalse(is_winning_move(b, 0, 4, BLACK, 4))

    def test_overline_counts_as_win(self):
        # 长连：已成 4 连再加 1 成 5（K=4 仍视为胜，§2 达到 K 或更多）
        b = make_board(9, {(2, 0): BLACK, (2, 1): BLACK, (2, 2): BLACK, (2, 3): BLACK})
        self.assertTrue(is_winning_move(b, 2, 4, BLACK, 4))

    def test_corner_and_edge(self):
        # 边角位置同样按四方向判定
        b = make_board(5, {(0, 0): BLACK, (0, 1): BLACK, (0, 2): BLACK})
        self.assertTrue(is_winning_move(b, 0, 3, BLACK, 4))

    def test_winning_moves_dedup_single_cell(self):
        # 两个不同棋型指向同一空位只算一个胜点（§5.2）
        # 6x6, K=4。黑在主对角 (0,0)(1,1)(3,3) 缺 (2,2) => 填 (2,2) 成对角 4 连；
        # 同时在纵列 (2,0)(2,1)(2,3) 缺 (2,2) => 填 (2,2) 成横 4 连。同一空位一个胜点。
        b = make_board(6, {(0, 0): BLACK, (1, 1): BLACK, (3, 3): BLACK,  # 对角
                           (2, 0): BLACK, (2, 1): BLACK, (2, 3): BLACK}) # 横
        wm = winning_moves(b, BLACK, 4)
        self.assertIn((2, 2), wm)
        self.assertEqual(wm.count((2, 2)), 1)


class ParameterizedRuleTests(unittest.TestCase):
    """参数化合法 N/K，验证底层不硬编码 15/五连（§8.1、§4.1）。"""

    def _check(self, n, k):
        # 在 (0,0..k-2) 摆 k-1 子，补 (0,k-1) 成 k 连
        stones = {(0, c): BLACK for c in range(k - 1)}
        b = make_board(n, stones)
        self.assertTrue(is_winning_move(b, 0, k - 1, BLACK, k),
                        f"K={k} N={n} 应识别横向 K 连")

    def test_various_nk(self):
        for n, k in [(5, 3), (9, 4), (15, 5), (9, 6), (5, 5), (7, 7)]:
            with self.subTest(n=n, k=k):
                self._check(n, k)


class GameStateTests(unittest.TestCase):
    def test_black_first_and_alternation(self):
        g = gg.GameState(5, 3)
        self.assertEqual(g.current_player, BLACK)
        g.place(BLACK, (0, 0))
        self.assertEqual(g.current_player, WHITE)

    def test_illegal_out_of_turn(self):
        g = gg.GameState(5, 3)
        with self.assertRaises(gg.GameError):
            g.place(WHITE, (0, 0))  # 白未轮到

    def test_win_beats_full_draw(self):
        # §4.3：最后一个空位形成连线必须判胜，而非满盘和棋。
        # 3x3, K=3：黑在 (0,0)(0,1)，第三手 (0,2) 完成 3 连且填满棋盘。
        g = gg.GameState(3, 3)
        # 用合法 place 走到只剩 (1,2) 外的布局较难精确控制；直接布置到“下一步即终局”。
        b = make_board(3, {
            (0, 0): BLACK, (0, 1): BLACK, (0, 2): EMPTY,
            (1, 0): WHITE, (1, 1): WHITE, (1, 2): BLACK,
            (2, 0): BLACK, (2, 1): WHITE, (2, 2): BLACK,
        })
        g.board = [row[:] for row in b]
        g.moves = sum(1 for row in b for cell in row if cell != EMPTY)  # 8 手已下
        g.last_move_by = {BLACK: (2, 2), WHITE: (2, 1)}
        g.current_player = BLACK
        won = g.place(BLACK, (0, 2))
        self.assertTrue(won, "满盘最后一手形成连线应判胜")
        self.assertEqual(g.winner, BLACK)
        self.assertEqual(g.end_reason, gg.REASON_WIN)

    def test_full_board_draw(self):
        # 满盘无胜者 -> 和棋（§2）。合法 K（3≤K≤N）下构造明显的不会连线布局：
        # 4x4 K=4 的确定棋盘（已验证对 (3,3) 放任何颜色均不成 4 连）：
        #   B W B W
        #   W W B B
        #   B B W W
        #   W B W .   <- (3,3) 空，最后一手由黑填
        g = gg.GameState(4, 4)
        pat = {
            (0, 0): BLACK, (0, 1): WHITE, (0, 2): BLACK, (0, 3): WHITE,
            (1, 0): WHITE, (1, 1): WHITE, (1, 2): BLACK, (1, 3): BLACK,
            (2, 0): BLACK, (2, 1): BLACK, (2, 2): WHITE, (2, 3): WHITE,
            (3, 0): WHITE, (3, 1): BLACK, (3, 2): WHITE,
        }
        g.board = make_board(4, pat)
        g.moves = sum(1 for row in g.board for cell in row if cell != EMPTY)  # 15
        g.last_move_by = {BLACK: (3, 1), WHITE: (3, 0)}
        g.current_player = BLACK
        won = g.place(BLACK, (3, 3))
        self.assertFalse(won)
        self.assertEqual(g.end_reason, gg.REASON_BOARD_FULL)
        self.assertEqual(g.winner, gg.EMPTY)

    def test_no_move_after_game_over(self):
        # 3x3 K=3（合法配置）：黑横向成 3，确认终局后拒绝继续落子（§4.6）
        g = gg.GameState(3, 3)
        g.place(BLACK, (0, 0)); g.place(WHITE, (1, 0))
        g.place(BLACK, (0, 1)); g.place(WHITE, (1, 1))
        won = g.place(BLACK, (0, 2))
        self.assertTrue(won)
        with self.assertRaises(gg.GameError):
            g.place(WHITE, (2, 2))

    def test_force_end_stopped_not_win_or_draw(self):
        # §4.4：主动停止非胜非和
        g = gg.GameState(5, 3)
        g.force_end(gg.REASON_STOPPED, detail="user stopped")
        self.assertEqual(g.end_reason, gg.REASON_STOPPED)
        self.assertEqual(g.winner, gg.EMPTY)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            gg.GameState(2, 3)
        with self.assertRaises(ValueError):
            gg.GameState(9, 10)   # K>N
        with self.assertRaises(ValueError):
            gg.GameState(9, 2)    # K<3

    def test_bool_coordinate_not_legal(self):
        g = gg.GameState(5, 3)
        self.assertFalse(g.is_legal_move(BLACK, (True, 0)))
        self.assertFalse(g.is_legal_move(BLACK, (0, 1.5)))


if __name__ == "__main__":
    unittest.main()
