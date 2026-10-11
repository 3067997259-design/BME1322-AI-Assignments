"""穷举参照、截断回归、双方视角与真实限时。"""
import copy
import time
import unittest
from unittest.mock import patch
from assignment1.gomoku_ai import GomokuAI, WIN_SCORE, SearchTimeout, legal_moves, check_win_after_placed, winning_moves
from assignment1.experiments.tactics import TEACHING, cases

class FullTreeAI(GomokuAI):
    def _candidate_moves(self, board, moves, stones, cap, player=None, deadline=None):
        return moves
    def _evaluate(self, board, deadline=None):
        return 0

def minimax(board, side, root, k, depth, last=None):
    if last is not None and check_win_after_placed(board,*last,3-side,k):
        return (WIN_SCORE if 3-side == root else -WIN_SCORE), 1
    moves = legal_moves(board)
    if not moves or depth == 0:
        return 0, 1
    values, nodes = [], 1
    for r,c in moves:
        board[r][c] = side
        try:
            val, count = minimax(board,3-side,root,k,depth-1,(r,c))
        finally:
            board[r][c] = 0
        values.append(val)
        nodes += count
    return (max(values) if side == root else min(values)), nodes

class SearchTests(unittest.TestCase):
    def test_exact_minimax_alphabeta_same_tree(self):
        for root in (1,2):
            board = [[3-x if x and root==2 else x for x in row] for row in TEACHING]
            expected, nodes = minimax(board,root,root,3,3)
            optimal = []
            for r,c in legal_moves(board):
                board[r][c] = root
                value,_ = minimax(board,3-root,root,3,2,(r,c))
                board[r][c] = 0
                if value == expected:
                    optimal.append((r,c))
            ai = FullTreeAI(root,5,3)
            move, value = ai._root_search(board,legal_moves(board),time.perf_counter()+10,3)
            self.assertEqual(value, expected)
            self.assertEqual(optimal,[(3,3)])
            self.assertIn(move, optimal)
            self.assertLessEqual(ai._nodes,nodes)
            # 同一行动方下，仅切换评估视角，应正负相反。
            other = FullTreeAI(3-root,5,3)
            opposite = other._search(board,3,-WIN_SCORE,WIN_SCORE,time.perf_counter()+10,root,None)
            self.assertEqual(opposite,-value)

    def test_teaching_fixture_full_horizon(self):
        board=copy.deepcopy(TEACHING)
        value,_=minimax(board,1,1,3,9)
        self.assertEqual(value,WIN_SCORE)
        self.assertEqual(board,TEACHING)

    def test_tactical_suite(self):
        for case in cases():
            with self.subTest(case=case["name"]):
                board=copy.deepcopy(case["board"])
                ai=GomokuAI(case["player"],len(board),case["k"])
                self.assertIn(ai.get_move(board,None,0.2),case["expected"])
                self.assertEqual(board,case["board"])

    def test_rank_before_cap(self):
        board=[[0]*15 for _ in range(15)]
        board[7][7]=1
        ai=GomokuAI(1,15,5)
        # 最值得研究的位置刻意位于字典序末端，模拟排序权重。
        with patch.object(ai,"_potential",side_effect=lambda b,r,c,p: 100 if (r,c)==(9,9) else 0):
            candidates=ai._candidate_moves(board,legal_moves(board),{(7,7)},1)
        self.assertEqual(candidates,[(9,9)])

    def test_internal_win_and_block_bypass_cap(self):
        case=next(c for c in cases() if c["name"]=="edge-block-15-5-p1")
        board=copy.deepcopy(case["board"])
        ai=GomokuAI(1,15,5)
        stones={(r,c) for r in range(15) for c in range(15) if board[r][c]}
        for side in (1,2):
            self.assertEqual(ai._candidate_moves(board,legal_moves(board),stones,1,player=side),[(14,14)])
        before=copy.deepcopy(board)
        value=ai._search(board,1,-WIN_SCORE,WIN_SCORE,time.perf_counter()+2,2,None)
        self.assertEqual(value,-WIN_SCORE)
        self.assertEqual(board,before)

    def test_two_threats_kept(self):
        board=[[0]*9 for _ in range(9)]
        for c in range(3,7): board[7][c]=2
        ai=GomokuAI(1,9,5)
        candidates=ai._candidate_moves(board,legal_moves(board),{(7,c) for c in range(3,7)},1)
        self.assertEqual(set(candidates),{(7,2),(7,7)})

    def test_draw_is_zero(self):
        board=[[1,2,1],[1,2,2],[2,1,1]]
        ai=GomokuAI(1,3,3)
        with patch.object(ai,"_evaluate",return_value=123):
            self.assertEqual(ai._search(board,0,-WIN_SCORE,WIN_SCORE,time.perf_counter()+1,2,(2,2)),0)

    def test_timeout_restores_board_and_completed_iteration(self):
        ai=GomokuAI(1,5,3)
        board=[[0]*5 for _ in range(5)]; board[2][2]=1
        original=copy.deepcopy(board)
        with patch.object(ai,"_search",side_effect=SearchTimeout):
            with self.assertRaises(SearchTimeout):
                ai._root_search(board,[(1,1)],time.perf_counter()+1,2)
        self.assertEqual(board,original)
        with patch.object(ai,"_root_search",side_effect=[((3,3),2),SearchTimeout()]):
            move,info=ai._iterative_deepening(board,[(0,0),(3,3)],time.perf_counter(),1)
        self.assertEqual(move,(3,3))
        self.assertEqual(info["completed_depth"],1)

    def test_fractional_evaluation_not_lost(self):
        ai=GomokuAI(1,9,5)
        with patch.object(ai,"_eval_windows",return_value={1:0.25,2:0.1}):
            self.assertAlmostEqual(ai._evaluate([[0]*9 for _ in range(9)]),0.15)

    def test_real_budgets_and_readonly(self):
        board=[[0]*15 for _ in range(15)];board[7][7]=1;board[7][8]=2
        before=copy.deepcopy(board)
        for budget in (0.001,0.1,1.0):
            ai=GomokuAI(1,15,5)
            start=time.perf_counter()
            move=ai.get_move(board,None,budget)
            elapsed=time.perf_counter()-start
            self.assertIn(move,legal_moves(board))
            self.assertLess(elapsed,max(0.02,budget))
            self.assertEqual(board,before)
