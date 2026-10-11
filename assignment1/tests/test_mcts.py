"""UCT invariants, actual game rules, reproducibility and worker integration."""
import copy
import math
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from assignment1.mcts_ai import GomokuAI, Node, Deadline, wins
from assignment1.gomoku_ai import check_win_after_placed
from assignment1.experiments.tactics import cases, TEACHING
from assignment1.ai_runner import AIWorker, resolve_ai_choice


class MCTSTests(unittest.TestCase):
    def test_backup_both_player_perspectives(self):
        root = Node(1, [])
        black_edge = Node(2, [])
        white_edge = Node(1, [])
        GomokuAI._backup([root, black_edge, white_edge], 1)
        self.assertEqual([n.w for n in (black_edge, white_edge)], [1, -1])
        GomokuAI._backup([root, black_edge, white_edge], 2)
        GomokuAI._backup([root, black_edge, white_edge], 0)
        self.assertEqual([n.n for n in (root, black_edge, white_edge)], [3, 3, 3])
        self.assertEqual(black_edge.w, 0)
        ai = GomokuAI(2, 3, 3, exploration=0)
        parent = Node(2, [])
        good, bad = Node(1, []), Node(1, [])
        good.n = bad.n = 1
        good.w, bad.w = 1, -1
        parent.children = [bad, good]
        self.assertIs(ai._select(parent), good)  # White optimizes WHITE reward.

    def test_fixed_count_reproducible_and_conserved(self):
        board = [[0]*5 for _ in range(5)]
        board[2][2] = 1
        results = []
        for _ in range(2):
            ai = GomokuAI(2, 5, 3, rollout_policy="random", seed=9)
            original = copy.deepcopy(board)
            move = ai.search(board, simulations=120)
            self.assertEqual(board, original)
            self.assertEqual(ai.root.n, 120)
            self.assertEqual(sum(ch.n for ch in ai.root.children), 120)
            self.assertEqual(len(ai.root.children), 24)
            self.assertEqual(ai.node_count, 121)
            self.assertTrue(all(-1 <= ch.q <= 1 for ch in ai.root.children))
            self.assertIn(move, [ch.move for ch in ai.root.children
                                if ch.n == max(x.n for x in ai.root.children)])
            results.append((move, [(x.move,x.n,x.w) for x in ai.root.children]))
        self.assertEqual(*results)

    def test_tactical_cases(self):
        for case in cases():
            with self.subTest(case=case["name"]):
                ai = GomokuAI(case["player"], len(case["board"]), case["k"], seed=4)
                board = copy.deepcopy(case["board"])
                self.assertIn(ai.get_move(board, None, .2), case["expected"])
                self.assertEqual(board, case["board"])

    def test_random_uct_finds_proven_teaching_win_both_colors(self):
        for side in (1, 2):
            board = [[3-x if x and side==2 else x for x in row] for row in TEACHING]
            ai = GomokuAI(side, 5, 3, rollout_policy="random", seed=17)
            self.assertEqual(ai.search(board, simulations=1800), (3, 3))

    def test_rules_match_existing_engine(self):
        import random
        rng = random.Random(101)
        for n,k in ((3,3),(5,3),(9,4),(15,5),(15,6)):
            for _ in range(50):
                b = [[rng.randrange(3) for _ in range(n)] for _ in range(n)]
                move = (rng.randrange(n), rng.randrange(n))
                for side in (1,2):
                    b[move[0]][move[1]]=side
                    self.assertEqual(wins(b,move,side,k),check_win_after_placed(b,*move,side,k))

    def test_timeout_discards_partial_simulation_and_keeps_input(self):
        ai = GomokuAI(1,5,3,rollout_policy="random",seed=0)
        b = [[0]*5 for _ in range(5)]
        with patch.object(ai,"_rollout",side_effect=Deadline):
            move = ai.search(b,simulations=10)
        self.assertEqual(ai.search_info["simulations"],0)
        self.assertEqual(ai.root.n,0)
        self.assertTrue(all(ch.n==0 for ch in ai.root.children))
        self.assertEqual(b,[[0]*5 for _ in range(5)])
        self.assertEqual(b[move[0]][move[1]],0)

    def test_one_empty_draw_terminal(self):
        b=[[1,2,1],[1,2,2],[2,1,0]]
        ai=GomokuAI(1,3,3,rollout_policy="random")
        self.assertEqual(ai.search(b,simulations=8),(2,2))
        self.assertEqual(ai.root.children[0].terminal,0)
        self.assertEqual(ai.root.children[0].q,0)
        self.assertEqual(ai.root.n,8)

    def test_deadlines_and_memory_cap(self):
        for policy in ("random","tactical"):
            for budget in (.001,.05):
                b=[[0]*15 for _ in range(15)]
                b[7][7]=1
                ai=GomokuAI(2,15,5,rollout_policy=policy,seed=1,max_nodes=3)
                start=time.perf_counter()
                move=ai.get_move(b,None,budget)
                self.assertLess(time.perf_counter()-start,budget+.04)
                self.assertEqual(b[move[0]][move[1]],0)
                self.assertLessEqual(ai.node_count,3)
        ai=GomokuAI(1,3,3,rollout_policy="random",max_nodes=2)
        ai.search([[0]*3 for _ in range(3)],simulations=30)
        self.assertEqual(ai.node_count,2)

    def test_invalid_arguments(self):
        for kwargs in ({"time_limit":float("nan")},{"time_limit":0},{"simulations":0}):
            with self.assertRaises(ValueError):
                GomokuAI(1,3,3).search([[0]*3 for _ in range(3)],**kwargs)
        with self.assertRaises(ValueError):
            GomokuAI(1,3,3).get_move([[1]*3 for _ in range(3)],None,1)

    def test_real_worker_and_gui_presets(self):
        for label in ("MCTS 战术模拟","MCTS 随机模拟"):
            _,path=resolve_ai_choice(label)
            worker=AIWorker(path,1,5,3,.1,1,seed=3)
            try:
                worker.send_move([[0]*5 for _ in range(5)],None,.1,1,1)
                end=time.perf_counter()+2
                result=None
                while result is None and time.perf_counter()<end:
                    result=worker.try_result(1,1)
                    time.sleep(.005)
                self.assertIsNotNone(result)
                self.assertEqual(result.kind,"ok")
                self.assertEqual(result.search_info["algorithm"],"UCT")
            finally:
                worker.shutdown()


if __name__ == "__main__":
    unittest.main()
