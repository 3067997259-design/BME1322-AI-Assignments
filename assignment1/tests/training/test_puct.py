# -*- coding: utf-8 -*-
"""T3：PUCT 选择/回传、终局不推理、零访问不伪造 π、缓存隔离。"""
import unittest

import numpy as np

from assignment1.training import encoding as enc
from assignment1.training.puct import search, visits_to_pi

BLACK, WHITE = enc.BLACK, enc.WHITE


def make_boards(n, stones):
    b = np.zeros((n, n), dtype=np.int8)
    for (r, c), p in stones.items():
        b[r, c] = p
    return b


class FakeEval:
    """返回合法均匀先验与可定制的价值（当前方视角）。"""

    def __init__(self, value_fn=None):
        self.calls = 0
        self.value_fn = value_fn or (lambda board, player, n, k: 0.0)

    def __call__(self, board, player, n, k):
        self.calls += 1
        for p in (BLACK, WHITE):
            if _has_win(board, n, k, p):
                raise AssertionError("evaluator called on a terminal (won) position")
        if not enc.legal_action_mask(board, n).any():
            raise AssertionError("evaluator called on a full board")
        mask = enc.legal_action_mask(board, n)
        priors = mask.astype(np.float64) / mask.sum()
        return priors, float(self.value_fn(board, player, n, k))


def _has_win(board, n, k, player):
    from assignment1.gomoku_ai import check_win_after_placed
    for r in range(n):
        for c in range(n):
            if board[r, c] == player and check_win_after_placed(board, r, c, player, k):
                return True
    return False


class PUCTTests(unittest.TestCase):
    def test_finds_immediate_win(self):
        board = make_boards(5, {(0, 0): BLACK, (0, 1): BLACK})
        result = search(board, BLACK, 5, 3, FakeEval(), simulations=40,
                        rng=np.random.default_rng(0))
        self.assertEqual(result.action, enc.action_index(0, 2))
        self.assertTrue(result.complete)
        self.assertIsNotNone(result.pi)
        self.assertAlmostEqual(float(result.pi.sum()), 1.0, places=5)
        # 非法点概率为 0
        illegal = ~enc.legal_action_mask(board, 5)
        self.assertEqual(float(result.pi[illegal].sum()), 0.0)

    def test_terminal_never_evaluated(self):
        board = make_boards(5, {(0, 0): BLACK, (0, 1): BLACK})
        ev = FakeEval()
        search(board, BLACK, 5, 3, ev, simulations=32, rng=np.random.default_rng(1))
        self.assertGreater(ev.calls, 0)

    def test_opponent_prefers_own_favorable_branch(self):
        # 白方在 (2,2) 有一步胜点；黑方若不封堵则白方立即获胜。
        board = make_boards(5, {(2, 0): WHITE, (2, 1): WHITE, (0, 4): BLACK})

        def value_fn(bd, player, n, k):
            if _immediate_win(bd, n, k, player):
                return 1.0
            if _immediate_win(bd, n, k, WHITE if player == BLACK else BLACK):
                return -1.0
            return 0.0

        result = search(board, BLACK, 5, 3, FakeEval(value_fn), simulations=80,
                        c_puct=1.5, rng=np.random.default_rng(2))
        self.assertEqual(result.action, enc.action_index(2, 2))

    def test_zero_completed_visits_no_pi(self):
        board = make_boards(5, {})
        result = search(board, BLACK, 5, 3, FakeEval(), simulations=100,
                        max_nodes=1, rng=np.random.default_rng(3))
        self.assertFalse(result.complete)
        self.assertIsNone(result.pi)

    def test_visits_to_pi_masks_illegal(self):
        visits = np.ones(225)
        mask = np.zeros(225, dtype=bool)
        mask[enc.action_index(0, 0)] = True
        mask[enc.action_index(0, 1)] = True
        pi = visits_to_pi(visits, mask)
        self.assertAlmostEqual(float(pi.sum()), 1.0)
        self.assertAlmostEqual(float(pi[enc.action_index(0, 0)]), 0.5)
        self.assertEqual(float(pi[~mask].sum()), 0.0)

    def test_only_legal_actions_visited(self):
        board = make_boards(5, {})
        result = search(board, BLACK, 5, 3, FakeEval(), simulations=30,
                        rng=np.random.default_rng(4))
        self.assertGreaterEqual(int(result.visits.sum()), 1)
        self.assertEqual(float(result.visits[~result.legal_mask].sum()), 0.0)


def _immediate_win(board, n, k, player):
    from assignment1.gomoku_ai import is_winning_move
    for r in range(n):
        for c in range(n):
            if board[r, c] == 0 and is_winning_move(board, r, c, player, k):
                return True
    return False


class CacheIsolationTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except Exception:  # noqa: BLE001
            self.skipTest("torch not available")

    def test_different_models_do_not_share_priors(self):
        import torch
        from assignment1.training.evaluator import Evaluator, ModelRegistry
        from assignment1.training.network import build_network

        torch.manual_seed(0)
        netA = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        netB = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        registry = ModelRegistry(device="cpu")
        registry.register("A", netA)
        registry.register("B", netB)
        evaluator = Evaluator(registry)
        board = np.zeros((5, 5), dtype=np.int8)
        pa, va = evaluator.evaluate_state(board, BLACK, 5, 3, "A")
        pb, vb = evaluator.evaluate_state(board, BLACK, 5, 3, "B")
        self.assertFalse(np.allclose(pa, pb))
        # 同一模型重复调用命中缓存，结果一致
        pa2, _ = evaluator.evaluate_state(board, BLACK, 5, 3, "A")
        self.assertTrue(np.allclose(pa, pa2))
        self.assertGreater(evaluator.stats["cache_hits"], 0)


class BatchEvalTests(unittest.TestCase):
    """批量叶评估：批量收集、终局不推理、超时丢弃、与单叶等价。"""

    def test_batch_leaves_one_matches_single(self):
        # batch_leaves=1 时虚拟损失在每次选择前已撤销，树应与单叶模式逐位一致。
        board = make_boards(5, {(2, 2): BLACK})
        single = search(board, BLACK, 5, 3, FakeEval(), simulations=30,
                        rng=np.random.default_rng(7))
        batched = search(board, BLACK, 5, 3, FakeEval(), simulations=30,
                         rng=np.random.default_rng(7),
                         batch_eval=True, batch_leaves=1)
        self.assertEqual(single.action, batched.action)
        np.testing.assert_array_equal(single.visits, batched.visits)
        self.assertEqual(single.simulations_done, batched.simulations_done)

    def test_batch_collects_multiple_leaves_per_call(self):
        class BatchEval:
            def __init__(self):
                self.calls = 0
                self.batch_sizes = []

            def __call__(self, board, player, n, k):
                return self.evaluate_batch([(board, player, n, k)])[0]

            def evaluate_batch(self, items):
                self.calls += 1
                self.batch_sizes.append(len(items))
                out = []
                for board, player, n, k in items:
                    if not enc.legal_action_mask(board, n).any():
                        raise AssertionError("evaluator called on a full board")
                    mask = enc.legal_action_mask(board, n)
                    out.append((mask.astype(np.float64) / mask.sum(), 0.0))
                return out

        ev = BatchEval()
        board = make_boards(5, {})
        result = search(board, BLACK, 5, 3, ev, simulations=32,
                        rng=np.random.default_rng(8),
                        batch_eval=True, batch_leaves=8)
        self.assertTrue(result.complete)
        self.assertEqual(result.simulations_done, 32)
        self.assertGreater(max(ev.batch_sizes), 1)
        self.assertLessEqual(max(ev.batch_sizes), 8)
        self.assertLess(len(ev.batch_sizes), 32)
        self.assertIsNotNone(result.pi)
        self.assertAlmostEqual(float(result.pi.sum()), 1.0, places=5)

    def test_batch_terminal_never_evaluated(self):
        # FakeEval 在终局/满盘上会抛错；批量模式同样不得把终局叶子送入网络。
        board = make_boards(5, {(0, 0): BLACK, (0, 1): BLACK})
        ev = FakeEval()
        result = search(board, BLACK, 5, 3, ev, simulations=32,
                        rng=np.random.default_rng(9),
                        batch_eval=True, batch_leaves=8)
        self.assertGreater(ev.calls, 0)
        self.assertTrue(result.complete)
        self.assertEqual(result.action, enc.action_index(0, 2))

    def test_batch_deadline_discards_partial_batch(self):
        import time as _time

        class SlowEval:
            def __call__(self, board, player, n, k):
                return self.evaluate_batch([(board, player, n, k)])[0]

            def evaluate_batch(self, items):
                _time.sleep(0.02)
                out = []
                for board, player, n, k in items:
                    mask = enc.legal_action_mask(board, n)
                    out.append((mask.astype(np.float64) / mask.sum(), 0.0))
                return out

        board = make_boards(5, {})
        result = search(board, BLACK, 5, 3, SlowEval(), simulations=64,
                        time_limit_s=0.05, rng=np.random.default_rng(10),
                        batch_eval=True, batch_leaves=8)
        self.assertFalse(result.complete)
        self.assertIsNone(result.pi)
        self.assertIn(result.decision, ("deadline", "zero_visits_fallback"))

    def test_batch_entry_priors_are_legal(self):
        board = make_boards(5, {(1, 1): WHITE, (2, 2): BLACK})
        result = search(board, BLACK, 5, 3, FakeEval(), simulations=40,
                        rng=np.random.default_rng(11),
                        batch_eval=True, batch_leaves=4)
        self.assertTrue(result.complete)
        self.assertEqual(float(result.visits[~result.legal_mask].sum()), 0.0)
        self.assertEqual(float(result.pi[~result.legal_mask].sum()), 0.0)


class BatchConfigTests(unittest.TestCase):
    def test_batch_eval_config_validates(self):
        from assignment1.training.config import ConfigError, load_config, validate_config

        cfg = load_config("assignment1/configs/training/smoke.json")
        cfg.pop("_source", None)
        cfg["rules"].pop("resolved", None)
        cfg["search"]["batch_eval"] = True
        cfg["search"]["batch_eval_leaves"] = 4
        validate_config(cfg)  # 不再拒绝 batch_eval=true
        cfg["search"]["batch_eval_leaves"] = 0
        with self.assertRaises(ConfigError):
            validate_config(cfg)


if __name__ == "__main__":
    unittest.main()
