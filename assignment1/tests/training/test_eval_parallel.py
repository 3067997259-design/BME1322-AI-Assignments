# -*- coding: utf-8 -*-
"""配对评估并行派发：构建/聚合与顺序评估一致，截断与超期语义明确。"""
import tempfile
import time
import unittest
from unittest.mock import patch

from assignment1.training import evaluation as ev_mod
from assignment1.training.config import load_config
from assignment1.training.coordinator import Coordinator
from assignment1.training.evaluation import build_eval_games, run_pair_eval

BLACK, WHITE = 1, 2


def _fake_result(game):
    """确定性伪结果：5×5 一律 candidate 胜；其余按 seed 轮换。"""
    if game["n"] == 5:
        return (int(game["candidate_color"]), None)
    if int(game["seed"]) % 3 == 0:
        return (0, None)
    winner = WHITE if int(game["candidate_color"]) == BLACK else BLACK
    return (winner, None)


def _fake_play(ctx, n, k, black, white, opening_move, seed, search_cfg,
               deadline=None, opening_moves=None):
    cand_color = BLACK if black.get("model_id") == "cand" else WHITE
    game = {"n": n, "k": k, "seed": seed, "candidate_color": cand_color}
    if seed >= 10 ** 6:  # 约定：超大 seed 模拟预算耗尽
        return (None, {"side": BLACK, "error": "eval_budget_exhausted"})
    return _fake_result(game)


class ParallelEvalTests(unittest.TestCase):
    rules = [{"n": 5, "k": 3, "weight": 0.5}, {"n": 9, "k": 4, "weight": 0.5}]
    candidate = {"kind": "net", "model_id": "cand", "path": None}
    opponent = {"kind": "net", "model_id": "opp", "path": None}

    def _pair(self, *, runner=None):
        with patch.object(ev_mod, "play_eval_game", _fake_play):
            return run_pair_eval(
                object(), rules=self.rules, candidate=self.candidate,
                opponent=self.opponent, openings_per_rule=3, search_cfg={},
                seed=7, runner=runner)

    def test_runner_matches_sequential(self):
        seq = self._pair()
        par = self._pair(runner=lambda games, deadline: [_fake_result(g) for g in games])
        for field in ("wins", "losses", "draws", "faults", "pair_scores",
                      "color_detail", "per_rule", "truncated"):
            self.assertEqual(getattr(seq, field), getattr(par, field), field)
        self.assertEqual(seq.games, par.games)
        self.assertAlmostEqual(seq.score, par.score)

    def test_truncation_matches_when_results_identical(self):
        # 用与顺序路径相同的超期结果序列喂给 runner，聚合应一致。
        calls = {"n": 0}

        def fake_play_counter(*a, **kw):
            calls["n"] += 1
            if calls["n"] > 3:
                return (None, {"side": BLACK, "error": "eval_budget_exhausted"})
            return _fake_play(*a, **kw)

        with patch.object(ev_mod, "play_eval_game", fake_play_counter):
            seq = run_pair_eval(object(), rules=self.rules, candidate=self.candidate,
                                opponent=self.opponent, openings_per_rule=3,
                                search_cfg={}, seed=7)
        results = []
        calls2 = {"n": 0}
        for _ in range(12):
            calls2["n"] += 1
            if calls2["n"] > 3:
                results.append((None, {"side": BLACK, "error": "eval_budget_exhausted"}))
            else:
                results.append(None)  # 占位，稍后按 game 填充
        groups, games = build_eval_games(
            rules=self.rules, candidate=self.candidate, opponent=self.opponent,
            openings_per_rule=3, seed=7, search_cfg={})
        for i, g in enumerate(games):
            if results[i] is None:
                results[i] = _fake_result(g)
        par = run_pair_eval(None, rules=self.rules, candidate=self.candidate,
                            opponent=self.opponent, openings_per_rule=3,
                            search_cfg={}, seed=7,
                            runner=lambda _games, _deadline: results)
        self.assertTrue(seq.truncated)
        self.assertEqual(seq.truncated, par.truncated)
        self.assertEqual(seq.wins, par.wins)
        self.assertEqual(seq.losses, par.losses)
        self.assertEqual(seq.draws, par.draws)
        self.assertEqual(seq.per_rule, par.per_rule)

    def test_build_games_order_and_seeds(self):
        groups, games = build_eval_games(
            rules=self.rules, candidate=self.candidate, opponent=self.opponent,
            openings_per_rule=2, seed=11, search_cfg={"simulations": 4})
        self.assertEqual(len(groups), 2)
        for group in groups:
            self.assertEqual(len(group["openings"]), 2)
        # 每个开局两局，顺序为 candidate 执黑、执白
        for group in groups:
            for i in range(len(group["openings"])):
                first = games[group["game_indices"][2 * i]]
                second = games[group["game_indices"][2 * i + 1]]
                self.assertEqual(first["candidate_color"], BLACK)
                self.assertEqual(second["candidate_color"], WHITE)
                self.assertEqual(second["seed"], first["seed"] + 1)

    def test_deadline_already_passed_returns_exhausted(self):
        cfg = load_config("assignment1/configs/training/smoke.json")
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(cfg, run_dir=td)
            games = [{"n": 5, "k": 3, "opening": [2, 2], "opening_moves": None,
                      "candidate_color": BLACK, "black": self.candidate,
                      "white": self.opponent, "seed": 1, "search_cfg": {}}]
            results = coord._run_eval_games(games, time.perf_counter() - 1.0)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0][1]["error"], "eval_budget_exhausted")


if __name__ == "__main__":
    unittest.main()
