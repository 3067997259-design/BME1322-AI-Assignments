# -*- coding: utf-8 -*-
"""T5/T6：checkpoint 原子恢复、评估状态机、actor 三条路径与恢复。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from assignment1.training import config as tconf
from assignment1.training import encoding as enc

try:
    from assignment1.training.evaluation import (CONTINUE, HEALTH_ALERT, PROMOTE,
                                                 ROLLBACK, EvaluationStateMachine,
                                                 PairResult, bootstrap_ci,
                                                 one_sided_lower, one_sided_upper)
    HAS_EVAL = True
except Exception:  # noqa: BLE001 - 缺少 torch 等研究依赖时优雅跳过
    HAS_EVAL = False

try:
    import torch
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False

BLACK, WHITE = enc.BLACK, enc.WHITE


@unittest.skipUnless(HAS_EVAL, "training.evaluation requires torch")
class BootstrapTests(unittest.TestCase):
    def test_all_wins_ci_at_one(self):
        lo, hi = bootstrap_ci([1.0] * 20, resamples=200)
        self.assertAlmostEqual(lo, 1.0, places=6)
        self.assertAlmostEqual(hi, 1.0, places=6)

    def test_weak_confirm_upper_below_threshold(self):
        pair_scores = [0.0] * 20 + [1.0] * 4  # 均值 1/6 ≈ 0.167
        upper = one_sided_upper(pair_scores, resamples=400)
        self.assertLess(upper, 0.45)
        lower = one_sided_lower([1.0] * 24, resamples=400)
        self.assertGreater(lower, 0.5)


@unittest.skipUnless(HAS_EVAL, "training.evaluation requires torch")
class StateMachineTests(unittest.TestCase):
    def setUp(self):
        self.ev = {"screen_low": 0.40, "anchor_drop": 0.10, "promote_lower": 0.50,
                   "rollback_upper": 0.45, "bootstrap_resamples": 200,
                   "confidence": 0.95, "max_consecutive_rollbacks": 3,
                   "anchor_required": True}

    def test_promote(self):
        sm = EvaluationStateMachine(self.ev)
        strong = PairResult(wins=44, losses=4, draws=0, pair_scores=[0.85] * 24)
        decision, _ = sm.on_confirm(strong, PairResult())
        self.assertEqual(decision, PROMOTE)
        self.assertEqual(sm.consecutive_rollbacks, 0)

    def test_rollback_then_limit(self):
        sm = EvaluationStateMachine(self.ev)
        weak = PairResult(wins=4, losses=44, draws=0, pair_scores=[0.0] * 20 + [1.0] * 4)
        for _ in range(3):
            decision, _ = sm.on_confirm(weak, PairResult())
        self.assertEqual(decision, ROLLBACK)
        self.assertEqual(sm.consecutive_rollbacks, 3)
        self.assertEqual(sm.stage, "stopped")

    def test_continue_inconclusive(self):
        sm = EvaluationStateMachine(self.ev)
        neutral = PairResult(wins=22, losses=22, draws=4, pair_scores=[0.5] * 24)
        decision, _ = sm.on_confirm(neutral, PairResult())
        self.assertEqual(decision, CONTINUE)

    def test_fault_triggers_health_alert(self):
        sm = EvaluationStateMachine(self.ev)
        faulty = PairResult(wins=5, losses=5, draws=0, faults=1, pair_scores=[0.5] * 10)
        decision, reason = sm.on_screen(faulty, PairResult())
        self.assertEqual(decision, HEALTH_ALERT)


@unittest.skipUnless(HAS_TORCH, "torch not available")
class CheckpointTests(unittest.TestCase):
    def _cfg(self):
        cfg = tconf.default_config()
        cfg["learner"]["device"] = "cpu"
        return cfg

    def test_atomic_save_and_restore(self):
        import torch
        from assignment1.training.checkpoints import (load_checkpoint,
                                                       read_accepted,
                                                       save_checkpoint,
                                                       write_accepted)
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        torch.manual_seed(0)
        cfg = self._cfg()
        with tempfile.TemporaryDirectory() as td:
            net = build_network(cfg["network"])
            learner = Learner(net, cfg["learner"], device="cpu")
            entry = save_checkpoint(td, update=5, model=net, learner=learner,
                                    cfg=cfg, replay_index=[{"file": "a.npz",
                                                            "sha256": "x",
                                                            "checkpoint_id": "c"}],
                                    opponent_manifest={"entries": []},
                                    audit={"events": 3, "total_updates": 5})
            write_accepted(td, entry)
            pointer = read_accepted(td)
            self.assertEqual(pointer["checkpoint_id"], entry["checkpoint_id"])
            payload = load_checkpoint(entry["path"])
            self.assertEqual(payload["state"]["update"], 5)
            self.assertEqual(payload["state"]["audit"]["total_updates"], 5)
            self.assertEqual(len(payload["state"]["replay_index"]), 1)
            self.assertIn("rng", payload["state"])
            net2 = build_network(cfg["network"])
            net2.load_state_dict(payload["model"]["state_dict"])
            for a, b in zip(net.parameters(), net2.parameters()):
                self.assertTrue(torch.allclose(a, b))

    def test_rng_restore_reproduces_draws(self):
        import random
        from assignment1.training.checkpoints import restore_rng_state, rng_state
        random.seed(123)
        state = rng_state()
        draws = [random.random() for _ in range(3)]
        restore_rng_state(state)
        draws2 = [random.random() for _ in range(3)]
        self.assertEqual(draws, draws2)


@unittest.skipUnless(HAS_TORCH, "torch not available")
class ActorAndCoordinatorTests(unittest.TestCase):
    def _smoke_cfg(self, run_dir):
        cfg = tconf.default_config()
        cfg["run"]["name"] = "test"
        cfg["run"]["runs_dir"] = run_dir
        cfg["run"]["max_updates"] = 1
        cfg["run"]["max_seconds"] = 120.0
        cfg["run"]["games_per_iteration"] = 1
        cfg["run"]["prints_every"] = 1
        cfg["rules"]["mix"] = {"5x3": 1.0}
        cfg["rules"]["eval_names"] = ["5x3"]
        cfg["network"] = {"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32}
        cfg["search"].update({"simulations": 4, "eval_simulations": 2,
                              "max_nodes": 128, "temperature_moves": 1})
        cfg["replay"].update({"capacity_positions": 512, "shard_size": 32,
                              "min_positions": 4})
        cfg["learner"]["batch_size"] = 4
        cfg["evaluation"].update({"interval_updates": 2, "screen_openings": 1,
                                  "confirm_openings": 1, "bootstrap_resamples": 100})
        cfg["resources"]["actor_mode"] = "inprocess"
        cfg["resources"]["max_actors"] = 1
        cfg["opponents"]["b1_path"] = str(
            Path(run_dir).resolve().parents[0] / "gomoku_ai.py")
        return cfg

    def test_actor_three_paths_and_signs(self):
        from assignment1.training.actors import run_job
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            b1 = Path(__file__).resolve().parents[2] / "gomoku_ai.py"
            cfg = self._smoke_cfg(td)
            cfg["opponents"]["b1_path"] = str(b1)
            coord = Coordinator(cfg, run_dir=Path(td) / "test").setup()
            ctx = coord._actor_context()
            for kind, expect_source in (("self", "self"), ("b1", "matchup")):
                spec = coord._make_game_spec(0)
                spec.n, spec.k = 5, 3
                spec.search = dict(cfg["search"])
                if kind == "self":
                    spec.opponent_kind = "self"
                    spec.player_specs = {BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                                         WHITE: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path}}
                    spec.record_players = (BLACK, WHITE)
                else:
                    spec.opponent_kind = "b1"
                    spec.player_specs = {
                        BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                        WHITE: {"kind": "b1", "model_id": "B1", "path": None}}
                    spec.record_players = (BLACK,)
                samples, outcomes, _completed = run_job(ctx, [spec], seed=5)
                self.assertEqual(len(outcomes), 1)
                self.assertIsNone(outcomes[0]["fault"], outcomes[0])
                self.assertGreater(len(samples), 0)
                for s in samples:
                    self.assertEqual(s["source"], expect_source)
                    mask = s["mask"]
                    if s["pi"] is not None:
                        self.assertAlmostEqual(float(s["pi"].sum()), 1.0, places=4)
                        self.assertEqual(float(s["pi"][~mask].sum()), 0.0)
                    self.assertIn(s["z"], (-1.0, 0.0, 1.0))
            coord.shutdown()

    def test_actor_game_record_replayable(self):
        from assignment1.training.actors import run_job
        from assignment1.training.coordinator import Coordinator
        from assignment1.gomoku_game import GameState
        with tempfile.TemporaryDirectory() as td:
            b1 = Path(__file__).resolve().parents[2] / "gomoku_ai.py"
            cfg = self._smoke_cfg(td)
            cfg["opponents"]["b1_path"] = str(b1)
            coord = Coordinator(cfg, run_dir=Path(td) / "test").setup()
            ctx = coord._actor_context()
            spec = coord._make_game_spec(0)
            spec.n, spec.k = 5, 3
            spec.search = dict(cfg["search"])
            spec.opponent_kind = "self"
            spec.player_specs = {BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                                 WHITE: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path}}
            spec.record_players = (BLACK, WHITE)
            _, outcomes, _completed = run_job(ctx, [spec], seed=11)
            outcome = outcomes[0]
            self.assertIsNone(outcome["fault"])
            game = GameState(outcome["n"], outcome["k"])
            for entry in outcome["history"]:
                game.place(entry["player"], tuple(entry["move"]))
            self.assertEqual(game.winner, outcome["winner"])
            coord.shutdown()

    def test_coordinator_run_and_resume(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            b1 = Path(__file__).resolve().parents[2] / "gomoku_ai.py"
            cfg = self._smoke_cfg(td)
            cfg["opponents"]["b1_path"] = str(b1)
            run_dir = Path(td) / "test"
            coord = Coordinator(cfg, run_dir=run_dir).setup()
            summary = coord.run()
            self.assertGreaterEqual(summary["updates"], 1)
            positions_before = summary["positions"]
            # 恢复后不重复提交样本，且更新步数不倒退
            coord2 = Coordinator(cfg, run_dir=run_dir, resume_from=run_dir).setup()
            self.assertEqual(coord2.learner.updates, summary["updates"])
            self.assertEqual(coord2.replay.total_positions, positions_before)
            coord2.shutdown()


if __name__ == "__main__":
    unittest.main()
