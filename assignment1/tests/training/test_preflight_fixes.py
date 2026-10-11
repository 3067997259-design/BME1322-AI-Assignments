# -*- coding: utf-8 -*-
"""启动前审计（TRAINING_PREFLIGHT.md）反例回归测试。

覆盖：正向晋级入口、配对统计单位、来源混合、live 快照发布、显式恢复、
回滚隔离、模型别名、预算传播、教师热身。
"""
import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from assignment1.training import config as tconf
from assignment1.training import encoding as enc
from assignment1.training.evaluation import (EvaluationStateMachine, PairResult,
                                             make_openings, run_pair_eval)
from assignment1.tests.training.test_data import sample

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False

BLACK, WHITE = enc.BLACK, enc.WHITE


@unittest.skipUnless(HAS_TORCH, "torch not available")
class AuditEvaluationTests(unittest.TestCase):
    def test_strong_candidate_triggers_confirmation(self):
        ev = tconf.default_config()["evaluation"]
        strong = PairResult(wins=16, pair_scores=[1.0] * 8)
        decision, reason = EvaluationStateMachine(ev).on_screen(strong, PairResult())
        self.assertEqual(decision, "confirm", reason)

    def test_weak_candidate_triggers_confirmation(self):
        ev = tconf.default_config()["evaluation"]
        weak = PairResult(wins=0, losses=16, pair_scores=[0.0] * 8)
        decision, _ = EvaluationStateMachine(ev).on_screen(weak, PairResult())
        self.assertEqual(decision, "confirm")

    def test_neutral_screen_continues(self):
        ev = tconf.default_config()["evaluation"]
        neutral = PairResult(wins=4, losses=4, draws=0, pair_scores=[0.5] * 8)
        decision, _ = EvaluationStateMachine(ev).on_screen(neutral, PairResult())
        self.assertEqual(decision, "continue")

    def test_pair_scores_are_per_opening_not_per_game(self):
        with patch("assignment1.training.evaluation.play_eval_game",
                   return_value=(BLACK, None)):
            pairs = run_pair_eval(None, rules=[{"n": 5, "k": 3}], candidate={},
                                  opponent={}, openings_per_rule=4,
                                  search_cfg={}, seed=123)
        self.assertEqual(len(pairs.pair_scores), 4)
        for score in pairs.pair_scores:
            self.assertAlmostEqual(score, 0.5, places=6)
        self.assertEqual(pairs.per_rule[(5, 3)]["games"], 8)

    def test_openings_deduplicated_by_symmetry(self):
        openings = make_openings(5, 12, 7)
        canon = set()
        for (r, c) in openings:
            key = min(enc.transform_move(r, c, 5, s) for s in range(8))
            canon.add(key)
        # 5×5 在对称族去重后代表数有限；不得把同一族当成互不相同的开局
        self.assertLessEqual(len(canon), 12)
        self.assertEqual(len(make_openings(5, 4, 7)), 4)

    def test_confirm_rule_regression_blocks_promotion(self):
        ev = tconf.default_config()["evaluation"]
        confirm = PairResult(wins=30, losses=6, pair_scores=[0.8] * 24)
        confirm.per_rule[(5, 3)] = {"games": 12, "score": 0.8, "pair_scores": [0.8] * 6}
        confirm.per_rule[(15, 5)] = {"games": 12, "score": 0.1, "pair_scores": [0.1] * 6}
        decision, reason = EvaluationStateMachine(ev).on_confirm(confirm, PairResult())
        self.assertEqual(decision, "continue")
        self.assertIn("rule_regression", reason)

    def test_confirm_anchor_drop_blocks_promotion(self):
        ev = dict(tconf.default_config()["evaluation"])
        ev["_anchor_baseline"] = 0.6
        confirm = PairResult(wins=44, losses=4, pair_scores=[0.9] * 24)
        anchor = PairResult(wins=10, losses=38, pair_scores=[0.2] * 24)
        decision, reason = EvaluationStateMachine(ev).on_confirm(confirm, anchor)
        self.assertEqual(decision, "continue")
        self.assertIn("anchor_drop", reason)


@unittest.skipUnless(HAS_TORCH, "torch not available")
class AuditRegistryTests(unittest.TestCase):
    def test_same_file_new_alias_resolves(self):
        from assignment1.training.evaluator import ModelRegistry
        from assignment1.training.network import build_network
        with tempfile.TemporaryDirectory() as td:
            import torch
            net = build_network({"channels": 8, "blocks": 0, "groups": 2, "value_hidden": 16})
            path = Path(td) / "model.pt"
            torch.save({"schema": "gomoku-model/v1", "arch": net.arch_config(),
                        "state_dict": net.state_dict(), "update": 0}, path)
            reg = ModelRegistry(device="cpu")
            reg.load(path, model_id="first")
            reg.load(path, model_id="second")
            self.assertIsNotNone(reg.get("first"))
            self.assertIsNotNone(reg.get("second"))

    def test_eviction_clears_aliases(self):
        from assignment1.training.evaluator import ModelRegistry
        from assignment1.training.network import build_network
        reg = ModelRegistry(device="cpu", max_models=1)
        a = build_network({"channels": 8, "blocks": 0, "groups": 2, "value_hidden": 16})
        b = build_network({"channels": 8, "blocks": 0, "groups": 2, "value_hidden": 16})
        with torch.no_grad():
            next(b.parameters()).add_(0.01)
        reg.register("a", a, arch=a.arch_config())
        reg.register("b", b, arch=b.arch_config())
        self.assertIsNone(reg.get("a"))
        self.assertIsNotNone(reg.get("b"))


def audit_cfg(run_dir, *, device="cpu"):
    cfg = tconf.default_config()
    cfg["run"]["name"] = "audit"
    cfg["run"]["runs_dir"] = run_dir
    cfg["run"]["max_updates"] = 1
    cfg["run"]["max_seconds"] = 120.0
    cfg["run"]["games_per_iteration"] = 1
    cfg["run"]["prints_every"] = 1
    cfg["rules"]["mix"] = {"5x3": 1.0}
    cfg["rules"]["eval_names"] = ["5x3"]
    cfg["network"] = {"channels": 8, "blocks": 0, "groups": 2, "value_hidden": 16}
    cfg["search"].update({"simulations": 3, "eval_simulations": 2,
                          "max_nodes": 64, "temperature_moves": 1})
    cfg["replay"].update({"capacity_positions": 256, "shard_size": 16,
                          "min_positions": 2,
                          "source_weights": {"self": 0.5, "matchup": 0.5,
                                             "teacher": 0.0}})
    cfg["learner"]["batch_size"] = 2
    cfg["learner"]["device"] = device
    cfg["evaluation"].update({"interval_updates": 2, "screen_openings": 1,
                              "confirm_openings": 1, "bootstrap_resamples": 100})
    cfg["resources"].update({"actor_mode": "inprocess", "max_actors": 1,
                             "actor_device": device})
    b1 = Path(__file__).resolve().parents[2] / "gomoku_ai.py"
    cfg["opponents"]["b1_path"] = str(b1)
    return cfg


@unittest.skipUnless(HAS_TORCH, "torch not available")
class AuditCoordinatorTests(unittest.TestCase):
    def test_matchup_participates_by_default(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                coord.replay.save_and_add(coord.shards_dir, [sample("self")],
                                          checkpoint_id=coord.accepted["checkpoint_id"],
                                          name_hint="self")
                coord.replay.save_and_add(coord.shards_dir, [sample("matchup")],
                                          checkpoint_id=coord.accepted["checkpoint_id"],
                                          name_hint="matchup")
                batch = coord.replay.sample_batch(200, coord.rng)
                sources = {m["source"] for m in batch["meta"]}
                self.assertIn("self", sources)
                self.assertIn("matchup", sources)
            finally:
                coord.shutdown()

    def test_live_snapshot_published_after_training(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                initial = coord.accepted["checkpoint_id"]
                coord.replay.save_and_add(coord.shards_dir, [sample()],
                                          checkpoint_id=initial, name_hint="s")
                batch = coord.replay.sample_batch(2, coord.rng)
                coord.learner.train_step(batch)
                spec = coord._make_game_spec(0)
                self.assertNotEqual(spec.self_version, initial)
                self.assertLessEqual(spec.model_lag, coord.max_version_lag)
                self.assertTrue((coord.run_dir / "live.json").is_file())
            finally:
                coord.shutdown()

    def test_explicit_resume_restores_requested_checkpoint(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            cfg = audit_cfg(td)
            coord = Coordinator(cfg, run_dir=Path(td) / "run").setup()
            try:
                initial = dict(coord.accepted)
                coord.replay.save_and_add(coord.shards_dir, [sample()],
                                          checkpoint_id=initial["checkpoint_id"],
                                          name_hint="s")
                coord.learner.train_step(coord.replay.sample_batch(2, coord.rng))
                coord._checkpoint(accept=False)
            finally:
                coord.shutdown()
            resumed = Coordinator(audit_cfg(td), run_dir=Path(td) / "run",
                                  resume_from=Path(initial["path"])).setup()
            try:
                self.assertEqual(resumed.learner.updates, 0)
                resumed.learner.updates = 7
                entry = resumed._checkpoint(accept=False)
                again = Coordinator(audit_cfg(td), run_dir=Path(td) / "run",
                                    resume_from=Path(entry["path"])).setup()
                try:
                    self.assertEqual(again.live["update"], 7)
                    self.assertEqual(again.live["model_sha256"], entry["model_sha256"])
                finally:
                    again.shutdown()
            finally:
                resumed.shutdown()

    def test_rollback_empty_replay_clears_and_quarantines(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                coord.replay.save_and_add(coord.shards_dir, [sample("self")],
                                          checkpoint_id=coord.accepted["checkpoint_id"],
                                          name_hint="self")
                coord.replay.save_and_add(coord.shards_dir, [sample("matchup")],
                                          checkpoint_id=coord.accepted["checkpoint_id"],
                                          name_hint="matchup")
                self.assertEqual(coord.replay.total_positions, 2)
                coord._rollback(PairResult(wins=0, losses=4, pair_scores=[0.0, 0.0]))
                self.assertEqual(coord.replay.total_positions, 0)
                self.assertTrue(list(coord.quarantine_dir.glob("*")))
            finally:
                coord.shutdown()

    def test_rollback_moves_failed_shard_to_quarantine(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                coord.replay.save_and_add(coord.shards_dir, [sample(game_id="keep")],
                                          checkpoint_id=coord.accepted["checkpoint_id"],
                                          name_hint="keep")
                with torch.no_grad():
                    next(coord.net.parameters()).add_(0.001)
                coord.learner.updates = 1
                coord._checkpoint(accept=True)
                failed = coord.replay.save_and_add(
                    coord.shards_dir, [sample(game_id="drop")],
                    checkpoint_id=coord.accepted["checkpoint_id"], name_hint="drop")
                coord._rollback(PairResult(wins=0, losses=4, pair_scores=[0.0, 0.0]))
                self.assertFalse((coord.shards_dir / failed["file"]).exists())
                self.assertTrue((coord.quarantine_dir / failed["file"]).exists())
            finally:
                coord.shutdown()

    def test_coordinator_promotion_path_end_to_end(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                strong = PairResult(wins=40, losses=4, pair_scores=[0.9] * 24)
                strong.per_rule[(5, 3)] = {"games": 16, "score": 0.9,
                                           "pair_scores": [0.9] * 8}
                anchor = PairResult(wins=20, losses=12, pair_scores=[0.625] * 16)
                coord.learner.updates = 10
                before = coord.accepted["checkpoint_id"]
                with patch.object(Coordinator, "evaluate",
                                  side_effect=[(strong, anchor), (strong, anchor)]):
                    coord._evaluate_and_apply()
                self.assertEqual(coord.audit["promotions"], 1)
                self.assertNotEqual(coord.accepted["checkpoint_id"], before)
            finally:
                coord.shutdown()

    def test_warmstart_uses_teacher_policy_only(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            cfg = audit_cfg(td)
            cfg["learner"]["warmstart_steps"] = 2
            coord = Coordinator(cfg, run_dir=Path(td) / "run").setup()
            try:
                value_before = [p.detach().clone() for p in coord.net.value_fc1.parameters()]
                coord._teacher_iteration()
                self.assertGreater(coord.audit["teacher_updates"], 0)
                self.assertTrue(coord.replay.source_counts().get("teacher", 0) > 0)
                for a, b in zip(value_before, coord.net.value_fc1.parameters()):
                    self.assertTrue(torch.allclose(a, b))
            finally:
                coord.shutdown()

    def test_deadline_bounds_runjob(self):
        from assignment1.training.actors import run_job
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            coord = Coordinator(audit_cfg(td), run_dir=Path(td) / "run").setup()
            try:
                ctx = coord._actor_context()
                specs = [coord._make_game_spec(i) for i in range(4)]
                samples, outcomes, completed = run_job(
                    ctx, specs, seed=1, deadline=time.perf_counter() - 1.0)
                self.assertEqual(completed, 0)
                self.assertEqual(samples, [])
            finally:
                coord.shutdown()

    def test_budget_seconds_bound_sampling(self):
        from assignment1.training.coordinator import Coordinator
        with tempfile.TemporaryDirectory() as td:
            cfg = audit_cfg(td)
            cfg["run"]["max_seconds"] = 0.0
            cfg["run"]["max_wall_seconds"] = 0.5
            cfg["run"]["games_per_iteration"] = 8
            coord = Coordinator(cfg, run_dir=Path(td) / "run").setup()
            start = time.perf_counter()
            summary = coord.run()
            elapsed = time.perf_counter() - start
            self.assertLess(elapsed, 30.0)
            self.assertLessEqual(summary["audit"]["truncated_games"], 8)


if __name__ == "__main__":
    unittest.main()
