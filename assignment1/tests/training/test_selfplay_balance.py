# -*- coding: utf-8 -*-
"""自对弈动力学修复的回归：平衡开局前缀、手数上限、配置校验。

背景（实测）：RL 自对弈此前用**空盘开局**，pilot-07 黑胜 81.8%、对 B1 执白仅 8 胜 49 负；
pilot-09 有 23.7% 的长局、其中 73% 是填满棋盘的和棋。本文件覆盖两项修复的边界。
"""
import random
import unittest

import numpy as np

from assignment1.training.actors import ActorContext, GameSpec, play_game, ply_limit_for
from assignment1.training.openings import draw_balanced_prefix, family_key, is_development


class FirstLegal:
    """固定走第一个空点的桩，用于在无网络环境下驱动 play_game。"""

    def __init__(self, player, n, k):
        pass

    def get_move(self, board, last, limit):
        cells = np.argwhere(np.asarray(board) == 0)
        return tuple(map(int, cells[0]))


def b1_spec(**kw):
    base = dict(game_id="t", n=5, k=3, self_version="v", self_path="",
                player_specs={1: {"kind": "b1", "model_id": "B1", "path": None},
                              2: {"kind": "b1", "model_id": "B1", "path": None}},
                record_players=(), opponent_kind="b1", opening_family="test",
                opening_move=None, seed=1, model_lag=0, search={})
    base.update(kw)
    return GameSpec(**base)


def ctx():
    return ActorContext(registry=None, evaluator=None, b1_class=FirstLegal,
                        run_id="t", search={}, device="cpu")


class BalancedOpeningTests(unittest.TestCase):
    def test_prefix_is_even_legal_and_contested(self):
        rng = np.random.default_rng(7)
        lengths = set()
        for _ in range(200):
            prefix, key = draw_balanced_prefix(15, 5, rng)
            lengths.add(len(prefix))
            self.assertIn(len(prefix), (2, 4), "前缀应为 2 或 4 手（双方等量）")
            self.assertEqual(len(set(prefix)), len(prefix), "不能重复落子")
            self.assertTrue(all(0 <= r < 15 and 0 <= c < 15 for r, c in prefix))
            self.assertFalse(is_development(prefix, 15, 5), "不能落在 development 家族")
            self.assertEqual(key, family_key(prefix, 15, 5))
            (br, bc), (wr, wc) = prefix[0], prefix[1]
            self.assertLessEqual(max(abs(wr - br), abs(wc - bc)), 2,
                                 "白方回应必须紧贴黑子，这是压低先手优势的关键")
        self.assertEqual(lengths, {2, 4}, "两种长度都应出现")

    def test_prefix_is_deterministic_per_seed(self):
        a = draw_balanced_prefix(9, 4, np.random.default_rng(3))
        b = draw_balanced_prefix(9, 4, np.random.default_rng(3))
        self.assertEqual(a, b)

    def test_works_for_all_rule_sizes(self):
        for n, k in ((5, 3), (9, 4), (15, 5)):
            prefix, _ = draw_balanced_prefix(n, k, np.random.default_rng(11))
            self.assertGreaterEqual(len(prefix), 2)
            self.assertTrue(all(0 <= r < n and 0 <= c < n for r, c in prefix))


class PlyCapTests(unittest.TestCase):
    def test_ply_limit_for(self):
        self.assertIsNone(ply_limit_for(15, 0))
        self.assertIsNone(ply_limit_for(15, -1))
        self.assertEqual(ply_limit_for(15, 4), 60)
        self.assertEqual(ply_limit_for(9, 4), 36)
        self.assertEqual(ply_limit_for(5, 4), 20)

    def test_cap_ends_game_as_draw(self):
        spec = b1_spec(ply_limit=4)
        samples, outcome = play_game(ctx(), spec, np.random.default_rng(0))
        self.assertIsNone(outcome["fault"])
        self.assertEqual(outcome["moves"], 4, "应在第 4 手停止")
        self.assertEqual(outcome["winner"], 0)
        self.assertEqual(outcome["reason"], "ply_cap")
        self.assertEqual(samples, [], "record_players 为空时不产出样本")

    def test_without_cap_game_plays_on(self):
        samples, outcome = play_game(ctx(), b1_spec(), np.random.default_rng(0))
        self.assertIsNone(outcome["fault"])
        self.assertEqual(outcome["reason"], "win")
        self.assertEqual(outcome["winner"], 1)
        self.assertGreater(outcome["moves"], 4, "不设上限时应继续下到分胜负")


class ConfigTests(unittest.TestCase):
    def test_new_keys_validate(self):
        from assignment1.training.config import ConfigError, default_config, validate_config
        cfg = default_config()
        cfg["run"]["balanced_openings"] = True
        cfg["run"]["ply_cap_factor"] = 4.0
        validate_config(cfg)
        for key, bad in (("balanced_openings", "yes"), ("ply_cap_factor", -1.0),
                         ("ply_cap_factor", 999.0)):
            broken = default_config()
            broken["run"][key] = bad
            with self.assertRaises(ConfigError):
                validate_config(broken)

    def test_defaults_keep_old_behaviour(self):
        from assignment1.training.config import default_config, validate_config
        cfg = default_config()
        validate_config(cfg)
        self.assertFalse(cfg["run"].get("balanced_openings", False))
        self.assertEqual(float(cfg["run"].get("ply_cap_factor", 0.0)), 0.0)


class OpeningSampleTests(unittest.TestCase):
    """前缀手数应能记为"只有价值目标"的样本，用来恢复被前缀吃掉的数据量。"""

    def _opening(self, samples):
        return [s for s in samples if s["search"].get("algorithm") == "opening"]

    def test_prefix_samples_are_value_only(self):
        spec = b1_spec(record_players=(1, 2), opening_moves=((2, 2), (2, 3)),
                       record_opening=True)
        samples, outcome = play_game(ctx(), spec, np.random.default_rng(0))
        self.assertIsNone(outcome["fault"])
        opening = self._opening(samples)
        self.assertEqual(len(opening), 2, "两面前缀都应记录")
        self.assertEqual([s["ply"] for s in opening], [1, 2])
        for s in opening:
            self.assertIsNone(s["pi"], "前缀是强制手，不能伪造 π")
            self.assertEqual(s["policy_target_kind"], "none")
            self.assertIsNotNone(s["z"], "价值目标必须存在")

    def test_prefix_samples_off_by_default(self):
        spec = b1_spec(record_players=(1, 2), opening_moves=((2, 2), (2, 3)))
        samples, _ = play_game(ctx(), spec, np.random.default_rng(0))
        self.assertEqual(self._opening(samples), [])

    def test_prefix_samples_add_to_total(self):
        prefix = ((2, 2), (2, 3))
        base = b1_spec(record_players=(1, 2), opening_moves=prefix)
        with_prefix = b1_spec(record_players=(1, 2), opening_moves=prefix, record_opening=True)
        off, _ = play_game(ctx(), base, np.random.default_rng(0))
        on, _ = play_game(ctx(), with_prefix, np.random.default_rng(0))
        self.assertEqual(len(on) - len(off), len(prefix),
                         "开启后应恰好多出前缀手数的样本")

    def test_config_key_validates(self):
        from assignment1.training.config import ConfigError, default_config, validate_config
        cfg = default_config()
        cfg["run"]["record_opening_samples"] = True
        validate_config(cfg)
        bad = default_config()
        bad["run"]["record_opening_samples"] = "yes"
        with self.assertRaises(ConfigError):
            validate_config(bad)


class CoachPoolTests(unittest.TestCase):
    """同源教练：教练取最新晋级快照；白方按概率多练。"""

    def _pool(self, **over):
        from assignment1.training.opponents import HistoryEntry, OpponentPool
        cfg = {"b1_path": "assignment1/gomoku_ai.py", "history_pool_max": 8,
               "history_add_interval": 1, "self": 0.0, "history": 1.0, "b1": 0.0}
        cfg.update(over)
        pool = OpponentPool(cfg)
        for i in range(3):
            pool.add_history(HistoryEntry(f"c{i}", f"p{i}", f"s{i}", 5, 3, 100 * (i + 1)),
                             update_step=0)
        return pool

    def test_default_keeps_uniform_sampling(self):
        pool = self._pool()
        self.assertEqual(pool.history_recent_top_n, 0)
        seen = {pool.sample(random.Random(i))["checkpoint_id"] for i in range(60)}
        self.assertEqual(len(seen), 3, "默认应在全池均匀抽（旧行为）")

    def test_recent_top_n_restricts_to_newest(self):
        pool = self._pool(history_recent_top_n=1)
        seen = {pool.sample(random.Random(i))["checkpoint_id"] for i in range(60)}
        self.assertEqual(seen, {"c2"}, "top_n=1 时教练只能是最新快照")

    def test_choose_self_side(self):
        from assignment1.training.opponents import choose_self_side
        self.assertEqual([choose_self_side(random.Random(0), 0.5, i) for i in range(4)],
                         [1, 2, 1, 2], "0.5 必须保持旧的严格交替")
        self.assertEqual({choose_self_side(random.Random(0), 1.0, i) for i in range(10)}, {2})
        self.assertEqual({choose_self_side(random.Random(0), 0.0, i) for i in range(10)}, {1})

    def test_config_validation(self):
        from assignment1.training.config import ConfigError, default_config, validate_config
        cfg = default_config()
        cfg["opponents"]["history_recent_top_n"] = 2
        cfg["opponents"]["self_white_prob"] = 0.7
        validate_config(cfg)
        for key, bad in (("history_recent_top_n", -1), ("self_white_prob", 1.5)):
            broken = default_config()
            broken["opponents"][key] = bad
            with self.assertRaises(ConfigError):
                validate_config(broken)


if __name__ == "__main__":
    unittest.main()
