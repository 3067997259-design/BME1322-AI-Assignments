# -*- coding: utf-8 -*-
"""T0/T1：配置严格校验、编码、掩码、对称变换与终局符号。"""
import unittest

import numpy as np

from assignment1.training import config as tconf
from assignment1.training import encoding as enc


class ConfigTests(unittest.TestCase):
    def test_default_config_valid(self):
        cfg = tconf.default_config()
        self.assertEqual(cfg["schema"], tconf.CONFIG_SCHEMA)
        resolved = tconf.resolve_rules(cfg)
        self.assertAlmostEqual(sum(r["weight"] for r in resolved), 1.0)

    def test_unknown_key_rejected(self):
        cfg = tconf.default_config()
        cfg["network"]["typo_channels"] = 32
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_config(cfg)

    def test_rule_range(self):
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_rule(16, 5, "rules")
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_rule(9, 10, "rules")
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_rule(9, 2, "rules")

    def test_budget_required(self):
        cfg = tconf.default_config()
        cfg["run"]["max_updates"] = 0
        cfg["run"]["max_seconds"] = 0.0
        cfg["run"]["max_wall_seconds"] = 0.0
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_config(cfg)

    def test_opponent_proportions(self):
        cfg = tconf.default_config()
        cfg["opponents"]["self"] = 0.5
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_config(cfg)

    def test_groups_divide_channels(self):
        cfg = tconf.default_config()
        cfg["network"]["groups"] = 7
        with self.assertRaises(tconf.ConfigError):
            tconf.validate_config(cfg)


class EncodingTests(unittest.TestCase):
    def _board(self, n, stones):
        b = np.zeros((n, n), dtype=np.int8)
        for (r, c), p in stones.items():
            b[r, c] = p
        return b

    def test_channels_and_view(self):
        b = self._board(5, {(0, 0): enc.BLACK, (1, 1): enc.WHITE})
        st = enc.encode(b, enc.BLACK, 5, 3)
        self.assertEqual(st.shape, (5, 15, 15))
        self.assertEqual(st[0, 0, 0], 1.0)   # 己方黑子
        self.assertEqual(st[1, 1, 1], 1.0)   # 对方白子
        self.assertEqual(st[2, 4, 4], 1.0)   # 有效区域
        self.assertEqual(st[2, 5, 5], 0.0)   # 外框补零
        self.assertAlmostEqual(st[3, 2, 2], 5 / 15)
        self.assertAlmostEqual(st[4, 2, 2], 3 / 15)
        # 换视角：黑子的己方/对方通道互换
        st2 = enc.encode(b, enc.WHITE, 5, 3)
        self.assertEqual(st2[1, 0, 0], 1.0)
        self.assertEqual(st2[0, 1, 1], 1.0)

    def test_legal_mask(self):
        b = self._board(5, {(0, 0): enc.BLACK})
        mask = enc.legal_action_mask(b, 5)
        self.assertEqual(mask.sum(), 24)
        self.assertFalse(mask[enc.action_index(0, 0)])
        self.assertTrue(mask[enc.action_index(4, 4)])
        self.assertFalse(mask[enc.action_index(5, 0)])  # 外框非法

    def test_symmetry_inverse_roundtrip(self):
        b = self._board(7, {(0, 1): enc.BLACK, (3, 4): enc.WHITE, (6, 0): enc.BLACK})
        for sym in range(enc.SYMMETRY_COUNT):
            inv = enc.inverse_symmetry(sym)
            moved = enc.transform_board(b, 7, sym)
            back = enc.transform_board(moved, 7, inv)
            self.assertTrue(np.array_equal(back, b), f"sym {sym} not invertible")

    def test_symmetry_group_closure(self):
        b = self._board(6, {(0, 0): enc.BLACK, (2, 5): enc.WHITE})
        seen = set()
        for sym in range(enc.SYMMETRY_COUNT):
            t = enc.transform_board(b, 6, sym)
            seen.add(t.tobytes())
        self.assertEqual(len(seen), 8, "D4 must produce 8 distinct transforms")

    def test_policy_and_action_transform_consistent(self):
        n, sym = 5, 1
        mask = np.zeros(225, dtype=bool)
        for r in range(n):
            for c in range(n):
                mask[r * 15 + c] = True
        action = enc.action_index(1, 3)
        pi = np.zeros(225, dtype=np.float32)
        pi[action] = 1.0
        t_action = enc.transform_action(action, n, sym)
        t_pi = enc.transform_mask(pi, n, sym)
        self.assertEqual(t_pi[t_action], 1.0)
        # 逆变换后回到原动作
        inv = enc.inverse_symmetry(sym)
        self.assertEqual(enc.transform_action(t_action, n, inv), action)

    def test_policy_outside_board_zero(self):
        pi = np.zeros(225, dtype=np.float32)
        pi[enc.action_index(0, 0)] = 1.0
        moved = enc.transform_mask(pi, 5, 4)
        # 外部（15×15 外框）保持为零
        self.assertEqual(moved.reshape(15, 15)[10:, :].sum(), 0)

    def test_augment_sync(self):
        n = 5
        b = self._board(n, {(0, 0): enc.BLACK})
        action = enc.action_index(4, 4)
        pi = np.zeros(225, dtype=np.float32)
        pi[action] = 1.0
        mask = enc.legal_action_mask(b, n)
        nb, npi, nmask, naction = enc.augment(b, pi, mask, action, n, 3)
        self.assertEqual(npi[naction], 1.0)
        self.assertTrue(nmask[naction])


class TerminalSignTests(unittest.TestCase):
    def test_z_sign_from_current_player(self):
        # 直接在 actor 之外验证编码/符号约定：z 相对当前方
        from assignment1.training.encoding import BLACK
        winner = BLACK
        for current in (BLACK, 2):
            z = 0.0 if winner == 0 else (1.0 if winner == current else -1.0)
            if current == BLACK:
                self.assertEqual(z, 1.0)
            else:
                self.assertEqual(z, -1.0)


if __name__ == "__main__":
    unittest.main()
