# -*- coding: utf-8 -*-
"""T1/T5：样本 schema、分片原子发布/拒收、有界 replay 与隔离。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from assignment1.training import encoding as enc
from assignment1.training.replay import ReplayBuffer, ReplayError
from assignment1.training.samples import (SampleError, make_sample, read_shard,
                                          validate_sample, write_shard)

BLACK, WHITE = enc.BLACK, enc.WHITE


def sample(source="self", pi=True, z=1.0, game_id="g1", ply=1, player=BLACK):
    n, k = 5, 3
    board = np.zeros((n, n), dtype=np.int8)
    mask = enc.legal_action_mask(board, n)
    action = enc.action_index(2, 2)
    pi_arr = None
    kind = "none"
    if pi:
        pi_arr = np.zeros(225, dtype=np.float32)
        pi_arr[action] = 1.0
        kind = "search_pi"
    return make_sample(
        n=n, k=k, game_id=game_id, opening_family="center", ply=ply,
        current_player=player, state=enc.encode(board, player, n, k),
        mask=mask, action=action, pi=pi_arr, z=z, policy_target_kind=kind,
        source=source, self_version="v0", opp_version="v0",
        search={"simulations": 8, "time_limit_s": 0.0}, seed=1)


class SampleTests(unittest.TestCase):
    def test_valid_sample(self):
        validate_sample(sample())

    def test_illegal_pi_rejected(self):
        s = sample()
        s["pi"][~s["mask"]] = 0.0
        s["pi"][enc.action_index(4, 4)] = 0.5
        with self.assertRaises(SampleError):
            validate_sample(s)

    def test_pi_kind_mismatch_rejected(self):
        s = sample()
        s["policy_target_kind"] = "none"
        with self.assertRaises(SampleError):
            validate_sample(s)

    def test_mask_outside_board_rejected(self):
        s = sample()
        s["mask"][enc.action_index(10, 10)] = True
        with self.assertRaises(SampleError):
            validate_sample(s)

    def test_action_not_in_mask_rejected(self):
        s = sample()
        s["action"] = enc.action_index(10, 10)  # 外框，掩码为 False
        with self.assertRaises(SampleError):
            validate_sample(s)

    def test_bad_z_rejected(self):
        with self.assertRaises(SampleError):
            sample(z=0.5)


class ShardTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            samples = [sample(ply=i + 1) for i in range(4)]
            entry = write_shard(td, samples)
            self.assertEqual(entry["count"], 4)
            read = read_shard(Path(td) / entry["file"])
            self.assertEqual(len(read), 4)
            self.assertTrue(np.allclose(read[0]["state"], samples[0]["state"]))

    def test_corrupt_shard_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            entry = write_shard(td, [sample()])
            path = Path(td) / entry["file"]
            raw = bytearray(path.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            path.write_bytes(bytes(raw))
            with self.assertRaises(SampleError):
                read_shard(path)


class ReplayTests(unittest.TestCase):
    def _buffer_with(self, td, specs):
        buf = ReplayBuffer(1000)
        for i, (source, count) in enumerate(specs):
            samples = [sample(source=source, game_id=f"g{i}", ply=j + 1)
                       for j in range(count)]
            buf.save_and_add(td, samples, checkpoint_id=f"ckpt{i}",
                             name_hint=f"shard{i}")
        return buf

    def test_source_stratified_sampling(self):
        with tempfile.TemporaryDirectory() as td:
            buf = self._buffer_with(td, [("self", 4), ("matchup", 4)])
            rng = np.random.default_rng(0)
            batch = buf.sample_batch(32, rng, source_weights={"self": 1.0})
            self.assertTrue(all(m["source"] == "self" for m in batch["meta"]))
            batch2 = buf.sample_batch(32, rng, source_weights={"matchup": 1.0})
            self.assertTrue(all(m["source"] == "matchup" for m in batch2["meta"]))

    def test_capacity_eviction(self):
        with tempfile.TemporaryDirectory() as td:
            buf = ReplayBuffer(5)
            for i in range(3):
                samples = [sample(game_id=f"g{i}", ply=j + 1) for j in range(3)]
                buf.save_and_add(td, samples, checkpoint_id="c", name_hint=f"s{i}")
            self.assertLessEqual(buf.total_positions, 5)

    def test_quarantine_and_retain(self):
        with tempfile.TemporaryDirectory() as td:
            buf = self._buffer_with(td, [("self", 3), ("matchup", 3)])
            index = buf.snapshot_index()
            keep = {index[0]["sha256"]}
            dropped = buf.retain_only(keep)
            self.assertEqual(len(dropped), 1)
            self.assertEqual(buf.total_positions, 3)
            moved = buf.quarantine_files(dropped, Path(td) / "quarantine")
            self.assertEqual(len(moved), 1)
            self.assertTrue((Path(td) / "quarantine" / dropped[0]["file"]).exists())
            # 空 keep 也必须清空并隔离文件
            dropped_all = buf.retain_only(set())
            self.assertEqual(buf.total_positions, 0)
            self.assertTrue(dropped_all)

    def test_empty_replay_errors(self):
        buf = ReplayBuffer(10)
        with self.assertRaises(ReplayError):
            buf.sample_batch(4, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
