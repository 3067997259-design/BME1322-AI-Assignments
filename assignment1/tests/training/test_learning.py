# -*- coding: utf-8 -*-
"""T2：双头网络、策略/价值损失、混合大小批次、教师热身不污染价值。"""
import unittest

import numpy as np

from assignment1.training import encoding as enc

try:
    import torch  # noqa: F401
    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False

BLACK, WHITE = enc.BLACK, enc.WHITE


def make_batch(rules=((5, 3),), *, action=None, pi=True, z=1.0):
    states, pis, actions, zs, pmask, vmask = [], [], [], [], [], []
    for i, (n, k) in enumerate(rules):
        board = np.zeros((n, n), dtype=np.int8)
        mask = enc.legal_action_mask(board, n)
        a = enc.action_index(n // 2, n // 2) if action is None else action
        pi_arr = np.zeros(225, dtype=np.float32)
        pi_arr[a] = 1.0
        states.append(enc.encode(board, BLACK, n, k))
        pis.append(pi_arr)
        actions.append(a)
        zs.append(z)
        pmask.append(bool(pi))
        vmask.append(z is not None)
    return {"states": np.stack(states).astype(np.float32),
            "pis": np.stack(pis).astype(np.float32),
            "actions": np.asarray(actions), "zs": np.asarray(zs, dtype=np.float32),
            "policy_mask": np.asarray(pmask, dtype=bool),
            "value_mask": np.asarray(vmask, dtype=bool), "meta": [{}] * len(rules)}


@unittest.skipUnless(HAS_TORCH, "torch not available")
class NetworkTests(unittest.TestCase):
    def test_forward_shapes(self):
        import torch
        from assignment1.training.network import build_network
        net = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        x = torch.zeros(3, 5, 15, 15)
        logits, value = net(x)
        self.assertEqual(tuple(logits.shape), (3, 225))
        self.assertEqual(tuple(value.shape), (3,))
        self.assertTrue(bool((value.abs() <= 1.0).all()))

    def test_mixed_size_batch_and_grads(self):
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        net = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        learner = Learner(net, _learner_cfg())
        before = [p.detach().clone() for p in net.parameters()]
        metrics = learner.train_step(make_batch(rules=((5, 3), (9, 4), (15, 5))))
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertTrue(np.isfinite(metrics["grad_norm"]))
        changed = any(not torch_equal(a, b) for a, b in zip(before, net.parameters()))
        self.assertTrue(changed, "parameters did not change after an update")

    def test_illegal_action_zero_probability(self):
        from assignment1.training.evaluator import Evaluator, ModelRegistry
        from assignment1.training.network import build_network
        net = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        registry = ModelRegistry(device="cpu")
        registry.register("m", net)
        evaluator = Evaluator(registry)
        board = np.zeros((5, 5), dtype=np.int8)
        priors, value = evaluator.evaluate_state(board, BLACK, 5, 3, "m")
        mask = enc.legal_action_mask(board, 5)
        self.assertEqual(float(priors[~mask].sum()), 0.0)
        self.assertAlmostEqual(float(priors.sum()), 1.0, places=5)

    def test_overfit_tiny_exact_data(self):
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        import torch
        torch.manual_seed(0)
        net = build_network({"channels": 16, "blocks": 2, "groups": 4, "value_hidden": 32})
        learner = Learner(net, _learner_cfg(lr=0.01))
        target = enc.action_index(3, 3)
        batch = make_batch(action=target)
        x = torch.from_numpy(batch["states"])
        with torch.no_grad():
            logits, _ = net(x)
            p0 = float(torch.softmax(logits, dim=1)[0, target])
        for _ in range(120):
            learner.train_step(batch)
        with torch.no_grad():
            logits, _ = net(x)
            probs = torch.softmax(logits, dim=1)[0]
            p1 = float(probs[target])
            argmax = int(probs.argmax())
        self.assertGreater(p1, p0)
        self.assertGreater(p1, 0.9)
        self.assertEqual(argmax, target)

    def test_warmstart_does_not_train_value_head(self):
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        net = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        learner = Learner(net, _learner_cfg())
        value_before = [p.detach().clone() for p in net.value_fc1.parameters()]
        # 教师热身：即使 batch 里带 z，也不应更新价值头
        learner.warmstart_step(make_batch(z=1.0))
        value_after = list(net.value_fc1.parameters())
        for a, b in zip(value_before, value_after):
            self.assertTrue(torch_equal(a, b), "value head changed during policy-only warmstart")

    def test_lr_decay_schedule_and_resume(self):
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        cfg = _learner_cfg()
        cfg["lr_decay_steps"] = [2, 4]
        cfg["lr_decay_factor"] = 0.5
        arch = {"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32}
        learner = Learner(build_network(arch), cfg)
        batch = make_batch()
        seen = [learner.train_step(batch)["lr"] for _ in range(5)]
        for got, want in zip(seen, [0.002, 0.002, 0.001, 0.001, 0.0005]):
            self.assertAlmostEqual(got, want, places=12)
        # 档位只由 updates 推导：恢复后必须落回同一档，而不是沿用保存时的 lr
        restored = Learner(build_network(arch), cfg)
        restored.load_state_dict(learner.state_dict())
        self.assertEqual(restored.updates, 5)
        self.assertAlmostEqual(restored.current_lr(), 0.0005, places=12)
        self.assertAlmostEqual(restored.optimizer.param_groups[0]["lr"], 0.0005, places=12)

    def test_no_milestones_keeps_constant_lr(self):
        from assignment1.training.learner import Learner
        from assignment1.training.network import build_network
        net = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
        learner = Learner(net, _learner_cfg())
        batch = make_batch()
        seen = {learner.train_step(batch)["lr"] for _ in range(3)}
        self.assertEqual(len(seen), 1)
        self.assertAlmostEqual(next(iter(seen)), 0.002, places=12)


class LrDecayConfigTests(unittest.TestCase):
    def test_lr_decay_steps_validation(self):
        from assignment1.training.config import (ConfigError, default_config,
                                                 validate_config)
        for bad in ([0], [3, 2], [2, 2], ["3"], True, []):
            cfg = default_config()
            cfg["learner"]["lr_decay_steps"] = bad
            with self.assertRaises(ConfigError):
                validate_config(cfg)
        cfg = default_config()
        cfg["learner"]["lr_decay_steps"] = [2500, 3750]
        cfg["learner"]["lr_decay_factor"] = 0.5
        validate_config(cfg)
        cfg["learner"]["lr_decay_factor"] = 2.0
        with self.assertRaises(ConfigError):
            validate_config(cfg)


def torch_equal(a, b):
    import torch
    return bool(torch.allclose(a, b))


def _learner_cfg(lr=0.002):
    return {"lr": lr, "weight_decay": 0.0, "policy_weight": 1.0,
            "value_weight": 1.0, "amp": False, "grad_clip": 1.0,
            "teacher_policy_weight": 1.0}


if __name__ == "__main__":
    unittest.main()
