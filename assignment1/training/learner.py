# -*- coding: utf-8 -*-
"""监督热身与策略/价值更新（PyTorch）。

- 策略损失：在合法掩码上对 π 做 masked cross-entropy。
- 价值损失：对真实 z 做 MSE。
- 两项由独立的样本掩码控制；不在缺标签的样本上生成假目标。
- 教师热身（B1 动作 one-hot）只预训练策略，不把启发式分数当价值。
- 权重衰减通过优化器实现；AMP scaler 在启用且设备支持时保存/恢复。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .encoding import legal_action_mask


class LearnerError(RuntimeError):
    pass


def derive_mask(states):
    """从编码状态推导合法掩码：有效区域内且无双方棋子。返回 (B, 225)。"""
    valid = states[:, 2] > 0.5
    occupied = (states[:, 0] > 0.5) | (states[:, 1] > 0.5)
    mask = (valid & ~occupied).reshape(states.shape[0], -1)
    return mask


class Learner:
    def __init__(self, model, cfg, *, device="cpu"):
        self.model = model
        self.cfg = cfg
        self.device = torch.device(device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg["lr"],
            weight_decay=cfg["weight_decay"])
        self.use_amp = bool(cfg.get("amp")) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.updates = 0
        # 学习率分段衰减：milestones 是绝对更新数，完成数每越过一个就乘一次 factor。
        # 档位只由 self.updates 推导，因此检查点恢复后自动落回同一档，无需额外状态。
        self.base_lr = float(cfg["lr"])
        self.lr_decay_steps = sorted(int(s) for s in (cfg.get("lr_decay_steps") or []))
        self.lr_decay_factor = float(cfg.get("lr_decay_factor", 0.5))
        self._apply_lr()

    def current_lr(self):
        """当前档位学习率；milestones 为空时恒为 base_lr。"""
        passed = sum(1 for step in self.lr_decay_steps if self.updates >= step)
        return self.base_lr * (self.lr_decay_factor ** passed)

    def _apply_lr(self):
        lr = self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    # ---- 训练步 ----
    def _masked_policy_loss(self, logits, pi, mask, weight):
        log_probs = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=1)
        per = -(pi * log_probs).sum(dim=1)
        return per, weight

    def train_step(self, batch):
        states = torch.from_numpy(np.asarray(batch["states"], dtype=np.float32)).to(self.device)
        pis = torch.from_numpy(np.asarray(batch["pis"], dtype=np.float32)).to(self.device)
        zs = torch.from_numpy(np.asarray(batch["zs"], dtype=np.float32)).to(self.device)
        policy_sel = torch.from_numpy(np.asarray(batch["policy_mask"], dtype=bool)).to(self.device)
        value_sel = torch.from_numpy(np.asarray(batch["value_mask"], dtype=bool)).to(self.device)
        mask = derive_mask(states)
        lr = self._apply_lr()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            logits, value = self.model(states)
            policy_loss = torch.zeros((), device=self.device)
            if bool(policy_sel.any()):
                per, _ = self._masked_policy_loss(
                    logits[policy_sel], pis[policy_sel], mask[policy_sel],
                    self.cfg["policy_weight"])
                policy_loss = self.cfg["policy_weight"] * per.mean()
            value_loss = torch.zeros((), device=self.device)
            if bool(value_sel.any()):
                value_loss = self.cfg["value_weight"] * F.mse_loss(
                    value[value_sel], zs[value_sel])
            loss = policy_loss + value_loss
        if not bool(torch.isfinite(loss)):
            raise LearnerError("non-finite loss; optimizer update refused")
        if self.use_amp:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.get("grad_clip", 1.0), error_if_nonfinite=True)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.get("grad_clip", 1.0), error_if_nonfinite=True)
            self.optimizer.step()
        self.updates += 1
        return {
            "loss": float(loss.detach().cpu()),
            "policy_loss": float(policy_loss.detach().cpu()),
            "value_loss": float(value_loss.detach().cpu()),
            "grad_norm": float(grad_norm.detach().cpu()) if torch.is_tensor(grad_norm) else float(grad_norm),
            "policy_positions": int(policy_sel.sum()),
            "value_positions": int(value_sel.sum()),
            "lr": lr,
            "update": self.updates,
        }

    def warmstart_step(self, batch, *, weight=None):
        """教师策略热身：只优化策略项（B1 动作 one-hot）。"""
        states = torch.from_numpy(np.asarray(batch["states"], dtype=np.float32)).to(self.device)
        pis = torch.from_numpy(np.asarray(batch["pis"], dtype=np.float32)).to(self.device)
        mask = derive_mask(states)
        sel = torch.from_numpy(np.asarray(batch["policy_mask"], dtype=bool)).to(self.device)
        if not bool(sel.any()):
            raise LearnerError("teacher batch has no policy labels")
        w = self.cfg.get("teacher_policy_weight", 1.0) if weight is None else weight
        lr = self._apply_lr()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        logits, _ = self.model(states[sel])
        log_probs = F.log_softmax(logits.masked_fill(~mask[sel], -1e9), dim=1)
        loss = w * (-(pis[sel] * log_probs).sum(dim=1)).mean()
        if not bool(torch.isfinite(loss)):
            raise LearnerError("non-finite teacher loss; optimizer update refused")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.get("grad_clip", 1.0), error_if_nonfinite=True)
        self.optimizer.step()
        self.updates += 1
        return {"loss": float(loss.detach().cpu()),
                "policy_positions": int(sel.sum()),
                "grad_norm": float(grad_norm.detach().cpu()),
                "lr": lr,
                "update": self.updates}

    # ---- 状态 ----
    def state_dict(self):
        state = {
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "updates": self.updates,
        }
        return state

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state:
            self.scaler.load_state_dict(state["scaler"])
        self.updates = int(state.get("updates", 0))
        # 优化器状态里带着保存时的 lr；档位以当前配置为准，恢复后重新套用一次。
        self._apply_lr()
