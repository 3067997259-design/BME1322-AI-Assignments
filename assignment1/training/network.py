# -*- coding: utf-8 -*-
"""共享策略/价值网络（PyTorch）。

第一版小型网络：64 通道、4 个残差块、GroupNorm；策略头输出 225 logits，
价值头在有效区域做 masked pooling 后经 MLP + tanh 输出标量。同一个网络处理
不同 N/K（由编码通道注入 N/15、K/15），不按棋盘大小拆专家。

需要 PyTorch；导入本模块即意味着研究依赖可用。
"""
from __future__ import annotations

import hashlib
import io

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MAX_BOARD
from .encoding import NUM_ACTIONS

ARCH_SCHEMA = "gomoku-net/v1"
BOARD = MAX_BOARD


class ResidualBlock(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x):
        y = F.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return F.relu(x + y)


class GomokuNet(nn.Module):
    """共享双头网络；输入 (B, 5, 15, 15)。"""

    def __init__(self, channels=64, blocks=4, groups=8, value_hidden=128):
        super().__init__()
        if channels % groups:
            raise ValueError("channels must be divisible by groups")
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.groups = int(groups)
        self.value_hidden = int(value_hidden)
        self.stem = nn.Sequential(
            nn.Conv2d(5, channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, channels), nn.ReLU(inplace=True))
        self.res = nn.Sequential(*[ResidualBlock(channels, groups) for _ in range(blocks)])
        # 策略头：1x1 卷积保持空间结构，输出 225 logits
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False),
            nn.GroupNorm(min(groups, 8), 32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1))
        self.value_fc1 = nn.Linear(channels * 2, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, 1)

    def arch_config(self):
        return {"schema": ARCH_SCHEMA, "channels": self.channels,
                "blocks": self.blocks, "groups": self.groups,
                "value_hidden": self.value_hidden}

    def forward(self, x):
        if x.dim() != 4 or x.shape[1] != 5:
            raise ValueError(f"expected (B,5,15,15), got {tuple(x.shape)}")
        h = self.res(self.stem(x))
        logits = self.policy_conv(h).reshape(x.shape[0], NUM_ACTIONS)
        valid = x[:, 2:3, :, :]
        denom = valid.sum(dim=(2, 3)).clamp(min=1.0)
        masked_mean = (h * valid).sum(dim=(2, 3)) / denom
        masked_max = (h - 1e6 * (1.0 - valid)).amax(dim=(2, 3))
        pooled = torch.cat([masked_mean, masked_max], dim=1)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(pooled)))).squeeze(1)
        return logits, value


def build_network(net_cfg):
    return GomokuNet(channels=net_cfg["channels"], blocks=net_cfg["blocks"],
                     groups=net_cfg["groups"], value_hidden=net_cfg["value_hidden"])


def state_dict_hash(model):
    """参数内容哈希；用于推理缓存键（同一模型内容才复用先验/价值）。"""
    buffer = io.BytesIO()
    sd = model.state_dict()
    for key in sorted(sd):
        tensor = sd[key].detach().cpu().contiguous()
        buffer.write(key.encode("utf-8"))
        buffer.write(str(tuple(tensor.shape)).encode("ascii"))
        buffer.write(tensor.numpy().tobytes())
    return hashlib.sha256(buffer.getvalue()).hexdigest()[:32]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
