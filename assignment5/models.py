"""Model definitions for BME1322 Assignment 5: MLP, Small CNN, and Small ViT.

All models are trained strictly from random initialization (no pretrained weights).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPClassifier(nn.Module):
    """Model A (§4.2): space-agnostic MLP baseline.

    Architecture: Flatten(2352) -> Linear(H) -> BN -> ReLU -> Linear(H) -> BN -> ReLU -> Linear(7).
    H=256 (~0.671M params) matches the parameter budget; H=512 (~1.472M) tests width capacity.
    """

    def __init__(self, num_classes: int = 7, hidden: int = 256, img_size: int = 28):
        super().__init__()
        in_features = 3 * img_size * img_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _conv_bn_relu(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=False),
    )


class CNNClassifier(nn.Module):
    """Model B (§4.3): compact three-stage CNN with BatchNorm and GAP head.

    Downsampling is 28 -> 14 -> 7 (total stride 4), keeping the final convolutional
    feature map at 7x7 so Grad-CAM aligns cell-by-cell with ViT's 7x7 patch grid.
    With widths=(48, 96, 192), parameter count is 646,807 (0.647M).
    """

    def __init__(self, num_classes: int = 7, widths: Sequence[int] = (48, 96, 192)):
        super().__init__()
        w1, w2, w3 = (int(widths[0]), int(widths[1]), int(widths[2]))
        self.stem = _conv_bn_relu(3, w1)
        self.stage1 = nn.Sequential(_conv_bn_relu(w1, w1), nn.MaxPool2d(kernel_size=2))
        self.stage2 = nn.Sequential(
            _conv_bn_relu(w1, w2),
            _conv_bn_relu(w2, w2),
            nn.MaxPool2d(kernel_size=2),
        )
        self.stage3 = nn.Sequential(_conv_bn_relu(w2, w3), _conv_bn_relu(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def get_last_conv_module(self) -> nn.Module:
        """Return the module producing the final 7x7xC spatial feature map."""
        return self.stage3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stage3(self.stage2(self.stage1(self.stem(x))))
        pooled = F.adaptive_avg_pool2d(feat, 1).flatten(1)
        return self.head(pooled)


class TransformerEncoderBlock(nn.Module):
    """Pre-LN Transformer block returning optional self-attention weights."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        need_weights: bool = False,
        average_attn_weights: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(
            h,
            h,
            h,
            need_weights=need_weights,
            average_attn_weights=average_attn_weights,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class ViTClassifier(nn.Module):
    """Model C (§4.4): compact ViT aligned with CNN budget and 7x7 spatial grid.

    Patch 4x4 -> 7x7 = 49 tokens + 1 CLS = 50 tokens; dim=128, depth=4, heads=4,
    MLP ratio 2 (hidden=256); ~0.544M parameters.
    """

    def __init__(
        self,
        num_classes: int = 7,
        img_size: int = 28,
        patch_size: int = 4,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        zero_pos_embed: bool = False,
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size})")
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        self.blocks = nn.ModuleList(
            [TransformerEncoderBlock(dim=dim, heads=heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

        if zero_pos_embed:
            with torch.no_grad():
                self.pos_embed.zero_()
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        average_attn_weights: bool = True,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed

        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, weights = blk(
                tokens,
                need_weights=return_attention,
                average_attn_weights=average_attn_weights,
            )
            if return_attention:
                assert weights is not None
                attns.append(weights)

        logits = self.head(self.norm(tokens)[:, 0])
        if return_attention:
            return logits, attns
        return logits


def default_model_config(arch: str, **overrides: Any) -> Dict[str, Any]:
    """Create a canonical JSON-serializable model configuration dictionary."""
    arch_l = arch.lower()
    if arch_l == "mlp":
        cfg: Dict[str, Any] = {"arch": "mlp", "num_classes": 7, "hidden": 256, "img_size": 28}
    elif arch_l == "cnn":
        cfg = {"arch": "cnn", "num_classes": 7, "widths": [48, 96, 192]}
    elif arch_l == "vit":
        cfg = {
            "arch": "vit",
            "num_classes": 7,
            "img_size": 28,
            "patch_size": 4,
            "dim": 128,
            "depth": 4,
            "heads": 4,
            "mlp_ratio": 2.0,
            "zero_pos_embed": False,
        }
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def build_model(model_config: Dict[str, Any]) -> nn.Module:
    """Reconstruct a model purely from a serialized model_config dictionary."""
    cfg = dict(model_config)
    arch = cfg.pop("arch").lower()
    if arch == "mlp":
        return MLPClassifier(**cfg)
    if arch == "cnn":
        return CNNClassifier(**cfg)
    if arch == "vit":
        return ViTClassifier(**cfg)
    raise ValueError(f"Unsupported architecture in model_config: {arch}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
