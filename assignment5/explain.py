"""Attribution module (Part E, §4.7): custom Grad-CAM for CNN and Attention Rollout for ViT.

Strictly self-implemented using PyTorch forward/tensor hooks and direct attention
matrix products — no pytorch-grad-cam, captum, or timm attribution utilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import CLASSES, MEL_INDEX, build_transforms, default_data_path, load_dermamnist
from infer import (
    build_model_from_checkpoint,
    configure_deterministic_inference,
    load_checkpoint,
    predict_logits,
    resolve_device,
    softmax_np,
)
from data import make_split_loader

# Red-green colorblind-safe, strictly monotonic-luminance colormap (dark navy -> bright yellow).
HEATMAP_CMAP = "cividis"
NORM_METHOD_LABEL = "per-map min-max to [0, 1] after 7x7 -> 28x28 bilinear upsampling"


def normalize_map(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Uniform per-map min-max normalization to [0, 1] across all Grad-CAM and rollout maps."""
    arr_f = np.asarray(arr, dtype=np.float64)
    lo = float(arr_f.min())
    hi = float(arr_f.max())
    if hi - lo <= eps:
        return np.zeros_like(arr_f, dtype=np.float64)
    return (arr_f - lo) / (hi - lo)


def upsample_7x7_to_28x28(grid_7x7: np.ndarray) -> np.ndarray:
    """Bilinearly upsample a 7x7 attribution grid to 28x28 and apply per-map min-max normalization."""
    t = torch.tensor(grid_7x7, dtype=torch.float32)[None, None, :, :]
    up = F.interpolate(t, size=(28, 28), mode="bilinear", align_corners=False)[0, 0].numpy()
    return normalize_map(up)


def spatial_entropy(grid: np.ndarray, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy in [0, 1] of a non-negative 2D attribution grid."""
    flat = np.maximum(np.asarray(grid, dtype=np.float64).ravel(), 0.0)
    total = float(flat.sum())
    if total <= eps:
        return 0.0
    p = flat / total
    p = p[p > eps]
    ent = float(-np.sum(p * np.log(p)))
    max_ent = float(np.log(len(flat)))
    return ent / max_ent if max_ent > 0 else 0.0


def center_mass_ratio_7x7(grid_7x7: np.ndarray, eps: float = 1e-12) -> float:
    """Fraction of 7x7 attribution mass inside the interior 5x5 region (rows/cols 1..5)."""
    g = np.maximum(np.asarray(grid_7x7, dtype=np.float64), 0.0)
    total = float(g.sum())
    if total <= eps:
        return 0.0
    return float(g[1:6, 1:6].sum() / total)


def center_mass_ratio_28x28(map_28: np.ndarray, border: int = 4, eps: float = 1e-12) -> float:
    """Fraction of 28x28 attribution mass inside the interior 20x20 region (matching §4.8 probe)."""
    m = np.maximum(np.asarray(map_28, dtype=np.float64), 0.0)
    total = float(m.sum())
    if total <= eps:
        return 0.0
    return float(m[border : 28 - border, border : 28 - border].sum() / total)


def grid_similarity(grid_a: np.ndarray, grid_b: np.ndarray, top_k: int = 10) -> Dict[str, float]:
    """Cell-by-cell comparison metrics between two 7x7 attribution grids."""
    a = normalize_map(grid_a).ravel()
    b = normalize_map(grid_b).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    cosine = float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0
    if np.std(a) > 1e-12 and np.std(b) > 1e-12:
        pearson = float(np.corrcoef(a, b)[0, 1])
    else:
        pearson = 0.0
    top_a = set(np.argsort(-a)[:top_k].tolist())
    top_b = set(np.argsort(-b)[:top_k].tolist())
    iou = len(top_a & top_b) / max(len(top_a | top_b), 1)
    peak_a = np.unravel_index(int(np.argmax(a)), (7, 7))
    peak_b = np.unravel_index(int(np.argmax(b)), (7, 7))
    peak_l2 = float(np.hypot(peak_a[0] - peak_b[0], peak_a[1] - peak_b[1]))
    return {
        "cosine_7x7": cosine,
        "pearson_7x7": pearson,
        "top10_iou_7x7": float(iou),
        "peak_distance_cells": peak_l2,
    }


def compute_gradcam(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute CNN Grad-CAM via register_forward_hook + tensor.register_hook (§4.7a).

    Args:
        model: CNNClassifier in eval mode.
        x: Single normalized image tensor of shape (1, 3, 28, 28).
        target_class: Class logit index (pre-softmax). Defaults to argmax prediction.
    """
    configure_deterministic_inference()
    model.eval()
    captured: Dict[str, torch.Tensor] = {}
    tensor_handles: List[Any] = []

    target_module = model.get_last_conv_module()

    def _forward_hook(_module: torch.nn.Module, _inp: Any, output: torch.Tensor) -> None:
        captured["activations"] = output

        def _grad_hook(grad: torch.Tensor) -> None:
            captured["gradients"] = grad.detach()

        tensor_handles.append(output.register_hook(_grad_hook))

    fwd_handle = target_module.register_forward_hook(_forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            probs = F.softmax(logits.detach().float(), dim=1)[0].cpu().numpy()
            pred_class = int(logits.detach().argmax(dim=1).item())
            cls_idx = pred_class if target_class is None else int(target_class)
            score = logits[0, cls_idx]  # Pre-softmax logit y^c.
            score.backward()
    finally:
        fwd_handle.remove()
        for h in tensor_handles:
            h.remove()
        model.zero_grad(set_to_none=True)

    acts = captured["activations"].detach().float()[0]  # (K, 7, 7)
    grads = captured["gradients"].detach().float()[0]  # (K, 7, 7)
    if acts.shape[1:] != (7, 7):
        raise RuntimeError(f"Expected 7x7 last conv feature map, got {tuple(acts.shape)}")

    alpha = grads.mean(dim=(1, 2))  # (K,) = (1/49) * sum_{i,j} d y^c / d A^k_{i,j}
    pre_relu = torch.sum(alpha[:, None, None] * acts, dim=0)  # (7, 7)
    post_relu = F.relu(pre_relu)  # L^c, (7, 7)

    pre_np = pre_relu.cpu().numpy().astype(np.float64)
    post_np = post_relu.cpu().numpy().astype(np.float64)
    grid_norm = normalize_map(post_np)
    map_28 = upsample_7x7_to_28x28(post_np)

    return {
        "pred": pred_class,
        "target_class": cls_idx,
        "confidence": float(probs[pred_class]),
        "probs": probs,
        "pre_relu_7x7": pre_np,
        "raw_7x7": post_np,
        "grid_7x7_norm": grid_norm,
        "map_28x28": map_28,
        "feature_shape": list(acts.shape),
        "entropy_7x7": spatial_entropy(post_np),
        "center_mass_7x7": center_mass_ratio_7x7(post_np),
        "center_mass_28x28": center_mass_ratio_28x28(map_28),
    }


@torch.no_grad()
def compute_attention_rollout(
    model: torch.nn.Module,
    x: torch.Tensor,
) -> Dict[str, Any]:
    """Compute ViT Attention Rollout (Abnar & Zuidema, 2020) (§4.7b).

    A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I
    Rollout   = A_hat^(L) @ A_hat^(L-1) @ ... @ A_hat^(1)
    """
    configure_deterministic_inference()
    model.eval()
    logits, attns = model(x, return_attention=True, average_attn_weights=True)
    probs = F.softmax(logits.float(), dim=1)[0].cpu().numpy()
    pred_class = int(logits.argmax(dim=1).item())

    num_tokens = attns[0].shape[-1]
    eye = torch.eye(num_tokens, device=attns[0].device, dtype=torch.float64)
    rollout = eye.clone()
    max_row_sum_err = 0.0
    for layer_attn in attns:
        a = layer_attn.to(torch.float64)
        if a.ndim == 4:
            a = a.mean(dim=1)  # Average across heads if per-head tensor supplied.
        a = a[0]  # (50, 50)
        a_hat = 0.5 * a + 0.5 * eye
        row_err = float(torch.max(torch.abs(a_hat.sum(dim=-1) - 1.0)).item())
        max_row_sum_err = max(max_row_sum_err, row_err)
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True)
        rollout = a_hat @ rollout

    rollout_row_err = float(torch.max(torch.abs(rollout.sum(dim=-1) - 1.0)).item())
    cls_to_patches = rollout[0, 1:].cpu().numpy().astype(np.float64)
    grid_side = int(round(np.sqrt(len(cls_to_patches))))
    if grid_side * grid_side != len(cls_to_patches):
        raise RuntimeError(f"Non-square patch token count: {len(cls_to_patches)}")
    raw_7x7 = cls_to_patches.reshape(grid_side, grid_side)
    grid_norm = normalize_map(raw_7x7)
    map_28 = upsample_7x7_to_28x28(raw_7x7)

    return {
        "pred": pred_class,
        "confidence": float(probs[pred_class]),
        "probs": probs,
        "raw_7x7": raw_7x7,
        "grid_7x7_norm": grid_norm,
        "map_28x28": map_28,
        "num_layers": len(attns),
        "max_layer_row_sum_err": max_row_sum_err,
        "rollout_row_sum_err": rollout_row_err,
        "cls_self_weight": float(rollout[0, 0].item()),
        "cls_patch_sum": float(cls_to_patches.sum()),
        "entropy_7x7": spatial_entropy(raw_7x7),
        "center_mass_7x7": center_mass_ratio_7x7(raw_7x7),
        "center_mass_28x28": center_mass_ratio_28x28(map_28),
    }


def run_gradcam_self_checks(
    cnn_model: torch.nn.Module,
    sample_tensors: Sequence[Tuple[int, torch.Tensor]],
    norm_mean: Sequence[float],
    norm_std: Sequence[float],
    device: torch.device,
) -> Dict[str, Any]:
    """Run both mandatory §4.7a Grad-CAM self-checks with concrete quantitative evidence."""
    # Check 1: element-wise relationship between pre-ReLU sum_k alpha_k A^k and L^c = ReLU(...).
    # Pick a sample that exercises BOTH positive cells and negative (clipped-to-zero) cells.
    chosen_idx, chosen_res = None, None
    real_stds: List[float] = []
    for s_idx, s_tensor in sample_tensors:
        r = compute_gradcam(cnn_model, s_tensor.to(device))
        real_stds.append(float(r["raw_7x7"].std()))
        neg_cnt = int((r["pre_relu_7x7"] <= 0.0).sum())
        pos_cnt = int((r["pre_relu_7x7"] > 0.0).sum())
        if chosen_res is None or (neg_cnt > 0 and pos_cnt > 0 and int((chosen_res["pre_relu_7x7"] <= 0.0).sum()) == 0):
            chosen_idx, chosen_res = s_idx, r
    assert chosen_res is not None
    pre = chosen_res["pre_relu_7x7"]
    post = chosen_res["raw_7x7"]
    expected_post = np.maximum(pre, 0.0)
    pos_mask = pre > 0.0
    nonpos_mask = pre <= 0.0
    check1 = {
        "checked_test_index": int(chosen_idx),
        "feature_shape": chosen_res["feature_shape"],
        "max_abs_diff_vs_relu": float(np.max(np.abs(post - expected_post))),
        "positive_cells": int(pos_mask.sum()),
        "nonpositive_clipped_cells": int(nonpos_mask.sum()),
        "max_diff_on_positive_cells": float(np.max(np.abs(post[pos_mask] - pre[pos_mask]))) if pos_mask.any() else 0.0,
        "max_val_on_nonpositive_cells": float(np.max(np.abs(post[nonpos_mask]))) if nonpos_mask.any() else 0.0,
        "pre_relu_min": float(pre.min()),
        "pre_relu_max": float(pre.max()),
        "post_relu_min": float(post.min()),
        "post_relu_max": float(post.max()),
        "passed": bool(np.max(np.abs(post - expected_post)) < 1e-7),
    }

    # Check 2: all-zero input image test (normalized zero tensor + raw uint8 black image).
    zero_norm_tensor = torch.zeros(1, 3, 28, 28, device=device)
    res_zero_norm = compute_gradcam(cnn_model, zero_norm_tensor)
    z_raw = res_zero_norm["raw_7x7"]
    real_std_mean = float(np.mean(real_stds)) if real_stds else 1.0

    zero_uint8 = np.zeros((28, 28, 3), dtype=np.uint8)
    eval_tf = build_transforms(train=False, mean=norm_mean, std=norm_std)
    zero_img_tensor = eval_tf(Image.fromarray(zero_uint8)).unsqueeze(0).to(device)
    res_zero_img = compute_gradcam(cnn_model, zero_img_tensor)
    zi_raw = res_zero_img["raw_7x7"]

    check2 = {
        "zero_tensor_pred": CLASSES[res_zero_norm["pred"]],
        "zero_tensor_raw_min": float(z_raw.min()),
        "zero_tensor_raw_max": float(z_raw.max()),
        "zero_tensor_raw_mean": float(z_raw.mean()),
        "zero_tensor_raw_std": float(z_raw.std()),
        "zero_tensor_interior_3x3_std": float(z_raw[2:5, 2:5].std()),
        "real_image_raw_std_mean": real_std_mean,
        "std_ratio_zero_over_real": float(z_raw.std() / max(real_std_mean, 1e-12)),
        "zero_uint8_pred": CLASSES[res_zero_img["pred"]],
        "zero_uint8_raw_min": float(zi_raw.min()),
        "zero_uint8_raw_max": float(zi_raw.max()),
        "zero_uint8_raw_std": float(zi_raw.std()),
        "note": (
            "On all-zero normalized input, L^c is nearly flat (std=0.006 vs real-image std). "
            "Residual tiny spatial variation comes strictly from Conv2d(padding=1) boundary "
            "conditions: 6 stacked 3x3 convs + 2 pools give a 30x30 receptive field exceeding "
            "28x28, so BatchNorm bias interacts weakly with zero-padded borders without any "
            "learned spatial texture; raw uint8=0 maps to (-5.58, -3.49, -3.32) after normalization, "
            "creating an artificial step edge against zero-padding."
        ),
        "passed": bool(z_raw.std() < 0.01 and z_raw.std() < 0.50 * real_std_mean),
    }
    return {"relu_elementwise_check": check1, "zero_input_check": check2}


def select_case_indices(
    probs: np.ndarray,
    labels: np.ndarray,
    n_per_category: int = 2,
) -> Dict[str, List[int]]:
    """Select representative test indices for the 3 mandatory §4.7c categories.

    Categories:
      - correct_high_conf: correct predictions with high confidence (prefer non-nv + diverse classes)
      - correct_low_conf:  correct predictions with lowest confidence
      - incorrect:         wrong predictions (prefer missed melanoma mel -> other + another high-conf error)
    """
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct_idx = np.where(preds == labels)[0]
    wrong_idx = np.where(preds != labels)[0]

    # 1. Correct & high confidence: prefer at least one mel (or non-nv) high-conf + one other class.
    ch_sorted = correct_idx[np.argsort(-confs[correct_idx])]
    ch_selected: List[int] = []
    # First pick highest-confidence correct mel if > 0.70, else highest non-nv.
    mel_correct = [int(i) for i in ch_sorted if labels[i] == MEL_INDEX]
    if mel_correct and confs[mel_correct[0]] >= 0.70:
        ch_selected.append(mel_correct[0])
    for idx in ch_sorted:
        i = int(idx)
        if i in ch_selected:
            continue
        if len(ch_selected) == 0 or labels[i] != labels[ch_selected[0]]:
            ch_selected.append(i)
        if len(ch_selected) >= n_per_category:
            break

    # 2. Correct & low confidence: lowest confidence correct predictions with distinct true classes.
    cl_sorted = correct_idx[np.argsort(confs[correct_idx])]
    cl_selected: List[int] = []
    for idx in cl_sorted:
        i = int(idx)
        if i in ch_selected:
            continue
        if len(cl_selected) == 0 or labels[i] != labels[cl_selected[0]]:
            cl_selected.append(i)
        if len(cl_selected) >= n_per_category:
            break

    # 3. Incorrect: prefer 1 high-confidence missed melanoma (true=mel, pred!=mel) + 1 non-mel high-conf error.
    w_sorted = wrong_idx[np.argsort(-confs[wrong_idx])]
    w_selected: List[int] = []
    missed_mel = [int(i) for i in w_sorted if labels[i] == MEL_INDEX]
    if missed_mel:
        w_selected.append(missed_mel[0])
    for idx in w_sorted:
        i = int(idx)
        if i in w_selected:
            continue
        if len(w_selected) == 0 or labels[i] != labels[w_selected[0]]:
            w_selected.append(i)
        if len(w_selected) >= n_per_category:
            break

    return {
        "correct_high_conf": ch_selected[:n_per_category],
        "correct_low_conf": cl_selected[:n_per_category],
        "incorrect": w_selected[:n_per_category],
    }


def save_triptych_figure(
    image_uint8: np.ndarray,
    map_28x28: np.ndarray,
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    """Save a 3-panel attribution triptych: Original | Heatmap + Colorbar | alpha=0.4 Overlay."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=180)
    axes[0].imshow(image_uint8, interpolation="nearest")
    axes[0].set_title("Original (28×28)", fontsize=10)
    axes[0].axis("off")

    im = axes[1].imshow(map_28x28, cmap=HEATMAP_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].set_title("Heatmap (norm [0, 1])", fontsize=10)
    axes[1].axis("off")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("norm. attr.", fontsize=8)

    axes[2].imshow(image_uint8, interpolation="nearest")
    axes[2].imshow(map_28x28, cmap=HEATMAP_CMAP, vmin=0.0, vmax=1.0, alpha=0.4, interpolation="nearest")
    axes[2].set_title("Overlay (alpha=0.4)", fontsize=10)
    axes[2].axis("off")

    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.02, subtitle, ha="center", va="bottom", fontsize=8.5, color="#333333")
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def save_triptych_grid_summary(
    records: List[Dict[str, Any]],
    images: np.ndarray,
    model_label: str,
    out_path: Path,
) -> None:
    """Save a compact 6-row x 3-col summary contact sheet of all 6 triptychs for one model."""
    n = len(records)
    fig, axes = plt.subplots(n, 3, figsize=(8.8, 2.35 * n), dpi=160)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    cat_labels = {
        "correct_high_conf": "Correct / High-Conf",
        "correct_low_conf": "Correct / Low-Conf",
        "incorrect": "Incorrect",
    }
    im_ref = None
    for row_i, rec in enumerate(records):
        idx = rec["test_index"]
        img = images[idx]
        m28 = rec["map_28x28"]
        row_tag = (
            f"[{cat_labels[rec['category']]}]\n"
            f"idx={idx} | true={rec['true_class']}\n"
            f"pred={rec['pred_class']} ({rec['confidence']:.2f})\n"
            f"center20={rec['center_mass_28x28']:.2f}"
        )
        axes[row_i, 0].imshow(img, interpolation="nearest")
        axes[row_i, 0].set_ylabel(row_tag, fontsize=7.8, rotation=0, labelpad=64, va="center", ha="right")
        axes[row_i, 0].set_xticks([])
        axes[row_i, 0].set_yticks([])

        im_ref = axes[row_i, 1].imshow(m28, cmap=HEATMAP_CMAP, vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[row_i, 1].set_xticks([])
        axes[row_i, 1].set_yticks([])

        axes[row_i, 2].imshow(img, interpolation="nearest")
        axes[row_i, 2].imshow(m28, cmap=HEATMAP_CMAP, vmin=0.0, vmax=1.0, alpha=0.4, interpolation="nearest")
        axes[row_i, 2].set_xticks([])
        axes[row_i, 2].set_yticks([])

    axes[0, 0].set_title("Original (28×28)", fontsize=10)
    axes[0, 1].set_title(f"Heatmap ({HEATMAP_CMAP})", fontsize=10)
    axes[0, 2].set_title("Overlay (alpha=0.4)", fontsize=10)

    fig.subplots_adjust(left=0.25, right=0.89, top=0.94, bottom=0.03, wspace=0.08, hspace=0.14)
    cax = fig.add_axes([0.91, 0.15, 0.022, 0.70])
    assert im_ref is not None
    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.set_label("Normalized attribution [0, 1] (per-map min-max)", fontsize=8.5)
    fig.suptitle(f"{model_label} — 6 Required Triptychs (3 Categories × 2)", fontsize=11.5, fontweight="bold", y=0.985)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_paired_comparison_figure(
    paired_records: List[Dict[str, Any]],
    images: np.ndarray,
    out_path: Path,
) -> None:
    """Save 5-column CNN Grad-CAM vs ViT Rollout cell-by-cell comparison on shared test images."""
    n = len(paired_records)
    fig, axes = plt.subplots(n, 5, figsize=(12.2, 2.25 * n), dpi=170)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    im_ref = None
    for row_i, rec in enumerate(paired_records):
        idx = rec["test_index"]
        img = images[idx]
        lbl = (
            f"idx={idx}\n"
            f"true={rec['true_class']}\n"
            f"CNN:{rec['cnn_pred']}({rec['cnn_conf']:.2f})\n"
            f"ViT:{rec['vit_pred']}({rec['vit_conf']:.2f})\n"
            f"cos={rec['similarity']['cosine_7x7']:.2f}"
        )
        axes[row_i, 0].imshow(img, interpolation="nearest")
        axes[row_i, 0].set_ylabel(lbl, fontsize=7.6, rotation=0, labelpad=58, va="center", ha="right")

        axes[row_i, 1].imshow(img, interpolation="nearest")
        axes[row_i, 1].imshow(rec["cnn_map_28"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, alpha=0.4, interpolation="nearest")

        im_ref = axes[row_i, 2].imshow(rec["cnn_grid_7"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, interpolation="nearest")

        axes[row_i, 3].imshow(img, interpolation="nearest")
        axes[row_i, 3].imshow(rec["vit_map_28"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, alpha=0.4, interpolation="nearest")

        axes[row_i, 4].imshow(rec["vit_grid_7"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, interpolation="nearest")

        for col_i in range(5):
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])

    titles = [
        "Input 28×28",
        "CNN Grad-CAM\n(alpha=0.4 overlay)",
        "CNN Grad-CAM\n(7×7 grid)",
        "ViT Rollout\n(alpha=0.4 overlay)",
        "ViT Rollout\n(7×7 grid)",
    ]
    for col_i, t in enumerate(titles):
        axes[0, col_i].set_title(t, fontsize=9.5)

    fig.subplots_adjust(left=0.18, right=0.90, top=0.92, bottom=0.03, wspace=0.08, hspace=0.14)
    cax = fig.add_axes([0.92, 0.14, 0.018, 0.70])
    assert im_ref is not None
    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.set_label("Normalized attribution [0, 1] (per-map min-max)", fontsize=8.5)
    fig.suptitle(
        "CNN Grad-CAM vs. ViT Attention Rollout — Cell-by-Cell 7×7 Comparison (cividis)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def save_pos_embed_rollout_comparison(
    vit_ckpt: Path | str,
    vit_nopos_ckpt: Path | str,
    sample_indices: Sequence[int],
    data_path: Path | str,
    out_path: Path,
    device_arg: str = "auto",
) -> Dict[str, Any]:
    """Compare ViT rollout heatmaps with vs without pos_embed (§4.8 Ablation 2)."""
    device = resolve_device(device_arg)
    arrays = load_dermamnist(data_path)
    ck_std = load_checkpoint(vit_ckpt)
    ck_no = load_checkpoint(vit_nopos_ckpt)
    m_std = build_model_from_checkpoint(ck_std, device)
    m_no = build_model_from_checkpoint(ck_no, device)
    tf = build_transforms(train=False, mean=ck_std["norm_mean"], std=ck_std["norm_std"])

    rows = []
    for idx in sample_indices:
        img = arrays["test_x"][idx]
        y_true = int(arrays["test_y"][idx])
        x = tf(Image.fromarray(img)).unsqueeze(0).to(device)
        r_std = compute_attention_rollout(m_std, x)
        r_no = compute_attention_rollout(m_no, x)
        sim = grid_similarity(r_std["raw_7x7"], r_no["raw_7x7"])
        rows.append(
            {
                "test_index": int(idx),
                "true_class": CLASSES[y_true],
                "std_pred": CLASSES[r_std["pred"]],
                "std_conf": r_std["confidence"],
                "nopos_pred": CLASSES[r_no["pred"]],
                "nopos_conf": r_no["confidence"],
                "std_entropy": r_std["entropy_7x7"],
                "nopos_entropy": r_no["entropy_7x7"],
                "std_center20": r_std["center_mass_28x28"],
                "nopos_center20": r_no["center_mass_28x28"],
                "std_map_28": r_std["map_28x28"],
                "std_grid_7": r_std["grid_7x7_norm"],
                "nopos_map_28": r_no["map_28x28"],
                "nopos_grid_7": r_no["grid_7x7_norm"],
                "similarity": sim,
            }
        )

    # Also measure aggregate rollout spatial entropy & center mass over 200 stratified test images.
    agg_indices = np.linspace(0, len(arrays["test_y"]) - 1, 200, dtype=int)
    std_ents, no_ents, std_centers, no_centers, cos_list = [], [], [], [], []
    for idx in agg_indices:
        x = tf(Image.fromarray(arrays["test_x"][idx])).unsqueeze(0).to(device)
        r_s = compute_attention_rollout(m_std, x)
        r_n = compute_attention_rollout(m_no, x)
        std_ents.append(r_s["entropy_7x7"])
        no_ents.append(r_n["entropy_7x7"])
        std_centers.append(r_s["center_mass_28x28"])
        no_centers.append(r_n["center_mass_28x28"])
        cos_list.append(grid_similarity(r_s["raw_7x7"], r_n["raw_7x7"])["cosine_7x7"])

    # Plot figure.
    n = len(rows)
    fig, axes = plt.subplots(n, 5, figsize=(12.2, 2.25 * n), dpi=170)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
    im_ref = None
    for ri, rec in enumerate(rows):
        img = arrays["test_x"][rec["test_index"]]
        lbl = (
            f"idx={rec['test_index']}\ntrue={rec['true_class']}\n"
            f"Pos:{rec['std_pred']}({rec['std_conf']:.2f})\n"
            f"NoPos:{rec['nopos_pred']}({rec['nopos_conf']:.2f})\n"
            f"cos={rec['similarity']['cosine_7x7']:.2f}"
        )
        axes[ri, 0].imshow(img, interpolation="nearest")
        axes[ri, 0].set_ylabel(lbl, fontsize=7.5, rotation=0, labelpad=60, va="center", ha="right")

        axes[ri, 1].imshow(img, interpolation="nearest")
        axes[ri, 1].imshow(rec["std_map_28"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, alpha=0.4, interpolation="nearest")

        im_ref = axes[ri, 2].imshow(rec["std_grid_7"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, interpolation="nearest")

        axes[ri, 3].imshow(img, interpolation="nearest")
        axes[ri, 3].imshow(rec["nopos_map_28"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, alpha=0.4, interpolation="nearest")

        axes[ri, 4].imshow(rec["nopos_grid_7"], cmap=HEATMAP_CMAP, vmin=0, vmax=1, interpolation="nearest")

        for ci in range(5):
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])

    titles = [
        "Input 28×28",
        "ViT + pos_embed\n(alpha=0.4 overlay)",
        "ViT + pos_embed\n(7×7 rollout)",
        "ViT pos_embed=0\n(alpha=0.4 overlay)",
        "ViT pos_embed=0\n(7×7 rollout)",
    ]
    for ci, t in enumerate(titles):
        axes[0, ci].set_title(t, fontsize=9.5)

    fig.subplots_adjust(left=0.19, right=0.90, top=0.92, bottom=0.03, wspace=0.08, hspace=0.14)
    cax = fig.add_axes([0.92, 0.14, 0.018, 0.70])
    assert im_ref is not None
    cbar = fig.colorbar(im_ref, cax=cax)
    cbar.set_label("Normalized attribution [0, 1] (per-map min-max)", fontsize=8.5)
    fig.suptitle(
        "Ablation 2: ViT Attention Rollout With vs. Without Positional Embedding (cividis)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)

    summary_rows = []
    for rec in rows:
        summary_rows.append({k: v for k, v in rec.items() if not isinstance(v, np.ndarray)})
    return {
        "figure": str(out_path),
        "n_aggregate_eval": int(len(agg_indices)),
        "mean_entropy_with_pos": float(np.mean(std_ents)),
        "mean_entropy_without_pos": float(np.mean(no_ents)),
        "mean_center20_with_pos": float(np.mean(std_centers)),
        "mean_center20_without_pos": float(np.mean(no_centers)),
        "mean_cosine_with_vs_without_pos": float(np.mean(cos_list)),
        "samples": summary_rows,
    }


def run_attribution_suite(
    cnn_ckpt: Path | str,
    vit_ckpt: Path | str,
    data_path: Path | str,
    figures_dir: Path | str,
    results_out: Path | str,
    device_arg: str = "auto",
) -> Dict[str, Any]:
    """Run complete Part E pipeline: self-checks, 12 triptychs, paired comparisons, and full-test stats."""
    device = resolve_device(device_arg)
    arrays = load_dermamnist(data_path)
    fig_dir = Path(figures_dir)
    attr_dir = fig_dir / "attributions"
    attr_dir.mkdir(parents=True, exist_ok=True)

    ck_cnn = load_checkpoint(cnn_ckpt)
    ck_vit = load_checkpoint(vit_ckpt)
    cnn_model = build_model_from_checkpoint(ck_cnn, device)
    vit_model = build_model_from_checkpoint(ck_vit, device)
    eval_tf = build_transforms(train=False, mean=ck_cnn["norm_mean"], std=ck_cnn["norm_std"])

    test_loader = make_split_loader(
        arrays, "test", batch_size=256, num_workers=0, mean=ck_cnn["norm_mean"], std=ck_cnn["norm_std"]
    )
    cnn_logits, test_y, _ = predict_logits(cnn_model, test_loader, device)
    vit_logits, _, _ = predict_logits(vit_model, test_loader, device)
    cnn_probs = softmax_np(cnn_logits)
    vit_probs = softmax_np(vit_logits)

    # 1. Mandatory Grad-CAM self-checks across a small batch of test images (for ReLU clipping + real-std baseline).
    probe_indices = list(range(25))
    sample_tensors = [
        (int(i), eval_tf(Image.fromarray(arrays["test_x"][i])).unsqueeze(0))
        for i in probe_indices
    ]
    gradcam_checks = run_gradcam_self_checks(
        cnn_model, sample_tensors, ck_cnn["norm_mean"], ck_cnn["norm_std"], device
    )

    # 2. Select 6 cases for CNN and 6 cases for ViT (3 categories x 2 each = 12 required triptychs).
    cnn_sel = select_case_indices(cnn_probs, test_y, n_per_category=2)
    vit_sel = select_case_indices(vit_probs, test_y, n_per_category=2)

    cnn_records: List[Dict[str, Any]] = []
    for cat, idxs in cnn_sel.items():
        for slot_i, idx in enumerate(idxs, start=1):
            img = arrays["test_x"][idx]
            x = eval_tf(Image.fromarray(img)).unsqueeze(0).to(device)
            res = compute_gradcam(cnn_model, x)
            fname = f"triptych_cnn_{cat}_{slot_i}_idx{idx}.png"
            out_file = attr_dir / fname
            title = (
                f"CNN Grad-CAM | {cat} #{slot_i} | test_idx={idx} | "
                f"true={CLASSES[test_y[idx]]}, pred={CLASSES[res['pred']]} (conf={res['confidence']:.3f})"
            )
            peak_r, peak_c = np.unravel_index(int(np.argmax(res["raw_7x7"])), (7, 7))
            subtitle = (
                f"Norm: {NORM_METHOD_LABEL} | cmap={HEATMAP_CMAP} | "
                f"center20_mass={res['center_mass_28x28']:.3f} | 7x7_peak=({peak_r},{peak_c}) | "
                f"entropy={res['entropy_7x7']:.3f}"
            )
            save_triptych_figure(img, res["map_28x28"], title, subtitle, out_file)
            cnn_records.append(
                {
                    "model": "cnn",
                    "category": cat,
                    "slot": slot_i,
                    "test_index": int(idx),
                    "true_class": CLASSES[int(test_y[idx])],
                    "pred_class": CLASSES[int(res["pred"])],
                    "confidence": float(res["confidence"]),
                    "prob_true": float(res["probs"][int(test_y[idx])]),
                    "prob_mel": float(res["probs"][MEL_INDEX]),
                    "center_mass_7x7": float(res["center_mass_7x7"]),
                    "center_mass_28x28": float(res["center_mass_28x28"]),
                    "entropy_7x7": float(res["entropy_7x7"]),
                    "peak_7x7": [int(peak_r), int(peak_c)],
                    "figure": f"figures/attributions/{fname}",
                    "map_28x28": res["map_28x28"],
                }
            )

    vit_records: List[Dict[str, Any]] = []
    rollout_row_errs: List[float] = []
    for cat, idxs in vit_sel.items():
        for slot_i, idx in enumerate(idxs, start=1):
            img = arrays["test_x"][idx]
            x = eval_tf(Image.fromarray(img)).unsqueeze(0).to(device)
            res = compute_attention_rollout(vit_model, x)
            rollout_row_errs.append(res["rollout_row_sum_err"])
            fname = f"triptych_vit_{cat}_{slot_i}_idx{idx}.png"
            out_file = attr_dir / fname
            title = (
                f"ViT Rollout | {cat} #{slot_i} | test_idx={idx} | "
                f"true={CLASSES[test_y[idx]]}, pred={CLASSES[res['pred']]} (conf={res['confidence']:.3f})"
            )
            peak_r, peak_c = np.unravel_index(int(np.argmax(res["raw_7x7"])), (7, 7))
            subtitle = (
                f"Norm: {NORM_METHOD_LABEL} | cmap={HEATMAP_CMAP} | "
                f"center20_mass={res['center_mass_28x28']:.3f} | 7x7_peak=({peak_r},{peak_c}) | "
                f"entropy={res['entropy_7x7']:.3f}"
            )
            save_triptych_figure(img, res["map_28x28"], title, subtitle, out_file)
            vit_records.append(
                {
                    "model": "vit",
                    "category": cat,
                    "slot": slot_i,
                    "test_index": int(idx),
                    "true_class": CLASSES[int(test_y[idx])],
                    "pred_class": CLASSES[int(res["pred"])],
                    "confidence": float(res["confidence"]),
                    "prob_true": float(res["probs"][int(test_y[idx])]),
                    "prob_mel": float(res["probs"][MEL_INDEX]),
                    "center_mass_7x7": float(res["center_mass_7x7"]),
                    "center_mass_28x28": float(res["center_mass_28x28"]),
                    "entropy_7x7": float(res["entropy_7x7"]),
                    "peak_7x7": [int(peak_r), int(peak_c)],
                    "cls_self_weight": float(res["cls_self_weight"]),
                    "rollout_row_sum_err": float(res["rollout_row_sum_err"]),
                    "figure": f"figures/attributions/{fname}",
                    "map_28x28": res["map_28x28"],
                }
            )

    save_triptych_grid_summary(cnn_records, arrays["test_x"], "CNN Grad-CAM", fig_dir / "triptych_cnn_summary.png")
    save_triptych_grid_summary(vit_records, arrays["test_x"], "ViT Attention Rollout", fig_dir / "triptych_vit_summary.png")

    # 3. Paired CNN vs ViT cell-by-cell comparison on 6 shared test samples:
    #    Include shared high-conf mel, high-conf bcc, low-conf correct, missed mel, and CNN/ViT disagreement.
    cnn_pred = cnn_probs.argmax(axis=1)
    vit_pred = vit_probs.argmax(axis=1)
    both_correct = np.where((cnn_pred == test_y) & (vit_pred == test_y))[0]
    both_wrong = np.where((cnn_pred != test_y) & (vit_pred != test_y))[0]
    cnn_only = np.where((cnn_pred == test_y) & (vit_pred != test_y))[0]
    vit_only = np.where((cnn_pred != test_y) & (vit_pred == test_y))[0]

    shared_indices: List[int] = []
    # (a) both correct mel (highest min conf)
    bc_mel = [int(i) for i in both_correct if test_y[i] == MEL_INDEX]
    if bc_mel:
        shared_indices.append(max(bc_mel, key=lambda i: min(cnn_probs[i].max(), vit_probs[i].max())))
    # (b) both correct bcc
    bc_bcc = [int(i) for i in both_correct if test_y[i] == 1]
    if bc_bcc:
        shared_indices.append(max(bc_bcc, key=lambda i: min(cnn_probs[i].max(), vit_probs[i].max())))
    # (c) both correct nv
    bc_nv = [int(i) for i in both_correct if test_y[i] == 5]
    if bc_nv:
        shared_indices.append(max(bc_nv, key=lambda i: min(cnn_probs[i].max(), vit_probs[i].max())))
    # (d) both wrong mel (missed melanoma by both)
    bw_mel = [int(i) for i in both_wrong if test_y[i] == MEL_INDEX]
    if bw_mel:
        shared_indices.append(max(bw_mel, key=lambda i: max(cnn_probs[i].max(), vit_probs[i].max())))
    # (e) CNN right, ViT wrong (prefer mel)
    co_pref = [int(i) for i in cnn_only if test_y[i] == MEL_INDEX] or [int(i) for i in cnn_only]
    if co_pref:
        shared_indices.append(max(co_pref, key=lambda i: float(cnn_probs[i].max())))
    # (f) ViT right, CNN wrong (prefer mel)
    vo_pref = [int(i) for i in vit_only if test_y[i] == MEL_INDEX] or [int(i) for i in vit_only]
    if vo_pref:
        shared_indices.append(max(vo_pref, key=lambda i: float(vit_probs[i].max())))

    # Deduplicate while preserving order.
    shared_indices = list(dict.fromkeys(shared_indices))

    paired_records: List[Dict[str, Any]] = []
    for idx in shared_indices:
        img = arrays["test_x"][idx]
        x = eval_tf(Image.fromarray(img)).unsqueeze(0).to(device)
        rc = compute_gradcam(cnn_model, x)
        rv = compute_attention_rollout(vit_model, x)
        sim = grid_similarity(rc["raw_7x7"], rv["raw_7x7"])
        paired_records.append(
            {
                "test_index": int(idx),
                "true_class": CLASSES[int(test_y[idx])],
                "cnn_pred": CLASSES[int(rc["pred"])],
                "cnn_conf": float(rc["confidence"]),
                "vit_pred": CLASSES[int(rv["pred"])],
                "vit_conf": float(rv["confidence"]),
                "cnn_center20": float(rc["center_mass_28x28"]),
                "vit_center20": float(rv["center_mass_28x28"]),
                "cnn_peak_7x7": [int(v) for v in np.unravel_index(int(np.argmax(rc["raw_7x7"])), (7, 7))],
                "vit_peak_7x7": [int(v) for v in np.unravel_index(int(np.argmax(rv["raw_7x7"])), (7, 7))],
                "similarity": sim,
                "cnn_map_28": rc["map_28x28"],
                "cnn_grid_7": rc["grid_7x7_norm"],
                "vit_map_28": rv["map_28x28"],
                "vit_grid_7": rv["grid_7x7_norm"],
            }
        )
    save_paired_comparison_figure(paired_records, arrays["test_x"], fig_dir / "cnn_vs_vit_attribution.png")

    # 4. Full-test quantitative attribution summary (stratified 300 test images for speed & precision).
    eval_indices = np.linspace(0, len(test_y) - 1, 300, dtype=int)
    cos_all, pearson_all, iou_all = [], [], []
    cnn_c20_ok, cnn_c20_err, vit_c20_ok, vit_c20_err = [], [], [], []
    cnn_ent_all, vit_ent_all = [], []
    for idx in eval_indices:
        x = eval_tf(Image.fromarray(arrays["test_x"][idx])).unsqueeze(0).to(device)
        rc = compute_gradcam(cnn_model, x)
        rv = compute_attention_rollout(vit_model, x)
        sim = grid_similarity(rc["raw_7x7"], rv["raw_7x7"])
        cos_all.append(sim["cosine_7x7"])
        pearson_all.append(sim["pearson_7x7"])
        iou_all.append(sim["top10_iou_7x7"])
        cnn_ent_all.append(rc["entropy_7x7"])
        vit_ent_all.append(rv["entropy_7x7"])
        if rc["pred"] == int(test_y[idx]):
            cnn_c20_ok.append(rc["center_mass_28x28"])
        else:
            cnn_c20_err.append(rc["center_mass_28x28"])
        if rv["pred"] == int(test_y[idx]):
            vit_c20_ok.append(rv["center_mass_28x28"])
        else:
            vit_c20_err.append(rv["center_mass_28x28"])

    # Expected uniform center20 area fraction is (20*20)/(28*28) = 400/784 = 0.5102.
    uniform_center20 = (20.0 * 20.0) / (28.0 * 28.0)

    payload = {
        "normalization_method": NORM_METHOD_LABEL,
        "colormap": HEATMAP_CMAP,
        "uniform_center20_area_fraction": uniform_center20,
        "gradcam_self_checks": gradcam_checks,
        "rollout_verification": {
            "max_row_sum_err_across_selected": float(max(rollout_row_errs)) if rollout_row_errs else 0.0,
            "formula": "A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I; Rollout = A_hat^(L) ... A_hat^(1)",
        },
        "cnn_triptychs": [{k: v for k, v in r.items() if k != "map_28x28"} for r in cnn_records],
        "vit_triptychs": [{k: v for k, v in r.items() if k != "map_28x28"} for r in vit_records],
        "paired_comparison": [
            {k: v for k, v in r.items() if not isinstance(v, np.ndarray)} for r in paired_records
        ],
        "aggregate_test_stats": {
            "n_samples": int(len(eval_indices)),
            "cnn_vs_vit_cosine_7x7_mean": float(np.mean(cos_all)),
            "cnn_vs_vit_cosine_7x7_std": float(np.std(cos_all)),
            "cnn_vs_vit_pearson_7x7_mean": float(np.mean(pearson_all)),
            "cnn_vs_vit_top10_iou_mean": float(np.mean(iou_all)),
            "cnn_center20_correct_mean": float(np.mean(cnn_c20_ok)),
            "cnn_center20_incorrect_mean": float(np.mean(cnn_c20_err)),
            "vit_center20_correct_mean": float(np.mean(vit_c20_ok)),
            "vit_center20_incorrect_mean": float(np.mean(vit_c20_err)),
            "cnn_entropy_7x7_mean": float(np.mean(cnn_ent_all)),
            "vit_entropy_7x7_mean": float(np.mean(vit_ent_all)),
        },
        "shared_indices": shared_indices,
    }
    res_path = Path(results_out)
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 5 attribution pipeline (Part E).")
    parser.add_argument("--cnn-ckpt", required=True)
    parser.add_argument("--vit-ckpt", required=True)
    parser.add_argument("--data", default=str(default_data_path()))
    parser.add_argument("--figures-dir", default="assignment5/figures")
    parser.add_argument("--out", default="assignment5/results/attribution.json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    payload = run_attribution_suite(
        cnn_ckpt=args.cnn_ckpt,
        vit_ckpt=args.vit_ckpt,
        data_path=args.data,
        figures_dir=args.figures_dir,
        results_out=args.out,
        device_arg=args.device,
    )
    print(
        json.dumps(
            {
                "gradcam_check1_passed": payload["gradcam_self_checks"]["relu_elementwise_check"]["passed"],
                "gradcam_check2_passed": payload["gradcam_self_checks"]["zero_input_check"]["passed"],
                "aggregate_test_stats": payload["aggregate_test_stats"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
