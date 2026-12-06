"""Standalone inference, evaluation, temperature-scaling calibration, and selective prediction (Part D).

IMPORTANT (§4.1): This module intentionally does NOT import train.py or any training globals.
Models, class order, normalization statistics, and optional mask mode are reconstructed
solely from the saved checkpoint (best.pt).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from data import CLASSES, MEL_INDEX, default_data_path, load_dermamnist, make_split_loader
from models import build_model


def configure_deterministic_inference() -> None:
    """Disable non-deterministic cuDNN/TF32 paths so batch size does not perturb logits."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn") and hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} ({torch.cuda.get_device_name(idx)})"
    return "cpu"


def load_checkpoint(ckpt_path: Path | str, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    required_keys = ("state_dict", "model_config", "classes", "norm_mean", "norm_std")
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        raise KeyError(f"Checkpoint {path} is missing required metadata keys: {missing}")
    return ckpt


def build_model_from_checkpoint(
    ckpt: Dict[str, Any], device: torch.device
) -> torch.nn.Module:
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run deterministic float64 evaluation so batch size does not perturb logits (<1e-14)."""
    configure_deterministic_inference()
    orig_dtype = next(model.parameters()).dtype
    model.eval()
    model.to(dtype=torch.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    logits_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    try:
        for x, y in loader:
            x = x.to(device=device, dtype=torch.float64, non_blocking=(device.type == "cuda"))
            out = model(x)
            if isinstance(out, tuple):
                out = out[0]
            logits_list.append(out.cpu())
            labels_list.append(y.cpu())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
    finally:
        model.to(dtype=orig_dtype)
    logits = torch.cat(logits_list, dim=0).numpy().astype(np.float64)
    labels = torch.cat(labels_list, dim=0).numpy().astype(np.int64)
    return logits, labels, float(elapsed)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> Dict[str, Any]:
    """Compute 15-bin equal-width ECE and per-bin reliability table (§4.6.1)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y)
    ece_val = 0.0
    bins_info: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(conf[mask].mean())
            avg_acc = float(correct[mask].mean())
            gap = avg_conf - avg_acc
            ece_val += (count / n) * abs(gap)
        else:
            avg_conf = None
            avg_acc = None
            gap = None
        bins_info.append(
            {
                "bin_index": i,
                "low": lo,
                "high": hi,
                "center": 0.5 * (lo + hi),
                "count": count,
                "fraction": count / n,
                "mean_conf": avg_conf,
                "accuracy": avg_acc,
                "signed_gap": gap,
            }
        )
    mean_conf = float(conf.mean())
    acc = float(correct.mean())
    return {
        "ece": float(ece_val),
        "mean_conf": mean_conf,
        "accuracy": acc,
        "overconfidence_gap": float(mean_conf - acc),
        "bins": bins_info,
    }


def compute_brier_score(probs: np.ndarray, y: np.ndarray, num_classes: int = 7) -> float:
    one_hot = np.zeros((len(y), num_classes), dtype=np.float64)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_nll(probs: np.ndarray, y: np.ndarray) -> float:
    clipped = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(clipped)))


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> Dict[str, Any]:
    """Fit scalar temperature T > 0 on validation logits by minimizing cross-entropy (NLL).

    Uses pure PyTorch/NumPy golden-section + log-grid search so results are strictly
    deterministic and never touch the test split.
    """
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_labels, dtype=torch.long)

    def nll_of_log_t(log_t: float) -> float:
        t = math.exp(log_t)
        return float(F.cross_entropy(logits_t / t, labels_t).item())

    # Coarse grid over T in [0.1, 10.0], then golden-section refinement.
    grid = np.linspace(math.log(0.1), math.log(10.0), 401)
    vals = [nll_of_log_t(float(g)) for g in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 2)])
    hi = float(grid[min(len(grid) - 1, best_i + 2)])

    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll_of_log_t(c), nll_of_log_t(d)
    for _ in range(80):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll_of_log_t(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll_of_log_t(d)
    best_log_t = 0.5 * (lo + hi)
    best_t = float(math.exp(best_log_t))
    return {
        "temperature": best_t,
        "val_nll_before": float(F.cross_entropy(logits_t, labels_t).item()),
        "val_nll_after": float(F.cross_entropy(logits_t / best_t, labels_t).item()),
    }


def compute_mel_binary_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    thresholds: Sequence[float] = (0.1, 0.2, 0.3, 0.5),
    classes: Sequence[str] = CLASSES,
) -> Dict[str, Any]:
    """Evaluate derived melanoma binary detection task (§3.2) without retraining."""
    y_bin = (y == MEL_INDEX).astype(np.int64)
    mel_prob = probs[:, MEL_INDEX]
    pred_7 = probs.argmax(axis=1)
    auc_mel = float(roc_auc_score(y_bin, mel_prob))

    def _bin_stats(pred_bin: np.ndarray) -> Dict[str, Any]:
        tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
        fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        return {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "sensitivity": float(sens),
            "specificity": float(spec),
            "precision": float(prec),
            "f1": float(f1),
        }

    by_threshold = {f"{thr:.2f}": _bin_stats((mel_prob >= thr).astype(np.int64)) for thr in thresholds}
    argmax_stats = _bin_stats((pred_7 == MEL_INDEX).astype(np.int64))

    mel_mask = y == MEL_INDEX
    mel_preds = pred_7[mel_mask]
    pred_dist = {classes[c]: int((mel_preds == c).sum()) for c in range(len(classes))}

    return {
        "auc_mel": auc_mel,
        "mel_support": int(mel_mask.sum()),
        "argmax_mel": argmax_stats,
        "thresholds": by_threshold,
        "true_mel_predicted_as": pred_dist,
    }


def compute_risk_coverage(probs: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Compute selective prediction risk-coverage curve (§4.6.2)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    errors = (pred != y).astype(np.float64)
    n = len(y)
    # Deterministic sort: descending confidence, tie-break by ascending sample index.
    order = np.lexsort((np.arange(n), -conf))
    sorted_err = errors[order]
    sorted_conf = conf[order]
    cum_err = np.cumsum(sorted_err)
    ks = np.arange(1, n + 1, dtype=np.float64)
    coverages = ks / n
    risks = cum_err / ks

    # Largest coverage where error rate <= 0.10 (ignoring tiny-k noise only reported separately).
    under_10 = np.where(risks <= 0.10)[0]
    max_cov_10 = float(coverages[under_10[-1]]) if len(under_10) > 0 else 0.0
    max_cov_10_conf = float(sorted_conf[under_10[-1]]) if len(under_10) > 0 else 1.0
    # Also find the first point above 5% coverage where risk exceeds 0.10 (continuous operating window).
    stable_start = max(1, int(round(0.05 * n)))
    above_10_after = np.where(risks[stable_start:] > 0.10)[0]
    if len(above_10_after) > 0:
        first_exceed_idx = stable_start + int(above_10_after[0])
        continuous_cov_10 = float(coverages[first_exceed_idx - 1])
    else:
        continuous_cov_10 = 1.0

    def _risk_at_cov(target_cov: float) -> float:
        idx = max(0, min(n - 1, int(round(target_cov * n)) - 1))
        return float(risks[idx])

    def _conf_at_cov(target_cov: float) -> float:
        idx = max(0, min(n - 1, int(round(target_cov * n)) - 1))
        return float(sorted_conf[idx])

    # Downsampled curve for compact JSON serialization (100 points from 1% to 100%).
    grid_covs = np.linspace(0.05, 1.0, 96)
    curve = []
    for c in grid_covs:
        idx = max(0, min(n - 1, int(round(float(c) * n)) - 1))
        curve.append(
            {
                "coverage": float(coverages[idx]),
                "risk": float(risks[idx]),
                "threshold": float(sorted_conf[idx]),
                "n_kept": int(idx + 1),
            }
        )

    aurc = float(np.trapezoid(risks, coverages))
    return {
        "max_coverage_under_10pct": max_cov_10,
        "threshold_at_max_cov_10pct": max_cov_10_conf,
        "continuous_coverage_under_10pct": continuous_cov_10,
        "risk_at_50pct": _risk_at_cov(0.50),
        "risk_at_70pct": _risk_at_cov(0.70),
        "risk_at_80pct": _risk_at_cov(0.80),
        "threshold_at_80pct": _conf_at_cov(0.80),
        "risk_at_90pct": _risk_at_cov(0.90),
        "risk_at_100pct": float(risks[-1]),
        "aurc": aurc,
        "curve": curve,
    }


def compute_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    classes: Sequence[str] = CLASSES,
) -> Dict[str, Any]:
    """Compute all §2.4 / §3.3 metrics, with TRUE per_class_recall AND per_class_f1."""
    pred = probs.argmax(axis=1)
    label_ids = list(range(len(classes)))
    ece_info = compute_ece(probs, y, n_bins=15)
    per_class_recall = recall_score(y, pred, average=None, labels=label_ids, zero_division=0).tolist()
    per_class_f1 = f1_score(y, pred, average=None, labels=label_ids, zero_division=0).tolist()
    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "per_class_recall": [float(v) for v in per_class_recall],
        "per_class_f1": [float(v) for v in per_class_f1],
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro")),
        "auc_mel": float(roc_auc_score((y == MEL_INDEX).astype(np.int64), probs[:, MEL_INDEX])),
        "ece": float(ece_info["ece"]),
        "brier": compute_brier_score(probs, y, num_classes=len(classes)),
        "nll": compute_nll(probs, y),
        "mean_conf": float(ece_info["mean_conf"]),
        "overconfidence_gap": float(ece_info["overconfidence_gap"]),
        "ece_bins": ece_info["bins"],
        "confusion": confusion_matrix(y, pred, labels=label_ids).tolist(),
        "mel_binary": compute_mel_binary_metrics(probs, y, classes=classes),
        "risk_coverage": compute_risk_coverage(probs, y),
    }


def write_predictions_csv(
    out_path: Path | str,
    probs: np.ndarray,
    classes: Sequence[str] = CLASSES,
) -> str:
    """Write predictions CSV matching exact §4.6 column schema and return MD5 hex digest."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["index"] + [f"prob_{c}" for c in classes] + ["pred", "confidence"]
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        for idx in range(len(probs)):
            row = (
                [idx]
                + [f"{probs[idx, c]:.8f}" for c in range(len(classes))]
                + [int(preds[idx]), f"{confs[idx]:.8f}"]
            )
            writer.writerow(row)
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_inference(
    ckpt_path: Path | str,
    split: str = "test",
    out_csv: Optional[Path | str] = None,
    metrics_out: Optional[Path | str] = None,
    data_path: Optional[Path | str] = None,
    batch_size: int = 256,
    device_arg: str = "auto",
    temperature: float = 1.0,
    num_workers: int = 0,
) -> Dict[str, Any]:
    """Full standalone Part D inference entrypoint."""
    device = resolve_device(device_arg)
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    classes = tuple(ckpt["classes"])
    norm_mean = tuple(float(v) for v in ckpt["norm_mean"])
    norm_std = tuple(float(v) for v in ckpt["norm_std"])
    mask_mode = ckpt.get("mask_mode", None)

    arrays = load_dermamnist(data_path)
    loader = make_split_loader(
        arrays=arrays,
        split=split,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        mean=norm_mean,
        std=norm_std,
        mask_mode=mask_mode,
    )
    model = build_model_from_checkpoint(ckpt, device=device)
    logits, labels, elapsed = predict_logits(model, loader, device=device)
    probs = softmax_np(logits, temperature=temperature)

    row_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    if row_sum_err >= 1e-5:
        raise RuntimeError(f"Softmax probabilities failed row-sum check: max err {row_sum_err}")

    csv_md5 = None
    if out_csv is not None:
        csv_md5 = write_predictions_csv(out_csv, probs, classes=classes)

    res = compute_metrics(probs, labels, classes=classes)
    res.update(
        {
            "ckpt": str(Path(ckpt_path)),
            "split": split,
            "n_samples": int(len(labels)),
            "batch_size": int(batch_size),
            "temperature": float(temperature),
            "model_config": ckpt["model_config"],
            "seed": ckpt.get("seed"),
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_macro_f1": ckpt.get("best_val_macro_f1"),
            "classes": list(classes),
            "device": device_label(device),
            "infer_seconds": float(elapsed),
            "throughput_img_per_sec": float(len(labels) / max(elapsed, 1e-9)),
            "max_prob_sum_err": row_sum_err,
            "csv_path": str(out_csv) if out_csv is not None else None,
            "csv_md5": csv_md5,
        }
    )

    if metrics_out is None and out_csv is not None:
        p = Path(out_csv)
        metrics_out = p.with_name(f"{p.stem}_metrics.json")
    if metrics_out is not None:
        mpath = Path(metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 5 standalone inference (Part D).")
    parser.add_argument("--ckpt", required=True, help="Path to saved best.pt checkpoint.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--out", required=True, help="Output predictions CSV path.")
    parser.add_argument("--metrics-out", default=None, help="Output metrics JSON path.")
    parser.add_argument("--data", default=str(default_data_path()), help="Path to dermamnist_28.npz.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    res = run_inference(
        ckpt_path=args.ckpt,
        split=args.split,
        out_csv=args.out,
        metrics_out=args.metrics_out,
        data_path=args.data,
        batch_size=args.batch_size,
        device_arg=args.device,
        temperature=args.temperature,
        num_workers=args.num_workers,
    )
    summary = {
        k: round(v, 4) if isinstance(v, float) else v
        for k, v in res.items()
        if k in ("split", "acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece", "throughput_img_per_sec", "device", "csv_md5")
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
