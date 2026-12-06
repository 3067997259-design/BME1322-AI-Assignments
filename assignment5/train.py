"""Training pipeline for BME1322 Assignment 5 (Parts A, B, C and ablation runs).

Follows the exact §2.3 / §4.1 / §4.5 protocol:
  - AdamW (lr=1e-3, weight_decay=0.05)
  - 3-epoch linear warmup + cosine decay to 0 (updated per step)
  - Batch size 128, 40 epochs, CrossEntropyLoss(label_smoothing=0.1)
  - Exact §2.3 data augmentation & training-split channel normalization
  - AMP enabled on CUDA, disabled on CPU
  - Best checkpoint selected strictly by validation macro-F1
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

for _env_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from data import (
    CLASSES,
    NORM_MEAN,
    NORM_STD,
    default_data_path,
    load_dermamnist,
    make_dataloaders,
    nested_subset_indices,
)
from infer import compute_metrics, device_label, resolve_device
from models import build_model, count_parameters, default_model_config


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds with deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_process_rss_mb() -> Optional[float]:
    """Return current process peak/working-set RSS in MB on Windows or POSIX."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 ** 2)
    except Exception:
        pass
    try:
        import resource  # type: ignore

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return None


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, labels_list = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        logits = model(x)
        probs_list.append(F.softmax(logits.float(), dim=1).cpu())
        labels_list.append(y)
    return torch.cat(probs_list, dim=0).numpy(), torch.cat(labels_list, dim=0).numpy()


def train_single_run(
    arch: str,
    seed: int = 0,
    data_path: Optional[Path | str] = None,
    run_dir: Optional[Path | str] = None,
    epochs: int = 40,
    batch_size: int = 128,
    eval_batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    warmup_epochs: int = 3,
    num_workers: int = 4,
    hidden: Optional[int] = None,
    zero_pos_embed: bool = False,
    mask_mode: Optional[str] = None,
    train_fraction: float = 1.0,
    subset_seed: int = 0,
    device_arg: str = "auto",
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one model run, save best.pt + log.csv + run_summary.json, and return results."""
    device = resolve_device(device_arg)
    set_seed(seed)

    arrays = load_dermamnist(data_path)
    train_indices = None
    if train_fraction < 1.0:
        train_indices = nested_subset_indices(arrays["train_y"], fraction=train_fraction, seed=subset_seed)

    train_loader, val_loader, test_loader = make_dataloaders(
        arrays=arrays,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        mean=NORM_MEAN,
        std=NORM_STD,
        mask_mode=mask_mode,
        train_indices=train_indices,
    )

    overrides: Dict[str, Any] = {}
    if arch == "mlp" and hidden is not None:
        overrides["hidden"] = int(hidden)
    if arch == "vit":
        overrides["zero_pos_embed"] = bool(zero_pos_embed)
    model_config = default_model_config(arch, **overrides)
    model = build_model(model_config).to(device)
    param_counts = count_parameters(model)

    if verbose:
        print(
            f"[train] arch={arch} seed={seed} params={param_counts['total']/1e6:.3f}M "
            f"lr={lr} frac={train_fraction} mask={mask_mode} zero_pos={zero_pos_embed} "
            f"device={device_label(device)}",
            flush=True,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    history = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            bs = y.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(seen, 1)
        val_probs, val_y = evaluate_loader(model, val_loader, device)
        val_pred = val_probs.argmax(axis=1)
        val_acc = float((val_pred == val_y).mean())
        val_f1 = float(f1_score(val_y, val_pred, average="macro", zero_division=0))
        current_lr = float(optimizer.param_groups[0]["lr"])
        ep_secs = time.perf_counter() - ep_t0

        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": current_lr,
                "seconds": ep_secs,
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = ep
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        if verbose and (ep == 1 or ep % 10 == 0 or ep == epochs):
            print(
                f"  epoch {ep:02d}/{epochs}  loss={train_loss:.4f}  "
                f"val_acc={val_acc:.4f}  val_macro_f1={val_f1:.4f}  "
                f"lr={current_lr:.6f}  ({time.perf_counter()-t_start:.1f}s)",
                flush=True,
            )

    total_seconds = time.perf_counter() - t_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else None
    )
    peak_vram_reserved_mb = (
        float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else None
    )
    peak_ram_mb = get_process_rss_mb()

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_probs, test_y = evaluate_loader(model, test_loader, device)
    test_metrics = compute_metrics(test_probs, test_y, classes=CLASSES)

    out_dir = Path(run_dir) if run_dir is not None else Path("runs") / f"{arch}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save log.csv with exact required §4.1 columns.
    log_csv_path = out_dir / "log.csv"
    with log_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"],
            lineterminator="\n",
        )
        writer.writeheader()
        for row in history:
            writer.writerow(
                {
                    "epoch": row["epoch"],
                    "train_loss": f"{row['train_loss']:.6f}",
                    "val_acc": f"{row['val_acc']:.6f}",
                    "val_macro_f1": f"{row['val_macro_f1']:.6f}",
                    "lr": f"{row['lr']:.8f}",
                    "seconds": f"{row['seconds']:.4f}",
                }
            )

    runtime_info = {
        "device": device_label(device),
        "total_seconds": float(total_seconds),
        "sec_per_epoch": float(total_seconds / max(epochs, 1)),
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_reserved_mb": peak_vram_reserved_mb,
        "peak_ram_mb": peak_ram_mb,
    }
    protocol_info = {
        "optimizer": "AdamW",
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "warmup_epochs": int(warmup_epochs),
        "label_smoothing": float(label_smoothing),
        "num_workers": int(num_workers),
        "amp": bool(amp_enabled),
        "train_fraction": float(train_fraction),
        "train_samples": int(len(train_loader.dataset)),
        "mask_mode": mask_mode,
        "zero_pos_embed": bool(zero_pos_embed),
    }

    # Save self-contained best.pt checkpoint (§4.1).
    ckpt_path = out_dir / "best.pt"
    checkpoint = {
        "state_dict": best_state,
        "model_config": model_config,
        "classes": list(CLASSES),
        "norm_mean": list(NORM_MEAN),
        "norm_std": list(NORM_STD),
        "mask_mode": mask_mode,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "best_val_acc": float(best_val_acc),
        "params_total": param_counts["total"],
        "params_trainable": param_counts["trainable"],
        "protocol": protocol_info,
        "runtime": runtime_info,
    }
    torch.save(checkpoint, ckpt_path)

    summary = {
        "arch": arch,
        "seed": int(seed),
        "run_dir": str(out_dir),
        "ckpt_path": str(ckpt_path),
        "model_config": model_config,
        "params_total": param_counts["total"],
        "params_trainable": param_counts["trainable"],
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "best_val_acc": float(best_val_acc),
        "protocol": protocol_info,
        "runtime": runtime_info,
        "test_metrics": test_metrics,
        "history": history,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if verbose:
        print(
            f"[done]  arch={arch} seed={seed} best_ep={best_epoch} "
            f"test_acc={test_metrics['acc']:.4f} test_macro_f1={test_metrics['macro_f1']:.4f} "
            f"auc_ovr={test_metrics['auc_ovr']:.4f} auc_mel={test_metrics['auc_mel']:.4f} "
            f"ece={test_metrics['ece']:.4f} ({total_seconds:.1f}s)",
            flush=True,
        )
    del model, optimizer, scheduler, scaler, train_loader, val_loader, test_loader, best_state, arrays
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 5 training script.")
    parser.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=None, help="MLP hidden width (256 or 512).")
    parser.add_argument("--zero-pos-embed", action="store_true", help="Zero and freeze ViT pos_embed.")
    parser.add_argument("--mask-mode", choices=["border", "center"], default=None)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--data", default=str(default_data_path()))
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    train_single_run(
        arch=args.model,
        seed=args.seed,
        data_path=args.data,
        run_dir=args.run_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        num_workers=args.num_workers,
        hidden=args.hidden,
        zero_pos_embed=args.zero_pos_embed,
        mask_mode=args.mask_mode,
        train_fraction=args.train_fraction,
        device_arg=args.device,
        verbose=True,
    )


if __name__ == "__main__":
    main()
