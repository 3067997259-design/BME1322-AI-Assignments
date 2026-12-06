"""Mandatory ablations (§4.8) and MLP width capacity check (§4.2).

Includes:
  0. Wide MLP (hidden=512, ~1.47M params, seed 0) — §4.2 capacity control
  1. Data-size learning curve (10%, 25%, 50%, 100% nested subsets, seed 0, MLP/CNN/ViT) — §4.8.1
  2. ViT positional embedding ablation (pos_embed zeroed & frozen, seed 0 + rollout diff) — §4.8.2
  3. Input mask probes (border-only outer 4px vs center-only inner 20x20, CNN seed 0) — §4.8.3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from data import default_data_path
from explain import save_pos_embed_rollout_comparison
from train import train_single_run


def _compact_run(summary: Dict[str, Any]) -> Dict[str, Any]:
    tm = summary["test_metrics"]
    return {
        "arch": summary["arch"],
        "seed": summary["seed"],
        "params_total": summary["params_total"],
        "params_trainable": summary["params_trainable"],
        "best_epoch": summary["best_epoch"],
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "train_fraction": summary["protocol"]["train_fraction"],
        "train_samples": summary["protocol"]["train_samples"],
        "mask_mode": summary["protocol"]["mask_mode"],
        "zero_pos_embed": summary["protocol"]["zero_pos_embed"],
        "model_config": summary["model_config"],
        "runtime": summary["runtime"],
        "acc": tm["acc"],
        "bacc": tm["bacc"],
        "macro_f1": tm["macro_f1"],
        "per_class_recall": tm["per_class_recall"],
        "per_class_f1": tm["per_class_f1"],
        "auc_ovr": tm["auc_ovr"],
        "auc_mel": tm["auc_mel"],
        "ece": tm["ece"],
        "confusion": tm["confusion"],
        "mel_binary": tm["mel_binary"],
    }


def _load_or_train(
    run_dir: Path,
    reuse_existing: bool,
    **train_kwargs: Any,
) -> Dict[str, Any]:
    summary_file = run_dir / "summary.json"
    ckpt_file = run_dir / "best.pt"
    if reuse_existing and summary_file.is_file() and ckpt_file.is_file():
        return json.loads(summary_file.read_text(encoding="utf-8"))
    return train_single_run(run_dir=run_dir, **train_kwargs)


def run_all_ablations(
    data_path: Path | str,
    runs_root: Path | str,
    figures_dir: Path | str,
    results_out: Path | str,
    shared_indices: Optional[List[int]] = None,
    epochs: int = 40,
    num_workers: int = 4,
    device_arg: str = "auto",
    reuse_existing: bool = False,
) -> Dict[str, Any]:
    """Run all mandatory ablations plus the §4.2 wide-MLP control."""
    runs_dir = Path(runs_root)
    fig_dir = Path(figures_dir)

    # 0. §4.2 Wide MLP (hidden=512, seed 0)
    print("\n=== Ablation 0 (§4.2): Wide MLP (hidden=512, seed 0) ===", flush=True)
    mlp_wide = _load_or_train(
        runs_dir / "ablation_mlp_wide512_s0",
        reuse_existing=reuse_existing,
        arch="mlp",
        seed=0,
        hidden=512,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )

    # 1. §4.8.1 Data-size curve: 10%, 25%, 50%, 100% nested subsets, seed 0, MLP / CNN / ViT.
    print("\n=== Ablation 1 (§4.8.1): Data-size curve (10% / 25% / 50% / 100%, seed 0) ===", flush=True)
    fractions = [0.10, 0.25, 0.50, 1.00]
    data_curve: Dict[str, List[Dict[str, Any]]] = {"mlp": [], "cnn": [], "vit": []}
    for arch in ("mlp", "cnn", "vit"):
        for frac in fractions:
            if frac == 1.0:
                rdir = runs_dir / f"{arch}_s0"
            else:
                pct = int(round(frac * 100))
                rdir = runs_dir / f"ablation_frac{pct}_{arch}_s0"
            summary = _load_or_train(
                rdir,
                reuse_existing=(reuse_existing or frac == 1.0),
                arch=arch,
                seed=0,
                train_fraction=frac,
                subset_seed=0,
                data_path=data_path,
                epochs=epochs,
                num_workers=num_workers,
                device_arg=device_arg,
            )
            data_curve[arch].append(_compact_run(summary))

    # 2. §4.8.2 ViT positional embedding ablation (pos_embed=0 & frozen, seed 0).
    print("\n=== Ablation 2 (§4.8.2): ViT pos_embed zeroed & frozen (seed 0) ===", flush=True)
    vit_std = _load_or_train(
        runs_dir / "vit_s0",
        reuse_existing=True,
        arch="vit",
        seed=0,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )
    vit_nopos = _load_or_train(
        runs_dir / "ablation_vit_nopos_s0",
        reuse_existing=reuse_existing,
        arch="vit",
        seed=0,
        zero_pos_embed=True,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )
    vis_indices = shared_indices[:4] if shared_indices else [0, 1, 2, 3]
    pos_rollout = save_pos_embed_rollout_comparison(
        vit_ckpt=runs_dir / "vit_s0" / "best.pt",
        vit_nopos_ckpt=runs_dir / "ablation_vit_nopos_s0" / "best.pt",
        sample_indices=vis_indices,
        data_path=data_path,
        out_path=fig_dir / "ablation_pos_embed_rollout.png",
        device_arg=device_arg,
    )

    # 3. §4.8.3 Input mask probes: border-only (outer 4px) vs center-only (inner 20x20), CNN seed 0.
    print("\n=== Ablation 3 (§4.8.3): Input mask probes (border-only vs center-only, CNN seed 0) ===", flush=True)
    cnn_full = _load_or_train(
        runs_dir / "cnn_s0",
        reuse_existing=True,
        arch="cnn",
        seed=0,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )
    cnn_border = _load_or_train(
        runs_dir / "ablation_cnn_border_s0",
        reuse_existing=reuse_existing,
        arch="cnn",
        seed=0,
        mask_mode="border",
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )
    cnn_center = _load_or_train(
        runs_dir / "ablation_cnn_center_s0",
        reuse_existing=reuse_existing,
        arch="cnn",
        seed=0,
        mask_mode="center",
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        device_arg=device_arg,
    )

    payload = {
        "mlp_wide_512": _compact_run(mlp_wide),
        "data_size_curve": data_curve,
        "pos_embed_ablation": {
            "vit_with_pos": _compact_run(vit_std),
            "vit_without_pos": _compact_run(vit_nopos),
            "delta_macro_f1": float(
                vit_nopos["test_metrics"]["macro_f1"] - vit_std["test_metrics"]["macro_f1"]
            ),
            "delta_acc": float(vit_nopos["test_metrics"]["acc"] - vit_std["test_metrics"]["acc"]),
            "rollout_comparison": pos_rollout,
        },
        "input_mask_probes": {
            "mask_protocol": (
                "Spatial mask applied AFTER augmentation and channel normalization (masked pixels = 0.0 "
                "in normalized space, i.e., training channel mean) identically across train/val/test so "
                "RandomResizedCrop cannot leak center pixels into the outer 4px border."
            ),
            "full_input": _compact_run(cnn_full),
            "border_only_4px": _compact_run(cnn_border),
            "center_only_20x20": _compact_run(cnn_center),
            "majority_baseline_acc": 1341 / 2005,
            "majority_baseline_macro_f1": 0.1145,
        },
    }
    out_path = Path(results_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 5 ablations (§4.2 & §4.8).")
    parser.add_argument("--data", default=str(default_data_path()))
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--figures-dir", default="assignment5/figures")
    parser.add_argument("--out", default="assignment5/results/ablations.json")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    payload = run_all_ablations(
        data_path=args.data,
        runs_root=args.runs_dir,
        figures_dir=args.figures_dir,
        results_out=args.out,
        epochs=args.epochs,
        num_workers=args.num_workers,
        device_arg=args.device,
        reuse_existing=args.reuse_existing,
    )
    print(
        json.dumps(
            {
                "mlp_wide_macro_f1": round(payload["mlp_wide_512"]["macro_f1"], 4),
                "pos_embed_delta_macro_f1": round(payload["pos_embed_ablation"]["delta_macro_f1"], 4),
                "border_only_acc": round(payload["input_mask_probes"]["border_only_4px"]["acc"], 4),
                "border_only_macro_f1": round(payload["input_mask_probes"]["border_only_4px"]["macro_f1"], 4),
                "center_only_acc": round(payload["input_mask_probes"]["center_only_20x20"]["acc"], 4),
                "center_only_macro_f1": round(payload["input_mask_probes"]["center_only_20x20"]["macro_f1"], 4),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
