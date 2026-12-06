"""Master reproduction entrypoint for BME1322 Assignment 5.

Supports:
  python main.py --stage all      # Full reproduction: train 3x3 + infer + explain + ablations + figures
  python main.py --stage infer    # Re-run Part D inference, calibration, selective prediction & Part D figures
  python main.py --stage train    # Train 3x3 main models and run §2.5 baseline check
  python main.py --stage explain  # Re-run Part E Grad-CAM + ViT rollout attributions
  python main.py --stage ablations# Re-run §4.2 wide MLP + §4.8 three ablations
  python main.py --stage figures  # Regenerate all summary figures from saved results/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

for _env_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_key, "1")

import matplotlib
import numpy as np
import PIL
import sklearn
import torch
import torchvision

from ablations import run_all_ablations
from data import (
    CLASSES,
    NORM_MEAN,
    NORM_STD,
    compute_train_channel_stats,
    default_data_path,
    load_dermamnist,
    make_split_loader,
    sha256_file,
)
from explain import run_attribution_suite
from infer import (
    build_model_from_checkpoint,
    compute_metrics,
    device_label,
    fit_temperature,
    load_checkpoint,
    predict_logits,
    resolve_device,
    run_inference,
    softmax_np,
)
from plotting import (
    plot_ablations,
    plot_confusion_matrices,
    plot_data_exploration,
    plot_per_class_recall,
    plot_reliability_diagrams,
    plot_risk_coverage,
    plot_training_curves,
)
from train import train_single_run

ASSIGNMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = ASSIGNMENT_DIR.parent
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"
DEFAULT_PREDS_DIR = ASSIGNMENT_DIR / "preds"
DEFAULT_FIGURES_DIR = ASSIGNMENT_DIR / "figures"
DEFAULT_RESULTS_DIR = ASSIGNMENT_DIR / "results"
ARCHES = ("mlp", "cnn", "vit")
SEEDS = (0, 1, 2)


def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_majority_baseline(test_y: np.ndarray) -> Dict[str, Any]:
    """Majority-class baseline (always predict nv = class 5)."""
    n = len(test_y)
    probs = np.zeros((n, len(CLASSES)), dtype=np.float64)
    probs[:, 5] = 1.0
    m = compute_metrics(probs, test_y, classes=CLASSES)
    return {
        "acc": m["acc"],
        "bacc": m["bacc"],
        "macro_f1": m["macro_f1"],
        "auc_ovr": 0.5,
        "auc_mel": 0.5,
        "per_class_recall": m["per_class_recall"],
        "per_class_f1": m["per_class_f1"],
    }


def stage_train(
    data_path: Path,
    runs_dir: Path,
    results_dir: Path,
    epochs: int,
    num_workers: int,
    device_arg: str,
    reuse_existing: bool,
) -> Dict[str, Any]:
    """Train all 3 models x 3 seeds (0/1/2) under the fixed §2.3 / §4.5 protocol."""
    runs_by_arch: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARCHES}
    for arch in ARCHES:
        for seed in SEEDS:
            rdir = runs_dir / f"{arch}_s{seed}"
            summary_path = rdir / "summary.json"
            ckpt_path = rdir / "best.pt"
            if reuse_existing and summary_path.is_file() and ckpt_path.is_file():
                print(f"[reuse] {rdir}", flush=True)
                summary = _load_json(summary_path)
            else:
                summary = train_single_run(
                    arch=arch,
                    seed=seed,
                    data_path=data_path,
                    run_dir=rdir,
                    epochs=epochs,
                    num_workers=num_workers,
                    device_arg=device_arg,
                    verbose=True,
                )
            runs_by_arch[arch].append(summary)

    # Aggregate 3-seed statistics + baseline §2.5 reproduction check.
    ref_path = data_path.parent / "baseline_scores.json"
    ref_scores = _load_json(ref_path) if ref_path.is_file() else None

    aggregate: Dict[str, Any] = {}
    repro_checks: Dict[str, Any] = {"tolerance": 0.015, "all_passed": True, "models": {}}

    scalar_keys = ("acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece", "brier", "nll")
    for arch in ARCHES:
        arch_runs = runs_by_arch[arch]
        mean_dict, std_dict = {}, {}
        for k in scalar_keys:
            vals = [r["test_metrics"][k] for r in arch_runs]
            mean_dict[k] = float(np.mean(vals))
            std_dict[k] = float(np.std(vals, ddof=0))

        rec_mat = np.array([r["test_metrics"]["per_class_recall"] for r in arch_runs])
        f1_mat = np.array([r["test_metrics"]["per_class_f1"] for r in arch_runs])
        sec_totals = [r["runtime"]["total_seconds"] for r in arch_runs]
        sec_epochs = [r["runtime"]["sec_per_epoch"] for r in arch_runs]
        vrams = [r["runtime"]["peak_vram_mb"] for r in arch_runs if r["runtime"]["peak_vram_mb"] is not None]
        rams = [r["runtime"]["peak_ram_mb"] for r in arch_runs if r["runtime"]["peak_ram_mb"] is not None]

        # Melanoma binary derived metrics aggregated across 3 seeds.
        mel_thresholds = {}
        for thr in ("0.10", "0.20", "0.30", "0.50"):
            mel_thresholds[thr] = {
                "sensitivity_mean": float(np.mean([r["test_metrics"]["mel_binary"]["thresholds"][thr]["sensitivity"] for r in arch_runs])),
                "sensitivity_std": float(np.std([r["test_metrics"]["mel_binary"]["thresholds"][thr]["sensitivity"] for r in arch_runs])),
                "specificity_mean": float(np.mean([r["test_metrics"]["mel_binary"]["thresholds"][thr]["specificity"] for r in arch_runs])),
                "specificity_std": float(np.std([r["test_metrics"]["mel_binary"]["thresholds"][thr]["specificity"] for r in arch_runs])),
                "f1_mean": float(np.mean([r["test_metrics"]["mel_binary"]["thresholds"][thr]["f1"] for r in arch_runs])),
            }
        mel_argmax = {
            "sensitivity_mean": float(np.mean([r["test_metrics"]["mel_binary"]["argmax_mel"]["sensitivity"] for r in arch_runs])),
            "sensitivity_std": float(np.std([r["test_metrics"]["mel_binary"]["argmax_mel"]["sensitivity"] for r in arch_runs])),
            "specificity_mean": float(np.mean([r["test_metrics"]["mel_binary"]["argmax_mel"]["specificity"] for r in arch_runs])),
            "specificity_std": float(np.std([r["test_metrics"]["mel_binary"]["argmax_mel"]["specificity"] for r in arch_runs])),
        }

        aggregate[arch] = {
            "params_total": arch_runs[0]["params_total"],
            "params_trainable": arch_runs[0]["params_trainable"],
            "seeds": {
                str(r["seed"]): {
                    "best_epoch": r["best_epoch"],
                    "best_val_macro_f1": r["best_val_macro_f1"],
                    **{k: r["test_metrics"][k] for k in scalar_keys},
                    "per_class_recall": r["test_metrics"]["per_class_recall"],
                    "per_class_f1": r["test_metrics"]["per_class_f1"],
                    "mel_binary": r["test_metrics"]["mel_binary"],
                    "runtime": r["runtime"],
                }
                for r in arch_runs
            },
            "mean": mean_dict,
            "std": std_dict,
            "per_class_recall_mean": rec_mat.mean(axis=0).tolist(),
            "per_class_recall_std": rec_mat.std(axis=0).tolist(),
            "per_class_f1_mean": f1_mat.mean(axis=0).tolist(),
            "per_class_f1_std": f1_mat.std(axis=0).tolist(),
            "mel_binary_summary": {
                "auc_mel_mean": mean_dict["auc_mel"],
                "auc_mel_std": std_dict["auc_mel"],
                "argmax": mel_argmax,
                "thresholds": mel_thresholds,
                "seed0_true_mel_predicted_as": arch_runs[0]["test_metrics"]["mel_binary"]["true_mel_predicted_as"],
            },
            "runtime_summary": {
                "device": arch_runs[0]["runtime"]["device"],
                "sec_per_epoch_mean": float(np.mean(sec_epochs)),
                "total_seconds_mean": float(np.mean(sec_totals)),
                "peak_vram_mb_max": float(max(vrams)) if vrams else None,
                "peak_ram_mb_max": float(max(rams)) if rams else None,
            },
        }

        if ref_scores is not None and arch in ref_scores:
            rows = []
            for r in arch_runs:
                s = str(r["seed"])
                ref_s = ref_scores[arch]["seeds"][s]
                d_f1 = float(r["test_metrics"]["macro_f1"] - ref_s["macro_f1"])
                d_acc = float(r["test_metrics"]["acc"] - ref_s["acc"])
                ok = abs(d_f1) <= 0.015 and abs(d_acc) <= 0.015
                if not ok:
                    repro_checks["all_passed"] = False
                rows.append(
                    {
                        "seed": int(s),
                        "mine_macro_f1": float(r["test_metrics"]["macro_f1"]),
                        "ref_macro_f1": float(ref_s["macro_f1"]),
                        "delta_macro_f1": d_f1,
                        "mine_acc": float(r["test_metrics"]["acc"]),
                        "ref_acc": float(ref_s["acc"]),
                        "delta_acc": d_acc,
                        "passed": ok,
                    }
                )
            repro_checks["models"][arch] = {
                "rows": rows,
                "max_abs_delta_macro_f1": float(max(abs(x["delta_macro_f1"]) for x in rows)),
                "max_abs_delta_acc": float(max(abs(x["delta_acc"]) for x in rows)),
                "ref_per_class_recall_mean_field": ref_scores[arch]["per_class_recall_mean"],
                "ref_field_mean_equals_macro_f1": float(np.mean(ref_scores[arch]["per_class_recall_mean"])),
                "mine_per_class_f1_mean": f1_mat.mean(axis=0).tolist(),
                "mine_per_class_recall_mean": rec_mat.mean(axis=0).tolist(),
            }

    arrays = load_dermamnist(data_path)
    out_main = {
        "majority_baseline": compute_majority_baseline(arrays["test_y"]),
        "models": aggregate,
        "histories": {
            arch: [{"seed": r["seed"], "history": r["history"]} for r in runs_by_arch[arch]]
            for arch in ARCHES
        },
        "seed0_confusions": {arch: runs_by_arch[arch][0]["test_metrics"]["confusion"] for arch in ARCHES},
    }
    _dump_json(results_dir / "main_experiments.json", out_main)
    _dump_json(results_dir / "repro_check.json", repro_checks)
    return out_main


def stage_infer(
    data_path: Path,
    runs_dir: Path,
    preds_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    device_arg: str,
) -> Dict[str, Any]:
    """Run Part D standalone inference, integrity checks, temperature scaling, and selective prediction."""
    device = resolve_device(device_arg)
    arrays = load_dermamnist(data_path)
    preds_dir.mkdir(parents=True, exist_ok=True)

    infer_results: Dict[str, Dict[str, Any]] = {a: {} for a in ARCHES}
    calibration_all: Dict[str, Any] = {}
    selective_all: Dict[str, Any] = {}

    for arch in ARCHES:
        cal_seeds = []
        sel_seeds = []
        sel_curves = []
        for seed in SEEDS:
            ckpt_path = runs_dir / f"{arch}_s{seed}" / "best.pt"
            csv_path = preds_dir / f"{arch}_s{seed}.csv"
            metrics_path = preds_dir / f"{arch}_s{seed}_metrics.json"
            res = run_inference(
                ckpt_path=ckpt_path,
                split="test",
                out_csv=csv_path,
                metrics_out=metrics_path,
                data_path=data_path,
                batch_size=256,
                device_arg=device_arg,
            )
            infer_results[arch][str(seed)] = {
                "acc": res["acc"],
                "bacc": res["bacc"],
                "macro_f1": res["macro_f1"],
                "auc_ovr": res["auc_ovr"],
                "auc_mel": res["auc_mel"],
                "ece": res["ece"],
                "brier": res["brier"],
                "throughput_img_per_sec": res["throughput_img_per_sec"],
                "infer_seconds": res["infer_seconds"],
                "device": res["device"],
                "csv_md5": res["csv_md5"],
                "max_prob_sum_err": res["max_prob_sum_err"],
            }

            # Validation-only temperature scaling (§4.6.1).
            ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            model = build_model_from_checkpoint(ckpt, device=device)
            val_loader = make_split_loader(
                arrays, "val", batch_size=256, num_workers=0, mean=ckpt["norm_mean"], std=ckpt["norm_std"]
            )
            test_loader = make_split_loader(
                arrays, "test", batch_size=256, num_workers=0, mean=ckpt["norm_mean"], std=ckpt["norm_std"]
            )
            val_logits, val_y, _ = predict_logits(model, val_loader, device)
            test_logits, test_y, _ = predict_logits(model, test_loader, device)

            fit_res = fit_temperature(val_logits, val_y)
            probs_before = softmax_np(test_logits, temperature=1.0)
            probs_after = softmax_np(test_logits, temperature=fit_res["temperature"])
            m_before = compute_metrics(probs_before, test_y, classes=CLASSES)
            m_after = compute_metrics(probs_after, test_y, classes=CLASSES)

            cal_entry = {
                "seed": seed,
                "temperature": fit_res["temperature"],
                "val_nll_before": fit_res["val_nll_before"],
                "val_nll_after": fit_res["val_nll_after"],
                "before": {
                    "ece": m_before["ece"],
                    "brier": m_before["brier"],
                    "nll": m_before["nll"],
                    "mean_conf": m_before["mean_conf"],
                    "acc": m_before["acc"],
                    "overconfidence_gap": m_before["overconfidence_gap"],
                    "ece_bins": m_before["ece_bins"],
                },
                "after": {
                    "ece": m_after["ece"],
                    "brier": m_after["brier"],
                    "nll": m_after["nll"],
                    "mean_conf": m_after["mean_conf"],
                    "acc": m_after["acc"],
                    "overconfidence_gap": m_after["overconfidence_gap"],
                    "ece_bins": m_after["ece_bins"],
                },
                "ece_reduction": float(m_before["ece"] - m_after["ece"]),
                "acc_preserved": bool(abs(m_before["acc"] - m_after["acc"]) < 1e-12),
            }
            cal_seeds.append(cal_entry)
            sel_seeds.append({"seed": seed, **{k: v for k, v in m_before["risk_coverage"].items() if k != "curve"}})
            sel_curves.append(m_before["risk_coverage"]["curve"])

        calibration_all[arch] = {
            "seed0": cal_seeds[0],
            "seeds": cal_seeds,
            "temperature_mean": float(np.mean([c["temperature"] for c in cal_seeds])),
            "temperature_std": float(np.std([c["temperature"] for c in cal_seeds])),
            "ece_before_mean": float(np.mean([c["before"]["ece"] for c in cal_seeds])),
            "ece_before_std": float(np.std([c["before"]["ece"] for c in cal_seeds])),
            "ece_after_mean": float(np.mean([c["after"]["ece"] for c in cal_seeds])),
            "ece_after_std": float(np.std([c["after"]["ece"] for c in cal_seeds])),
            "brier_before_mean": float(np.mean([c["before"]["brier"] for c in cal_seeds])),
            "brier_after_mean": float(np.mean([c["after"]["brier"] for c in cal_seeds])),
            "overconfidence_gap_before_mean": float(np.mean([c["before"]["overconfidence_gap"] for c in cal_seeds])),
            "overconfidence_gap_after_mean": float(np.mean([c["after"]["overconfidence_gap"] for c in cal_seeds])),
            # Top-level seed 0 alias for plotting convenience.
            "temperature": cal_seeds[0]["temperature"],
            "before": cal_seeds[0]["before"],
            "after": cal_seeds[0]["after"],
        }
        selective_all[arch] = {
            "seeds": sel_seeds,
            "per_seed_curves": sel_curves,
            "mean_max_coverage_under_10pct": float(np.mean([s["max_coverage_under_10pct"] for s in sel_seeds])),
            "std_max_coverage_under_10pct": float(np.std([s["max_coverage_under_10pct"] for s in sel_seeds])),
            "mean_continuous_coverage_under_10pct": float(np.mean([s["continuous_coverage_under_10pct"] for s in sel_seeds])),
            "mean_risk_at_50pct": float(np.mean([s["risk_at_50pct"] for s in sel_seeds])),
            "mean_risk_at_80pct": float(np.mean([s["risk_at_80pct"] for s in sel_seeds])),
            "std_risk_at_80pct": float(np.std([s["risk_at_80pct"] for s in sel_seeds])),
            "mean_risk_at_100pct": float(np.mean([s["risk_at_100pct"] for s in sel_seeds])),
            "mean_aurc": float(np.mean([s["aurc"] for s in sel_seeds])),
            "std_aurc": float(np.std([s["aurc"] for s in sel_seeds])),
        }

    # Contract verification: batch-size invariance (< 1e-6) + double-run MD5 determinism.
    contract_checks: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for arch in ARCHES:
            ckpt_path = runs_dir / f"{arch}_s0" / "best.pt"
            csv_r1 = tmp / f"{arch}_r1.csv"
            csv_r2 = tmp / f"{arch}_r2.csv"
            csv_b64 = tmp / f"{arch}_b64.csv"
            r1 = run_inference(ckpt_path, split="test", out_csv=csv_r1, metrics_out=tmp / f"{arch}_m1.json", data_path=data_path, batch_size=256, device_arg=device_arg)
            r2 = run_inference(ckpt_path, split="test", out_csv=csv_r2, metrics_out=tmp / f"{arch}_m2.json", data_path=data_path, batch_size=256, device_arg=device_arg)
            r64 = run_inference(ckpt_path, split="test", out_csv=csv_b64, metrics_out=tmp / f"{arch}_m64.json", data_path=data_path, batch_size=64, device_arg=device_arg)
            p256 = np.loadtxt(csv_r1, delimiter=",", skiprows=1, usecols=range(1, 8))
            p64 = np.loadtxt(csv_b64, delimiter=",", skiprows=1, usecols=range(1, 8))
            max_bs_diff = float(np.max(np.abs(p256 - p64)))
            contract_checks[arch] = {
                "md5_run1": r1["csv_md5"],
                "md5_run2": r2["csv_md5"],
                "md5_saved_preds": infer_results[arch]["0"]["csv_md5"],
                "bitwise_identical": bool(r1["csv_md5"] == r2["csv_md5"] == infer_results[arch]["0"]["csv_md5"]),
                "max_prob_diff_bs64_vs_bs256": max_bs_diff,
                "batch_invariant_under_1e6": bool(max_bs_diff < 1e-6),
                "max_row_sum_err": r1["max_prob_sum_err"],
                "row_sum_under_1e5": bool(r1["max_prob_sum_err"] < 1e-5),
            }

    part_d_payload = {
        "device": device_label(device),
        "inference": infer_results,
        "contract_checks": contract_checks,
        "calibration": calibration_all,
        "selective_prediction": selective_all,
    }
    _dump_json(results_dir / "part_d_inference.json", part_d_payload)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_reliability_diagrams(calibration_all, figures_dir)
    plot_risk_coverage(selective_all, figures_dir)
    return part_d_payload


def stage_figures(
    data_path: Path,
    results_dir: Path,
    figures_dir: Path,
) -> None:
    """Regenerate all summary figures from saved JSON artifacts."""
    arrays = load_dermamnist(data_path)
    plot_data_exploration(arrays, figures_dir)

    main_path = results_dir / "main_experiments.json"
    if main_path.is_file():
        main_res = _load_json(main_path)
        plot_training_curves(main_res["histories"], figures_dir)
        seed0_metrics = {
            arch: {
                **main_res["models"][arch]["seeds"]["0"],
                "confusion": main_res["seed0_confusions"][arch],
            }
            for arch in ARCHES
        }
        plot_confusion_matrices(seed0_metrics, figures_dir)
        plot_per_class_recall(main_res["models"], figures_dir)

    part_d_path = results_dir / "part_d_inference.json"
    if part_d_path.is_file():
        part_d = _load_json(part_d_path)
        plot_reliability_diagrams(part_d["calibration"], figures_dir)
        plot_risk_coverage(part_d["selective_prediction"], figures_dir)

    abl_path = results_dir / "ablations.json"
    if abl_path.is_file():
        abl = _load_json(abl_path)
        plot_ablations(abl, figures_dir)


def write_metadata(data_path: Path, results_dir: Path, device_arg: str, elapsed_s: float) -> Dict[str, Any]:
    arrays = load_dermamnist(data_path)
    calc_mean, calc_std = compute_train_channel_stats(arrays["train_x"])
    data_dir = data_path.parent
    data_hashes = {}
    for fname in ("dermamnist_28.npz", "baselines.py", "baseline_scores.json", "README.md"):
        p = data_dir / fname
        if p.is_file():
            data_hashes[fname] = sha256_file(p)
    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ASSIGNMENT_DIR.glob("*.py"))
    }
    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": device_label(resolve_device(device_arg)),
        "versions": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "pillow": PIL.__version__,
        },
        "train_stats_verification": {
            "mandated_mean": list(NORM_MEAN),
            "computed_mean": [round(x, 6) for x in calc_mean],
            "mandated_std": list(NORM_STD),
            "computed_std": [round(x, 6) for x in calc_std],
        },
        "data_sha256": data_hashes,
        "source_sha256": source_hashes,
        "elapsed_seconds": float(elapsed_s),
    }
    _dump_json(results_dir / "metadata.json", meta)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="BME1322 Assignment 5 master reproduction script.")
    parser.add_argument(
        "--stage",
        choices=["all", "train", "infer", "explain", "ablations", "figures"],
        default="all",
        help="Pipeline stage to run (required: --stage all and --stage infer).",
    )
    parser.add_argument("--data", type=Path, default=default_data_path())
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--preds-dir", type=Path, default=DEFAULT_PREDS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse existing run checkpoints if present.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_path = args.data.resolve()

    if args.stage in ("all", "train"):
        print("=== Stage 1: Main 3x3 Training & §2.5 Reproduction Check ===", flush=True)
        stage_train(
            data_path=data_path,
            runs_dir=args.runs_dir,
            results_dir=args.results_dir,
            epochs=args.epochs,
            num_workers=args.num_workers,
            device_arg=args.device,
            reuse_existing=args.reuse_existing,
        )

    if args.stage in ("all", "infer"):
        print("=== Stage 2: Part D Standalone Inference, Calibration & Selective Prediction ===", flush=True)
        stage_infer(
            data_path=data_path,
            runs_dir=args.runs_dir,
            preds_dir=args.preds_dir,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
            device_arg=args.device,
        )

    shared_indices = None
    if args.stage in ("all", "explain"):
        print("=== Stage 3: Part E Grad-CAM & ViT Attention Rollout Attributions ===", flush=True)
        attr = run_attribution_suite(
            cnn_ckpt=args.runs_dir / "cnn_s0" / "best.pt",
            vit_ckpt=args.runs_dir / "vit_s0" / "best.pt",
            data_path=data_path,
            figures_dir=args.figures_dir,
            results_out=args.results_dir / "attribution.json",
            device_arg=args.device,
        )
        shared_indices = attr["shared_indices"]

    if args.stage in ("all", "ablations"):
        print("=== Stage 4: §4.2 Wide MLP & §4.8 Mandatory Ablations ===", flush=True)
        if shared_indices is None and (args.results_dir / "attribution.json").is_file():
            shared_indices = _load_json(args.results_dir / "attribution.json").get("shared_indices")
        run_all_ablations(
            data_path=data_path,
            runs_root=args.runs_dir,
            figures_dir=args.figures_dir,
            results_out=args.results_dir / "ablations.json",
            shared_indices=shared_indices,
            epochs=args.epochs,
            num_workers=args.num_workers,
            device_arg=args.device,
            reuse_existing=args.reuse_existing,
        )

    if args.stage in ("all", "figures"):
        print("=== Stage 5: Regenerating Summary Figures ===", flush=True)
        stage_figures(data_path=data_path, results_dir=args.results_dir, figures_dir=args.figures_dir)

    elapsed = time.perf_counter() - t0
    write_metadata(data_path=data_path, results_dir=args.results_dir, device_arg=args.device, elapsed_s=elapsed)
    print(f"Completed stage={args.stage} in {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
