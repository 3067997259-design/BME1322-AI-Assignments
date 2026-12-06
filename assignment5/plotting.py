"""Publication-quality, red-green colorblind-safe visualization suite for Assignment 5.

Visual accessibility rules:
  - Uses Okabe-Ito / Tol colorblind-safe hues with wide luminance separation.
  - Every model series is distinguished simultaneously by color, luminance, line style,
    marker shape, and direct text annotation — never hue alone.
  - Confusion matrices and heatmaps use strictly monotonic-luminance colormaps (Blues / cividis)
    with explicit numeric labels inside every cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import CLASSES, CLASS_NAMES_EN, MEL_INDEX

# Consistent model encoding across all figures (color + luminance + linestyle + marker).
MODEL_STYLES: Dict[str, Dict[str, Any]] = {
    "mlp": {
        "label": "MLP (0.671M, no spatial prior)",
        "short": "MLP",
        "color": "#4D4D4D",  # dark charcoal (low luminance)
        "linestyle": ":",
        "marker": "^",
    },
    "cnn": {
        "label": "CNN (0.647M, local inductive bias)",
        "short": "CNN",
        "color": "#0072B2",  # Okabe-Ito blue (mid luminance)
        "linestyle": "-",
        "marker": "o",
    },
    "vit": {
        "label": "ViT (0.544M, global self-attention)",
        "short": "ViT",
        "color": "#E69F00",  # Okabe-Ito amber-orange (high luminance)
        "linestyle": "--",
        "marker": "s",
    },
}


def _configure_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_data_exploration(arrays: Dict[str, np.ndarray], figures_dir: Path) -> Dict[str, str]:
    """Generate §5.2 figures: class distribution bar chart and 7x3 sample gallery."""
    _configure_mpl()
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution across train / val / test.
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=170)
    x = np.arange(len(CLASSES))
    width = 0.26
    splits = [
        ("train", "Train (N=7007)", "#0072B2", ""),
        ("val", "Val (N=1003)", "#56B4E9", "//"),
        ("test", "Test (N=2005)", "#E69F00", ".."),
    ]
    for offset, (sp, lbl, col, hatch) in zip([-width, 0.0, width], splits):
        y = arrays[f"{sp}_y"]
        counts = [int((y == c).sum()) for c in range(len(CLASSES))]
        bars = ax.bar(x + offset, counts, width=width, label=lbl, color=col, edgecolor="#222222", linewidth=0.6, hatch=hatch)
        for b, cnt in zip(bars, counts):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                cnt + 45,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    train_y = arrays["train_y"]
    pct_labels = [f"{c}\n({100.0*(train_y==i).mean():.1f}%)" for i, c in enumerate(CLASSES)]
    ax.set_xticks(x)
    ax.set_xticklabels(pct_labels, fontsize=9)
    ax.set_ylabel("Number of Images", fontsize=10)
    ax.set_ylim(0, 5350)
    ax.set_title("DermaMNIST Class Distribution Across Official Splits (Severe Imbalance: nv 67.0%, df 1.1%)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.8)
    fig.tight_layout()
    p_dist = figures_dir / "class_distribution.png"
    fig.savefig(p_dist, dpi=170)
    plt.close(fig)

    # 2. Sample images: 7 classes x 3 deterministic samples from train split.
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(7.4, 10.2), dpi=170)
    train_x = arrays["train_x"]
    for c_idx, cname in enumerate(CLASSES):
        pos = np.where(train_y == c_idx)[0]
        picks = [int(pos[0]), int(pos[len(pos) // 2]), int(pos[-1])]
        for col_i, sample_i in enumerate(picks):
            ax = axes[c_idx, col_i]
            ax.imshow(train_x[sample_i], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_title(f"Sample #{col_i + 1}", fontsize=9.5)
            if col_i == 0:
                ax.set_ylabel(
                    f"{c_idx}: {cname}\n({CLASS_NAMES_EN[cname]})",
                    fontsize=8.2,
                    rotation=0,
                    labelpad=88,
                    va="center",
                    ha="right",
                )
            ax.set_xlabel(f"train[{sample_i}]", fontsize=7.5, color="#444444")
    fig.suptitle("DermaMNIST 28×28 RGB Sample Gallery (3 Samples per Class)", fontsize=11, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.39, right=0.97, top=0.94, bottom=0.03, wspace=0.14, hspace=0.36)
    p_samples = figures_dir / "class_samples.png"
    fig.savefig(p_samples, dpi=170)
    plt.close(fig)

    return {
        "class_distribution": str(p_dist),
        "class_samples": str(p_samples),
    }


def plot_training_curves(main_runs: Dict[str, List[Dict[str, Any]]], figures_dir: Path) -> str:
    """Plot 3-seed mean ± std training loss, validation macro-F1, and step/epoch LR schedule."""
    _configure_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=170)
    epochs = np.arange(1, len(main_runs["cnn"][0]["history"]) + 1)

    for arch in ("mlp", "cnn", "vit"):
        st = MODEL_STYLES[arch]
        losses = np.array([[r["train_loss"] for r in run["history"]] for run in main_runs[arch]])
        vf1s = np.array([[r["val_macro_f1"] for r in run["history"]] for run in main_runs[arch]])
        lrs = np.array([r["lr"] for r in main_runs[arch][0]["history"]])

        for ax, mat in [(axes[0], losses), (axes[1], vf1s)]:
            mean = mat.mean(axis=0)
            std = mat.std(axis=0)
            ax.plot(
                epochs,
                mean,
                label=st["short"],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markevery=4,
                markersize=4.5,
                linewidth=2.0,
            )
            ax.fill_between(epochs, mean - std, mean + std, color=st["color"], alpha=0.13)

        if arch == "cnn":
            axes[2].plot(epochs, lrs * 1e3, color="#0072B2", linewidth=2.0, marker="o", markevery=4, markersize=4.2)

    axes[0].set_title("Training Loss (mean ± std, 3 seeds)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy (label_smoothing=0.1)")
    axes[0].legend(frameon=True, fontsize=8.8)

    axes[1].set_title("Validation Macro-F1 (mean ± std, 3 seeds)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Macro-F1")
    axes[1].legend(frameon=True, fontsize=8.8, loc="lower right")

    axes[2].set_title("Shared LR Schedule (3-ep Warmup + Cosine)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate (×10⁻³)")
    axes[2].axvline(3, color="#4D4D4D", linestyle=":", linewidth=1.2)
    axes[2].text(3.6, 0.85, "End of 3-ep\nwarmup", fontsize=8, color="#333333")

    fig.tight_layout()
    out = figures_dir / "training_curves.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return str(out)


def plot_confusion_matrices(seed0_metrics: Dict[str, Dict[str, Any]], figures_dir: Path) -> str:
    """Plot side-by-side normalized + raw-count confusion matrices for MLP, CNN, and ViT (seed 0)."""
    _configure_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=170)
    for ax, arch in zip(axes, ("mlp", "cnn", "vit")):
        cm = np.asarray(seed0_metrics[arch]["confusion"], dtype=np.int64)
        row_sum = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sum
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticklabels(CLASSES, fontsize=8.5)
        ax.set_xlabel("Predicted Class", fontsize=9.2)
        if arch == "mlp":
            ax.set_ylabel("True Class", fontsize=9.2)
        m = seed0_metrics[arch]
        ax.set_title(
            f"{MODEL_STYLES[arch]['short']} (seed 0)\nacc={m['acc']:.3f}, macro-F1={m['macro_f1']:.3f}",
            fontsize=9.8,
            fontweight="bold",
        )
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                val = cm_norm[i, j]
                txt_col = "white" if val >= 0.55 else "#111111"
                ax.text(j, i, f"{cm[i, j]}\n({100*val:.0f}%)", ha="center", va="center", fontsize=6.8, color=txt_col)
        ax.grid(False)

    fig.subplots_adjust(left=0.06, right=0.92, top=0.86, bottom=0.15, wspace=0.22)
    cax = fig.add_axes([0.935, 0.17, 0.015, 0.67])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Row-normalized recall", fontsize=8.8)
    fig.suptitle("Test Confusion Matrices (Seed 0): Raw Count and Per-Class Recall (%)", fontsize=11.5, fontweight="bold", y=0.97)
    out = figures_dir / "confusion_matrices.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return str(out)


def plot_per_class_recall(main_agg: Dict[str, Dict[str, Any]], figures_dir: Path) -> str:
    """Plot 3-seed mean ± std TRUE per-class recall for MLP, CNN, and ViT (highlighting mel)."""
    _configure_mpl()
    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=170)
    x = np.arange(len(CLASSES))
    width = 0.25
    hatches = {"mlp": "..", "cnn": "", "vit": "//"}
    for offset, arch in zip([-width, 0.0, width], ("mlp", "cnn", "vit")):
        st = MODEL_STYLES[arch]
        mean_r = np.array(main_agg[arch]["per_class_recall_mean"])
        std_r = np.array(main_agg[arch]["per_class_recall_std"])
        bars = ax.bar(
            x + offset,
            mean_r,
            width=width,
            yerr=std_r,
            capsize=3,
            label=st["label"],
            color=st["color"],
            edgecolor="#222222",
            linewidth=0.7,
            hatch=hatches[arch],
        )
        for b, v, s in zip(bars, mean_r, std_r):
            ax.text(b.get_x() + b.get_width() / 2.0, v + s + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    # Highlight melanoma column with subtle neutral shading.
    ax.axvspan(MEL_INDEX - 0.44, MEL_INDEX + 0.44, color="#CC79A7", alpha=0.10, zorder=0)
    ax.text(MEL_INDEX, 1.03, "mel (clinical focus)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7A2E5C")

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, fontsize=9.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("True Per-Class Recall (3-seed mean ± std)", fontsize=9.8)
    ax.set_title("Per-Class Recall Comparison Across Architectures (Mean of 7 Bars = Balanced Accuracy)", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    out = figures_dir / "per_class_recall.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return str(out)


def plot_reliability_diagrams(calibration_summary: Dict[str, Any], figures_dir: Path) -> str:
    """Plot §4.6.1 reliability diagrams (15 equal-width bins) before & after val-fitted temperature scaling."""
    _configure_mpl()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), dpi=170, sharex=True, sharey=True)

    for col_i, arch in enumerate(("mlp", "cnn", "vit")):
        info = calibration_summary[arch]
        st = MODEL_STYLES[arch]
        for row_i, stage_key in enumerate(("before", "after")):
            ax = axes[row_i, col_i]
            bins = info[stage_key]["ece_bins"]
            centers = [b["center"] for b in bins]
            widths = [b["high"] - b["low"] for b in bins]
            accs = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins]
            confs = [b["mean_conf"] if b["mean_conf"] is not None else 0.0 for b in bins]
            counts = [b["count"] for b in bins]

            ax.plot([0, 1], [0, 1], linestyle="--", color="#333333", linewidth=1.2, label="Perfect calibration")
            # Accuracy bars
            bar_color = st["color"] if stage_key == "before" else "#56B4E9"
            for c, w, a, cf, cnt in zip(centers, widths, accs, confs, counts):
                if cnt == 0:
                    continue
                ax.bar(c, a, width=w * 0.88, color=bar_color, alpha=0.72, edgecolor="#222222", linewidth=0.6)
                # Gap segment (hatched) between accuracy and confidence
                lo, hi = min(a, cf), max(a, cf)
                if hi - lo > 0.005:
                    ax.bar(
                        c,
                        hi - lo,
                        bottom=lo,
                        width=w * 0.88,
                        color="none",
                        edgecolor="#CC79A7",
                        hatch="///",
                        linewidth=0.8,
                    )

            ece_val = info[stage_key]["ece"]
            gap_val = info[stage_key]["overconfidence_gap"]
            tag = "Before Temp. Scaling (T=1.000)" if stage_key == "before" else f"After Val Temp. Scaling (T={info['temperature']:.3f})"
            ax.set_title(
                f"{st['short']} (seed 0) — {tag}\nECE={ece_val:.4f} | mean(conf)-acc={gap_val:+.4f}",
                fontsize=8.9,
                fontweight="bold",
            )
            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(0.0, 1.0)
            if col_i == 0:
                ax.set_ylabel("Empirical Accuracy", fontsize=9.5)
            if row_i == 1:
                ax.set_xlabel("Predicted Confidence (15 Equal-Width Bins)", fontsize=9.2)

    fig.suptitle(
        "Reliability Diagrams Before and After Validation-Fitted Temperature Scaling (Hatched = Calibration Gap)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
    out = figures_dir / "reliability_diagrams.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return str(out)


def plot_risk_coverage(selective_summary: Dict[str, Any], figures_dir: Path) -> str:
    """Plot §4.6.2 selective prediction risk-coverage curves for MLP, CNN, and ViT (3-seed mean + seed 0)."""
    _configure_mpl()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=170)

    for arch in ("mlp", "cnn", "vit"):
        st = MODEL_STYLES[arch]
        per_seed_curves = selective_summary[arch]["per_seed_curves"]
        covs = np.array([p["coverage"] for p in per_seed_curves[0]])
        risks_mat = np.array([[p["risk"] for p in curve] for curve in per_seed_curves])
        mean_r = risks_mat.mean(axis=0)
        std_r = risks_mat.std(axis=0)
        cov10 = selective_summary[arch]["mean_max_coverage_under_10pct"]
        r80 = selective_summary[arch]["mean_risk_at_80pct"]
        ax.plot(
            covs * 100.0,
            mean_r * 100.0,
            label=f"{st['short']} (cov@10%err={cov10*100:.1f}%, err@80%cov={r80*100:.1f}%)",
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markevery=8,
            markersize=5.0,
            linewidth=2.2,
        )
        ax.fill_between(covs * 100.0, (mean_r - std_r) * 100.0, (mean_r + std_r) * 100.0, color=st["color"], alpha=0.12)

    ax.axhline(10.0, color="#CC79A7", linestyle="-.", linewidth=1.4, label="10% Error-Rate Threshold")
    ax.axvline(80.0, color="#888888", linestyle=":", linewidth=1.3, label="80% Coverage Reference")
    ax.set_xlabel("Coverage (% of Test Samples Predicted; Remainder Abstained)", fontsize=9.8)
    ax.set_ylabel("Error Rate on Covered Samples (%)", fontsize=9.8)
    ax.set_xlim(5, 101)
    ax.set_ylim(0, 30)
    ax.set_title("Selective Prediction: Risk–Coverage Curves (3-Seed Mean ± Std, Test Split)", fontsize=10.8, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.4, loc="upper left")
    fig.tight_layout()
    out = figures_dir / "risk_coverage.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return str(out)


def plot_ablations(ablation_payload: Dict[str, Any], figures_dir: Path) -> Dict[str, str]:
    """Generate §4.8.1 data-size curve figure and §4.8.3 input mask probe bar chart."""
    _configure_mpl()

    # 1. Data-size curve (10%, 25%, 50%, 100%)
    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=170)
    curve = ablation_payload["data_size_curve"]
    xs_all = [r["train_fraction"] * 100.0 for r in curve["cnn"]]
    for arch in ("mlp", "cnn", "vit"):
        st = MODEL_STYLES[arch]
        xs = [r["train_fraction"] * 100.0 for r in curve[arch]]
        ys = [r["macro_f1"] for r in curve[arch]]
        ax.plot(
            xs,
            ys,
            label=st["label"],
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markersize=6.8,
            linewidth=2.2,
        )
    # Non-overlapping per-point direct value labels ordered by y-value at each fraction.
    for xi, xv in enumerate(xs_all):
        pts = sorted([(curve[a][xi]["macro_f1"], a) for a in ("mlp", "cnn", "vit")])
        # Bottom point goes below; top point goes above; middle point placed cleanly with small x-shift if tight.
        offsets = [(-0.024, 0.0), (0.017, 3.8 if xv < 80 else -4.8), (0.021, 0.0)]
        for rank_i, (yv, a) in enumerate(pts):
            dy, dx = offsets[rank_i]
            if rank_i == 1 and pts[2][0] - yv < 0.018:
                dy = -0.022
                dx = 4.2 if xv < 80 else -5.2
            ax.text(
                xv + dx,
                yv + dy,
                f"{MODEL_STYLES[a]['short']} {yv:.3f}",
                ha="center",
                va="center",
                fontsize=7.6,
                color=MODEL_STYLES[a]["color"],
                fontweight="bold",
            )

    # Add wide MLP (100%, hidden=512) reference point!
    mw = ablation_payload["mlp_wide_512"]
    ax.scatter([100.0], [mw["macro_f1"]], marker="D", s=65, color="#CC79A7", edgecolor="#222222", zorder=5,
               label=f"MLP wide (hidden=512, 1.47M): {mw['macro_f1']:.3f}")
    ax.annotate(
        f"MLP-512: {mw['macro_f1']:.3f}",
        xy=(100.0, mw["macro_f1"]),
        xytext=(78.0, mw["macro_f1"] - 0.055),
        fontsize=8.2,
        color="#7A2E5C",
        arrowprops={"arrowstyle": "->", "color": "#7A2E5C", "lw": 1.1},
    )

    ax.set_xticks([10, 25, 50, 100])
    ax.set_xticklabels(["10%\n(701)", "25%\n(1752)", "50%\n(3504)", "100%\n(7007)"], fontsize=9.2)
    ax.set_xlabel("Training Subset Size (% and Sample Count, Stratified Nested)", fontsize=9.8)
    ax.set_ylabel("Test Macro-F1 (Seed 0)", fontsize=9.8)
    ax.set_ylim(0.20, 0.68)
    ax.set_title("Ablation 1: Test Macro-F1 vs. Training Data Fraction (+ Wide MLP Control)", fontsize=10.6, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.3, loc="lower right")
    fig.tight_layout()
    p_curve = figures_dir / "ablation_data_curve.png"
    fig.savefig(p_curve, dpi=170)
    plt.close(fig)

    # 2. Input mask probe bar chart (Full vs Center-only vs Border-only vs Majority baseline)
    probes = ablation_payload["input_mask_probes"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=170)
    conds = [
        ("Full Input\n(28×28)", probes["full_input"], "#0072B2", ""),
        ("Center-Only\n(inner 20×20)", probes["center_only_20x20"], "#56B4E9", "//"),
        ("Border-Only\n(outer 4px ring)", probes["border_only_4px"], "#E69F00", ".."),
    ]
    metric_keys = [("acc", "Accuracy"), ("bacc", "Balanced Acc"), ("macro_f1", "Macro-F1"), ("auc_ovr", "AUC (OvR)"), ("auc_mel", "AUC (mel)")]
    x = np.arange(len(metric_keys))
    width = 0.25
    for offset, (lbl, rec, col, hatch) in zip([-width, 0.0, width], conds):
        vals = [rec[k] for k, _ in metric_keys]
        bars = ax.bar(x + offset, vals, width=width, label=lbl, color=col, edgecolor="#222222", linewidth=0.7, hatch=hatch)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4)

    ax.axhline(probes["majority_baseline_acc"], color="#4D4D4D", linestyle="--", linewidth=1.2,
               label=f"Majority baseline acc ({probes['majority_baseline_acc']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in metric_keys], fontsize=9.3)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Test Metric (CNN, Seed 0)", fontsize=9.8)
    ax.set_title("Ablation 3: Spatial Input Mask Probes (Center 20×20 vs. Outer 4px Border Leakage Test)", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.2, loc="upper left", ncol=2)
    fig.tight_layout()
    p_mask = figures_dir / "ablation_mask_probes.png"
    fig.savefig(p_mask, dpi=170)
    plt.close(fig)

    return {
        "ablation_data_curve": str(p_curve),
        "ablation_mask_probes": str(p_mask),
    }
