"""Colorblind-safe (Okabe-Ito + hatch patterns + value labels) result plotting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DEFAULT_FIGURES_DIR, DEFAULT_RESULTS_DIR

# Configure CJK-friendly font stack
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Okabe-Ito colorblind-safe palette + distinct hatch patterns
SYSTEM_STYLE: dict[str, dict[str, str]] = {
    "B0_BM25": {"label": "B0 纯BM25", "color": "#8C96A0", "hatch": "///"},
    "B1_DirectLLM": {"label": "B1 直调LLM", "color": "#E69F00", "hatch": "..."},
    "B2_NaiveRAG": {"label": "B2 单轮RAG", "color": "#56B4E9", "hatch": "xxx"},
    "Ours_VerifyAgent": {"label": "Ours 核验智能体", "color": "#004D7A", "hatch": ""},
    "Ablation_NoCrossRef": {"label": "消融: 无跨章展开", "color": "#7B3294", "hatch": "\\\\\\"},
    "Ablation_NoRetryGate": {"label": "消融: 无重检/硬检", "color": "#D55E00", "hatch": "+++"},
}


def plot_main_comparison(rows: list[dict[str, Any]], out_path: Path) -> None:
    main_keys = ["B0_BM25", "B1_DirectLLM", "B2_NaiveRAG", "Ours_VerifyAgent"]
    sub = [r for r in rows if r["system"] in main_keys]
    if not sub:
        return

    metrics = [
        ("recall_at_5_any", "出处召回 Recall@5\n(越高越好)"),
        ("keypoint_coverage", "可答题要点覆盖率\n(越高越好)"),
        ("numeric_accuracy", "算例数值准确率\n(越高越好)"),
        ("abstention_f1", "不可回答拒答 F1\n(越高越好)"),
        ("citation_hallucination_rate", "非法引文幻觉率\n(越低越好)"),
    ]

    x = np.arange(len(metrics))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=180)

    offsets = np.linspace(-(len(sub) - 1) / 2, (len(sub) - 1) / 2, len(sub)) * width
    for row, off in zip(sub, offsets):
        st = SYSTEM_STYLE[row["system"]]
        vals = [float(row[m[0]]) for m in metrics]
        bars = ax.bar(
            x + off,
            vals,
            width=width * 0.92,
            label=st["label"],
            color=st["color"],
            edgecolor="#102A43",
            linewidth=0.9,
            hatch=st["hatch"],
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#102A43",
            )

    # Proposal pre-registered thresholds annotated with distinct dashed markers
    ax.hlines(0.80, 1 - 0.42, 1 + 0.42, colors="#004D7A", linestyles="--", linewidth=1.3)
    ax.text(1 + 0.43, 0.80, "目标≥0.80", fontsize=7.8, color="#004D7A", va="center")
    ax.hlines(0.85, 3 - 0.42, 3 + 0.42, colors="#004D7A", linestyles="--", linewidth=1.3)
    ax.text(3 + 0.43, 0.85, "目标≥0.85", fontsize=7.8, color="#004D7A", va="center")
    ax.hlines(0.03, 4 - 0.42, 4 + 0.42, colors="#7B3294", linestyles=":", linewidth=1.5)
    ax.text(4 + 0.43, 0.05, "上限≤0.03", fontsize=7.8, color="#7B3294", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("指标数值（0–1）", fontsize=10.5, fontweight="bold")
    ax.set_title("BME1322 课程手册 72 题分层评测：主基线对照（颜色 + 纹理 + 数值三重编码）", fontsize=12, fontweight="bold", pad=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#BCCCDC", ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ablation_and_cost(rows: list[dict[str, Any]], out_path: Path) -> None:
    keys = ["B2_NaiveRAG", "Ablation_NoRetryGate", "Ablation_NoCrossRef", "Ours_VerifyAgent"]
    sub = [r for r in rows if r["system"] in keys]
    if len(sub) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8), dpi=180)

    # Panel A: Ablation breakdown
    metrics = [
        ("cross_chapter_recall_frac", "跨章全节召回"),
        ("keypoint_coverage", "要点覆盖率"),
        ("abstention_f1", "拒答 F1"),
        ("citation_hallucination_rate", "引文幻觉率↓"),
    ]
    x = np.arange(len(metrics))
    width = 0.2
    offsets = np.linspace(-(len(sub) - 1) / 2, (len(sub) - 1) / 2, len(sub)) * width
    for row, off in zip(sub, offsets):
        st = SYSTEM_STYLE[row["system"]]
        vals = [float(row[m[0]]) for m in metrics]
        bars = ax1.bar(
            x + off,
            vals,
            width=width * 0.9,
            label=st["label"],
            color=st["color"],
            edgecolor="#102A43",
            linewidth=0.8,
            hatch=st["hatch"],
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics], fontsize=9.2)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("指标数值", fontsize=10, fontweight="bold")
    ax1.set_title("(a) 模块消融对照（跨章追踪与核验回路贡献）", fontsize=10.8, fontweight="bold")
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: Cost-quality Pareto (avg tokens vs Abstention F1 & Keypoint Coverage)
    markers = ["o", "s", "^", "D", "P", "X"]
    for idx, row in enumerate(rows):
        st = SYSTEM_STYLE.get(row["system"], {"label": row["system"], "color": "#333333"})
        toks = float(row["avg_tokens"])
        score = 0.5 * (float(row["keypoint_coverage"]) + float(row["abstention_f1"]))
        ax2.scatter(
            toks,
            score,
            s=115,
            color=st["color"],
            marker=markers[idx % len(markers)],
            edgecolors="#102A43",
            linewidths=1.1,
            zorder=4,
            label=st["label"],
        )
        ax2.annotate(
            f"{st['label']}\n({toks:.0f} tok, {score:.2f})",
            (toks, score),
            textcoords="offset points",
            xytext=(6, 6 if idx % 2 == 0 else -20),
            fontsize=8.0,
            color="#102A43",
        )
    ax2.set_xlabel("单题平均 Token 消耗", fontsize=10, fontweight="bold")
    ax2.set_ylabel("综合质量均值 0.5×(要点覆盖 + 拒答F1)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) 成本-质量权衡（Token 开销 vs 综合准确率）", fontsize=10.8, fontweight="bold")
    ax2.set_ylim(0, 1.08)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate colorblind-safe benchmark figures")
    parser.add_argument("--summary", type=str, default=str(DEFAULT_RESULTS_DIR / "summary.json"))
    parser.add_argument("--figures-dir", type=str, default=str(DEFAULT_FIGURES_DIR))
    args = parser.parse_args(argv)

    rows = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    fig_dir = Path(args.figures_dir)
    plot_main_comparison(rows, fig_dir / "main_comparison.png")
    plot_ablation_and_cost(rows, fig_dir / "ablation_and_cost.png")
    print(f"Generated figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
