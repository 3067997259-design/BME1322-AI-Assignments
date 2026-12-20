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

from .config import DEFAULT_EVAL_PATH, DEFAULT_FIGURES_DIR, DEFAULT_RESULTS_DIR, resolve_handbook_dir
from .corpus import HandbookCorpus
from .eval import load_eval_questions, score_single_prediction

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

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
    fig, ax = plt.subplots(figsize=(11.8, 5.5), dpi=180)

    offsets = np.linspace(-(len(sub) - 1) / 2, (len(sub) - 1) / 2, len(sub)) * width
    for row, off in zip(sub, offsets):
        st = SYSTEM_STYLE[row["system"]]
        vals = [float(row[m[0]]) for m in metrics]
        bars = ax.bar(
            x + off,
            vals,
            width=width * 0.90,
            label=st["label"],
            color=st["color"],
            edgecolor="#102A43",
            linewidth=0.9,
            hatch=st["hatch"],
            zorder=3,
        )
        for m_idx, (bar, v) in enumerate(zip(bars, vals)):
            # Place 0.00 labels above the 0.03 threshold line on the hallucination column
            y_pos = max(v + 0.02, 0.048) if (m_idx == 4 and v == 0.0) else (v + 0.018)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#102A43",
                zorder=5,
            )

    ax.hlines(0.80, 1 - 0.42, 1 + 0.42, colors="#004D7A", linestyles="--", linewidth=1.3, zorder=4)
    ax.text(1 + 0.43, 0.80, "目标≥0.80", fontsize=7.8, color="#004D7A", va="center")
    ax.hlines(0.85, 3 - 0.42, 3 + 0.42, colors="#004D7A", linestyles="--", linewidth=1.3, zorder=4)
    ax.text(3 + 0.43, 0.85, "目标≥0.85", fontsize=7.8, color="#004D7A", va="center")
    ax.hlines(0.03, 4 - 0.42, 4 + 0.42, colors="#7B3294", linestyles=":", linewidth=1.5, zorder=2)
    ax.text(4 + 0.43, 0.03, "上限≤0.03", fontsize=7.8, color="#7B3294", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=9.8)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlim(-0.55, 4.78)
    ax.set_ylabel("指标数值（0–1）", fontsize=10.5, fontweight="bold")
    ax.set_title("BME1322 课程手册 72 题分层评测：主基线对照（颜色 + 纹理 + 数值三重编码）", fontsize=12, fontweight="bold", pad=14)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#BCCCDC", ncol=4, loc="upper center", bbox_to_anchor=(0.48, 1.01))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ablation_and_cost(rows: list[dict[str, Any]], out_path: Path) -> None:
    keys = ["B2_NaiveRAG", "Ablation_NoCrossRef", "Ablation_NoRetryGate", "Ours_VerifyAgent"]
    sub = [r for r in rows if r["system"] in keys]
    if len(sub) < 2:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=180, gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Ablation breakdown (3 high-contrast metrics so labels never crowd)
    metrics = [
        ("cross_chapter_recall_frac", "跨章全节召回"),
        ("citation_hit_rate", "出处精确命中率"),
        ("keypoint_coverage", "要点覆盖率"),
        ("abstention_f1", "拒答 F1"),
    ]
    x = np.arange(len(metrics))
    width = 0.195
    offsets = np.linspace(-(len(sub) - 1) / 2, (len(sub) - 1) / 2, len(sub)) * width
    for row, off in zip(sub, offsets):
        st = SYSTEM_STYLE[row["system"]]
        vals = [float(row[m[0]]) for m in metrics]
        bars = ax1.bar(
            x + off,
            vals,
            width=width * 0.88,
            label=st["label"],
            color=st["color"],
            edgecolor="#102A43",
            linewidth=0.85,
            hatch=st["hatch"],
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="#102A43",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics], fontsize=9.2)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("指标数值", fontsize=10, fontweight="bold")
    ax1.set_title("(a) 单轮 RAG 与智能体消融对照", fontsize=11, fontweight="bold", pad=10)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.0, loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#BCCCDC")

    # Panel B: Cost-quality Pareto with explicit non-overlapping leader-line annotations
    markers = {
        "B0_BM25": "o",
        "B1_DirectLLM": "s",
        "B2_NaiveRAG": "^",
        "Ours_VerifyAgent": "D",
        "Ablation_NoCrossRef": "P",
        "Ablation_NoRetryGate": "X",
    }
    label_offsets = {
        "B0_BM25": (12, -26),
        "B1_DirectLLM": (12, -8),
        "B2_NaiveRAG": (10, -24),
        "Ablation_NoCrossRef": (-118, 12),
        "Ablation_NoRetryGate": (-124, -42),
        "Ours_VerifyAgent": (-115, -14),
    }
    for row in rows:
        sys_k = row["system"]
        st = SYSTEM_STYLE.get(sys_k, {"label": sys_k, "color": "#333333"})
        toks = float(row["avg_tokens"])
        score = 0.5 * (float(row["keypoint_coverage"]) + float(row["abstention_f1"]))
        ax2.scatter(
            toks,
            score,
            s=115,
            color=st["color"],
            marker=markers.get(sys_k, "o"),
            edgecolors="#102A43",
            linewidths=1.1,
            zorder=5,
        )
        dx, dy = label_offsets.get(sys_k, (8, 8))
        ax2.annotate(
            f"{st['label']}\n({toks:.0f} tok, {score:.3f})",
            xy=(toks, score),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold" if sys_k == "Ours_VerifyAgent" else "normal",
            color="#102A43",
            arrowprops={"arrowstyle": "-", "color": "#627D98", "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFFFF", "edgecolor": "#D9E2EC", "alpha": 0.92},
            zorder=6,
        )

    ax2.set_xlabel("单题平均 Token 消耗", fontsize=10, fontweight="bold")
    ax2.set_ylabel("综合质量均值 0.5×(要点覆盖 + 拒答F1)", fontsize=10, fontweight="bold")
    ax2.set_title("(b) 成本-质量权衡（Token 开销 vs 综合质量）", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlim(-600, 11300)
    ax2.set_ylim(0.35, 1.09)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_category_breakdown(results_dir: Path, eval_path: Path, out_path: Path) -> None:
    """Plot 4 main systems across the 4 stratified question categories."""
    pred_dir = results_dir / "predictions"
    if not pred_dir.is_dir():
        return
    corpus = HandbookCorpus(resolve_handbook_dir())
    qs = {q["id"]: q for q in load_eval_questions(eval_path)}

    main_keys = ["B0_BM25", "B1_DirectLLM", "B2_NaiveRAG", "Ours_VerifyAgent"]
    cats = [
        ("single_fact", "单节事实 (20题)\n要点覆盖率"),
        ("cross_chapter", "跨章关联 (18题)\n要点覆盖率"),
        ("numeric_calc", "数值算例 (14题)\n数值准确率"),
        ("unanswerable", "超纲对抗 (20题)\n正确拒答率"),
    ]

    data: dict[str, list[float]] = {}
    for sk in main_keys:
        pf = pred_dir / f"{sk}.jsonl"
        if not pf.is_file():
            continue
        preds = {o["question_id"]: o for o in [json.loads(l) for l in pf.read_text(encoding="utf-8").splitlines() if l.strip()]}
        scored = [score_single_prediction(qs[qid], preds[qid], corpus) for qid in qs if qid in preds]
        vals: list[float] = []
        for cat_key, _ in cats:
            sub = [r for r in scored if r["category"] == cat_key]
            if cat_key == "unanswerable":
                vals.append(sum(1 for r in sub if r["abstained"]) / len(sub) if sub else 0.0)
            elif cat_key == "numeric_calc":
                vals.append(sum(float(r["numeric_accuracy"] or 0.0) for r in sub) / len(sub) if sub else 0.0)
            else:
                vals.append(sum(float(r["keypoint_coverage"] or 0.0) for r in sub) / len(sub) if sub else 0.0)
        data[sk] = vals

    if not data:
        return

    x = np.arange(len(cats))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=180)
    offsets = np.linspace(-(len(data) - 1) / 2, (len(data) - 1) / 2, len(data)) * width
    for (sk, vals), off in zip(data.items(), offsets):
        st = SYSTEM_STYLE[sk]
        bars = ax.bar(
            x + off,
            vals,
            width=width * 0.90,
            label=st["label"],
            color=st["color"],
            edgecolor="#102A43",
            linewidth=0.9,
            hatch=st["hatch"],
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#102A43",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cats], fontsize=9.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("子集核心指标（0–1）", fontsize=10.5, fontweight="bold")
    ax.set_title("四类分层题型性能拆解：智能体在跨章关联与算例场景优势最为显著", fontsize=11.8, fontweight="bold", pad=12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#BCCCDC", ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate colorblind-safe benchmark figures")
    parser.add_argument("--summary", type=str, default=str(DEFAULT_RESULTS_DIR / "summary.json"))
    parser.add_argument("--eval-file", type=str, default=str(DEFAULT_EVAL_PATH))
    parser.add_argument("--figures-dir", type=str, default=str(DEFAULT_FIGURES_DIR))
    args = parser.parse_args(argv)

    summary_path = Path(args.summary)
    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    fig_dir = Path(args.figures_dir)
    plot_main_comparison(rows, fig_dir / "main_comparison.png")
    plot_ablation_and_cost(rows, fig_dir / "ablation_and_cost.png")
    plot_category_breakdown(summary_path.parent, Path(args.eval_file), fig_dir / "category_breakdown.png")
    print(f"Generated 3 figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
