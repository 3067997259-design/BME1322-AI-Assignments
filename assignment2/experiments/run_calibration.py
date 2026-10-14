"""Assignment 2 —— 置信度校准分析（可靠性图）。

朴素贝叶斯在 MNIST 上会把后验概率推得极其极端（例如真实类别概率 1e-19、
预测类别 1.0），这是「给定类别后 784 个像素条件独立」这一强假设被严重违反的
直接后果：每个像素都贡献一份独立的对数似然证据，误差被放大 784 倍。

本脚本把测试集按「预测类别的后验概率」分桶，统计每个桶里的实际准确率，
画出可靠性图，并给出期望校准误差（ECE）与平均最大后验。

用法::

    python assignment2/experiments/run_calibration.py [--bins 10]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import bayes_net as bn                                            # noqa: E402
import plotting as pl                                             # noqa: E402
from data_utils import find_data_dir, flatten, load_mnist          # noqa: E402
from naive_bayes import NaiveBayesClassifier                       # noqa: E402

NB_ALPHA = 0.01
NB_N_BINS = 8
BN_ALPHA = 0.01


def calibrate(proba: np.ndarray, y_true: np.ndarray, n_bins: int) -> dict:
    """按最大后验分桶，返回可靠性图数据与 ECE。"""
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    n = float(y_true.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            rows.append({"lo": round(lo, 3), "hi": round(hi, 3), "count": 0,
                         "mean_confidence": None, "accuracy": None})
            continue
        mc = float(conf[m].mean())
        ac = float(correct[m].mean())
        rows.append({"lo": round(lo, 3), "hi": round(hi, 3), "count": int(m.sum()),
                     "mean_confidence": round(mc, 5), "accuracy": round(ac, 5)})
        ece += (m.sum() / n) * abs(ac - mc)
    return {
        "n_samples": int(y_true.size),
        "accuracy": round(float(correct.mean()), 5),
        "mean_max_posterior": round(float(conf.mean()), 5),
        "ece": round(float(ece), 5),
        "bins": rows,
        "overconfidence_gap": round(float(conf.mean() - correct.mean()), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="置信度校准分析")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    results_dir = root / "results"
    figures_dir = root / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (results_dir / "calibration.json")

    data_dir = find_data_dir(args.data_dir)
    Xtr, ytr, Xte, yte = load_mnist(data_dir)
    Xtr_f, Xte_f = flatten(Xtr), flatten(Xte)
    print(f"训练集 {Xtr_f.shape}，测试集 {Xte_f.shape}")

    nb = NaiveBayesClassifier(alpha=NB_ALPHA)
    nb.likelihood = "discrete"
    nb.n_bins = NB_N_BINS
    t0 = time.time()
    nb.fit(Xtr_f, ytr)
    nb_proba = nb.predict_proba(Xte_f)
    print(f"Naive Bayes 拟合 {time.time() - t0:.1f}s")

    net = bn.BayesNetClassifier(alpha=BN_ALPHA)
    t0 = time.time()
    net.fit(Xtr_f, ytr)
    net_proba = net.predict_proba_from_features(bn.extract_features(Xte_f))
    print(f"Bayes Net 拟合 {time.time() - t0:.1f}s")

    report = {
        "n_bins": args.bins,
        "naive_bayes": calibrate(nb_proba, yte, args.bins),
        "bayes_net": calibrate(net_proba, yte, args.bins),
        "note": ("ECE = Σ (桶样本占比) × |桶内准确率 − 桶内平均置信度|。"
                 "数值越小说明概率越可信。"),
    }
    print(f"\nNaive Bayes: acc={report['naive_bayes']['accuracy']:.4f} "
          f"平均最大后验={report['naive_bayes']['mean_max_posterior']:.4f} "
          f"ECE={report['naive_bayes']['ece']:.4f}")
    print(f"Bayes Net  : acc={report['bayes_net']['accuracy']:.4f} "
          f"平均最大后验={report['bayes_net']['mean_max_posterior']:.4f} "
          f"ECE={report['bayes_net']['ece']:.4f}")

    # 可靠性图：x 轴用「名义置信度桶中点」（标准做法）。
    # 若改用桶内实测平均置信度，各点会挤在 0.7–1.0 之间，刻度标签互相压叠且难以对齐对角线。
    series = []
    colors = ((70, 130, 200), (214, 108, 30))
    for (key, label, color) in (("naive_bayes", "朴素贝叶斯", colors[0]),
                                ("bayes_net", "贝叶斯网络", colors[1])):
        rows = [r for r in report[key]["bins"] if r["count"] > 0]
        series.append((label, [(r["lo"] + r["hi"]) / 2 for r in rows],
                       [r["accuracy"] for r in rows], color))
    series.append(("完全校准（对角线）", [0.0, 1.0], [0.0, 1.0], (150, 150, 150)))
    pl.line_chart(series, "可靠性图：预测置信度 vs 实际准确率（MNIST 测试集）",
                  figures_dir / "calibration.png",
                  xlabel="预测类别的后验概率（分桶中点）", ylabel="桶内实际准确率",
                  width=760, height=340, label_size=11)

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
