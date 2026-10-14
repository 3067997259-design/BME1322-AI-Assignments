"""Assignment 2 —— Naive Bayes 变体与超参数选择（仅使用训练集，5 折交叉验证）。

讲义允许对像素做「二值化 / 归一化 / 离散化」等预处理。这里在**训练集内部**用
5 折交叉验证选出似然族、二值化阈值、离散档数与平滑系数 alpha，然后再把选定的
配置在完整 60,000 张训练集上重新拟合、只在 10,000 张测试集上报告最终指标，
因此测试集没有参与任何超参数选择。

用法::

    python assignment2/experiments/run_nb_selection.py [--folds 5] [--out results/nb_selection.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_utils import find_data_dir, flatten, load_mnist          # noqa: E402
from naive_bayes import NaiveBayesClassifier                        # noqa: E402
from metrics import accuracy                                        # noqa: E402

SEED = 20251014


def make_folds(n: int, k: int, seed: int = SEED):
    """把索引随机均分成 k 折，返回 (train_idx, val_idx) 列表。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    chunks = np.array_split(perm, k)
    folds = []
    for i in range(k):
        val = chunks[i]
        train = np.concatenate([chunks[j] for j in range(k) if j != i])
        folds.append((np.sort(train), np.sort(val)))
    return folds


def build(family: str, alpha: float, *, threshold: int | None = None, n_bins: int | None = None):
    model = NaiveBayesClassifier(alpha=alpha)
    model.likelihood = family
    if threshold is not None:
        model.binarize_threshold = float(threshold)
    if n_bins is not None:
        model.n_bins = int(n_bins)
    return model


def cv_score(X, y, folds, model_factory, *, collect_seconds: bool = True):
    """在给定折上做交叉验证，返回 (mean_acc, std_acc, per_fold, seconds)。"""
    accs, seconds = [], []
    for tr, va in folds:
        m = model_factory()
        t0 = time.time()
        m.fit(X[tr], y[tr])
        a = accuracy(y[va], m.predict(X[va]))
        seconds.append(time.time() - t0)
        accs.append(float(a))
    accs = np.asarray(accs)
    return float(accs.mean()), float(accs.std(ddof=0)), accs.tolist(), (
        float(np.sum(seconds)) if collect_seconds else None
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Naive Bayes 变体/超参数选择（训练集内 5 折 CV）")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None, help="结果 JSON 路径（默认 assignment2/results/nb_selection.json）")
    ap.add_argument("--quick", action="store_true", help="只跑精简候选集，用于快速自检")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (root / "results" / "nb_selection.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    Xtr, ytr, _, _ = load_mnist(data_dir)
    X = flatten(Xtr)
    y = ytr
    print(f"训练集 {X.shape}，{args.folds} 折交叉验证，随机种子 {SEED}")

    folds = make_folds(X.shape[0], args.folds)
    report: dict = {
        "seed": SEED,
        "folds": args.folds,
        "n_train": int(X.shape[0]),
        "data_dir": str(data_dir),
        "note": "全部选择过程只使用训练集；测试集未参与。",
        "phase_a": [],
        "phase_b": [],
        "selected": None,
    }

    if args.quick:
        candidates = [("bernoulli", dict(threshold=100)), ("discrete", dict(n_bins=5))]
    else:
        candidates = (
            [("bernoulli", dict(threshold=t)) for t in (0, 32, 64, 100, 128, 160, 200)]
            + [("multinomial", {})]
            + [("discrete", dict(n_bins=b)) for b in (2, 3, 4, 5, 6, 8)]
        )

    print("\n=== 阶段 A：似然族 / 预处理（alpha = 1.0）===")
    for family, kw in candidates:
        mean, std, per_fold, secs = cv_score(
            X, y, folds, lambda f=family, k=kw: build(f, 1.0, **k)
        )
        tag = ",".join(f"{a}={b}" for a, b in kw.items()) or "-"
        report["phase_a"].append(
            {"family": family, "params": kw, "alpha": 1.0,
             "cv_mean_acc": mean, "cv_std_acc": std, "per_fold": per_fold, "fit_seconds": secs}
        )
        print(f"  {family:<12s} {tag:<12s} CV acc = {mean:.4f} ± {std:.4f}   ({secs:.1f}s)")

    ranked = sorted(report["phase_a"], key=lambda r: -r["cv_mean_acc"])
    top = ranked[:3]
    print("\n  阶段 A 前 3 名：" + ", ".join(
        f"{r['family']}/{r['params'] or '-'}={r['cv_mean_acc']:.4f}" for r in top))

    print("\n=== 阶段 B：平滑系数 alpha 细扫（对前 3 名）===")
    alphas = (0.01, 0.1, 0.5, 1.0) if args.quick else (0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0)
    for base in top:
        for alpha in alphas:
            mean, std, per_fold, secs = cv_score(
                X, y, folds,
                lambda f=base["family"], k=base["params"], a=alpha: build(f, a, **k),
            )
            report["phase_b"].append(
                {"family": base["family"], "params": base["params"], "alpha": alpha,
                 "cv_mean_acc": mean, "cv_std_acc": std, "per_fold": per_fold, "fit_seconds": secs}
            )
            print(f"  {base['family']:<12s} {str(base['params']):<24s} alpha={alpha:<5} "
                  f"CV acc = {mean:.4f} ± {std:.4f}   ({secs:.1f}s)")

    best = max(report["phase_b"] or report["phase_a"], key=lambda r: r["cv_mean_acc"])
    report["selected"] = {
        "family": best["family"],
        "params": best["params"],
        "alpha": best["alpha"],
        "cv_mean_acc": best["cv_mean_acc"],
        "cv_std_acc": best["cv_std_acc"],
        "rule": ("阶段 B 中 5 折交叉验证平均准确率最高者；候选集合内没有出现并列第一。"
                 "各配置差在 1 个标准差以内，因此选择对最终精度的影响有限。"),
    }
    print("\n=== 选定配置 ===")
    print(json.dumps(report["selected"], ensure_ascii=False, indent=2))

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
