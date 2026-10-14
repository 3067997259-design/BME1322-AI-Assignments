"""Assignment 2 —— 贝叶斯网络消融实验（5 折交叉验证，只用训练集）。

回答报告里需要的三个问题：

1. **结构到底有没有用**：把「特征之间的有向边」从 0 条逐步加到 9 条
   （朴素式 → 仅末端边 → 加竖向链 → 交付结构），看交叉验证准确率怎么变。
   0 条边的变体不满足讲义 4.2 节的「至少 2 条边」，只作对照，不会成为提交结构。
2. **平滑系数 alpha**：讲义要求所有 CPT 都平滑，这里看 alpha 取值的影响。
3. **拓扑特征的二值化阈值**：``holes`` 依赖 ``像素 > 阈值`` 的连通域分析；
   阈值越高笔画越细、越容易「断开」而虚增孔洞。这里量化它的敏感性。

用法::

    python assignment2/experiments/run_bn_ablation.py [--out results/bn_ablation.json]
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
from data_utils import find_data_dir, flatten, load_mnist          # noqa: E402
from metrics import accuracy                                       # noqa: E402
from run_bn_search import _ExperimentNet                           # noqa: E402

SEED = 20251014
FOLDS = 5


#: 逐级增加特征间有向边的结构变体。
STRUCTURES: dict[str, dict[str, tuple[str, ...]]] = {
    "0_edges_naive": {},                                   # 纯朴素（不合规，仅对照）
    "3_edges_tail": {"aspect": ("g02",), "hsym": ("g02",), "holes": ("g11",)},
    "6_edges_vchain": {"g10": ("g00",), "g11": ("g01",), "g12": ("g02",),
                       "g20": ("g10",), "g21": ("g11",), "g22": ("g12",)},
    "9_edges_delivered": dict(bn.FEATURE_PARENTS),          # 交付结构
}


def cv_accuracy(F, y, folds, model_factory) -> tuple[float, float, list[float]]:
    """返回 ``(均值, 标准差, 各折准确率)``。

    ``per_fold`` 保留全精度，保证从它反算出的均值与这里返回的均值一致。
    """
    accs = []
    for k in range(len(folds)):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != k])
        model = model_factory().fit_features(F[tr], y[tr])
        accs.append(accuracy(y[va], model.predict_from_features(F[va])))
    arr = np.asarray(accs)
    return float(arr.mean()), float(arr.std(ddof=0)), [float(a) for a in accs]


def main() -> int:
    ap = argparse.ArgumentParser(description="BN 结构/平滑/阈值消融")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (root / "results" / "bn_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    Xtr, ytr, _, _ = load_mnist(data_dir)
    X = flatten(Xtr)
    y = ytr
    print(f"训练集 {X.shape}，{FOLDS} 折交叉验证，随机种子 {SEED}")

    t0 = time.time()
    F = bn.extract_features(X)
    print(f"交付特征矩阵 {F.shape} 计算完成：{time.time() - t0:.1f}s")

    folds = np.array_split(np.random.default_rng(SEED).permutation(X.shape[0]), FOLDS)
    original_parents = dict(bn.FEATURE_PARENTS)
    report: dict = {"seed": SEED, "folds": FOLDS, "n_train": int(X.shape[0]),
                    "note": "全部消融只在训练集上做交叉验证；测试集未参与。",
                    "structure": [], "alpha": [], "threshold": []}

    try:
        # ---------- 1) 结构消融 ----------
        print("\n=== 结构消融（特征间有向边数）===")
        for name, parents in STRUCTURES.items():
            full = {k: tuple(parents.get(k, ())) for k in bn.FEATURE_ORDER}
            bn.FEATURE_PARENTS = full
            n_edges = sum(len(v) for v in full.values())
            strict = n_edges >= 2
            if strict:
                bn.validate_structure()
            factory = (bn.BayesNetClassifier if strict else _ExperimentNet)
            mean, std, per_fold = cv_accuracy(
                F, y, folds, lambda f=factory: f(alpha=0.01))
            report["structure"].append({
                "name": name, "n_feature_edges": n_edges, "compliant": strict,
                "cv_mean_acc": round(mean, 5), "cv_std_acc": round(std, 5), "per_fold": per_fold,
            })
            print(f"  {name:<20s} 边数={n_edges}  合规={strict}  "
                  f"CV acc = {mean:.4f} ± {std:.4f}")

        # ---------- 2) 平滑系数 ----------
        print("\n=== 平滑系数 alpha（交付结构）===")
        bn.FEATURE_PARENTS = {k: tuple(v) for k, v in original_parents.items()}
        bn.validate_structure()
        for alpha in (0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0):
            mean, std, per_fold = cv_accuracy(
                F, y, folds, lambda a=alpha: bn.BayesNetClassifier(alpha=a))
            report["alpha"].append({"alpha": alpha, "cv_mean_acc": round(mean, 5),
                                    "cv_std_acc": round(std, 5), "per_fold": per_fold})
            print(f"  alpha={alpha:<5} CV acc = {mean:.4f} ± {std:.4f}")

        # ---------- 3) 拓扑阈值 ----------
        print("\n=== 拓扑特征二值化阈值（只影响 holes 列）===")
        images = bn._as_images(X)
        holes_col = bn.FEATURE_ORDER.index("holes")
        for thr in (48.0, 64.0, 100.0, 128.0, 160.0, 192.0):
            _, holes = bn._topology_raw(images, threshold=thr)
            F2 = F.copy()
            F2[:, holes_col] = np.digitize(holes, np.asarray(bn.FEATURE_SPECS["holes"]["edges"]))
            # 孔的「≥2」这一档在阈值很低时会消失，记录实际档数
            n_vals = int(len(np.unique(F2[:, holes_col])))
            mean, std, per_fold = cv_accuracy(
                F2, y, folds, lambda: bn.BayesNetClassifier(alpha=0.01))
            report["threshold"].append({
                "threshold": thr, "cv_mean_acc": round(mean, 5),
                "cv_std_acc": round(std, 5), "holes_values": n_vals,
                "holes_counts": np.bincount(F2[:, holes_col]).tolist(),
                "per_fold": per_fold,
            })
            print(f"  阈值={thr:<5} holes档数={n_vals} 分布={np.bincount(F2[:, holes_col]).tolist()}  "
                  f"CV acc = {mean:.4f} ± {std:.4f}")
        del images
    finally:
        bn.FEATURE_PARENTS = original_parents
        bn.validate_structure()

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
