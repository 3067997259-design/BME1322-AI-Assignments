"""Assignment 2 —— 贝叶斯网络的特征与结构设计分析（仅使用训练集）。

本脚本回答讲义 4.2 / 6.3 节要求「解释清楚」的两个设计问题：

1. **特征选择**：每个候选特征与标签的互信息 ``I(F; Y)``，以及原始取值的分位数。
   分位数就是 :data:`bayes_net.FEATURE_SPECS` 里那些固定分界点的来源 ——
   本脚本把它们连同分布一起打印出来，便于复核「分界点确实取自训练集」，
   而不是让读者只能相信代码里写死的数字；
2. **为什么加特征之间的边**：朴素贝叶斯假设「给定类别后特征条件独立」。
   对候选的有向边 ``parent → child`` 计算条件互信息 ``I(child; parent | Y)``：
   数值越大，说明这条依赖在类别已知后依然存在，值得用一条边显式建模。

用法::

    python assignment2/experiments/run_bn_design.py [--n 60000] [--out results/bn_design.json]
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


def main() -> int:
    ap = argparse.ArgumentParser(description="BN 特征/结构设计分析")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n", type=int, default=60000, help="使用的训练样本数（默认全部）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (root / "results" / "bn_design.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    Xtr, ytr, _, _ = load_mnist(data_dir)
    X = flatten(Xtr)[: args.n]
    y = ytr[: args.n]
    print(f"使用训练集 {X.shape}（测试集不参与设计）")

    t0 = time.time()
    raw = bn.raw_features(X, threshold=bn.INK_THRESHOLD)
    print(f"原始特征计算完成：{time.time() - t0:.1f}s")

    # ---------- 1) 原始取值分布（用于固定离散分界点）----------
    quantiles = [0, 1, 5, 10, 20, 25, 33.3, 50, 66.7, 75, 80, 90, 95, 99, 100]
    dist = {}
    for name in bn.FEATURE_ORDER:
        v = np.asarray(raw[name], dtype=np.float64)
        qs = np.percentile(v, quantiles)
        dist[name] = {
            "quantile_levels": quantiles,
            "quantile_values": [round(float(t), 4) for t in qs],
            "min": float(v.min()), "max": float(v.max()),
            "mean": float(v.mean()), "std": float(v.std()),
            "current_edges": list(bn.FEATURE_SPECS[name]["edges"]),
            "desc": bn.FEATURE_SPECS[name]["desc"],
        }

    # ---------- 2) 互信息 I(F; Y) ----------
    feats = bn.extract_features(X)
    mi = bn.mutual_information(feats, y)
    print("\n=== 各特征与标签的互信息 I(F;Y)（bit）===")
    for name, v in sorted(mi.items(), key=lambda kv: -kv[1]):
        edges = bn.FEATURE_SPECS[name]["edges"]
        counts = np.bincount(feats[:, bn.FEATURE_ORDER.index(name)], minlength=5)[:len(edges) + 1]
        print(f"  {name:<8s} MI={v:6.4f}  档数={len(edges)+1}  分布={counts.tolist()}  {bn.FEATURE_SPECS[name]['desc']}")

    # ---------- 3) 条件互信息 I(child; parent | Y)：论证特征之间的边 ----------
    print("\n=== 条件互信息 I(child ; parent | Y) top 20（bit）===")
    pairs = []
    for child in bn.FEATURE_ORDER:
        for parent in bn.FEATURE_ORDER:
            if child == parent:
                continue
            r = bn.conditional_dependence(feats, y, child, parent)
            pairs.append(r)
    pairs.sort(key=lambda r: -r["cmi_bits"])
    for r in pairs[:20]:
        chosen = r["parent"] in bn.FEATURE_PARENTS.get(r["child"], ())
        print(f"  {r['parent']:<8s} -> {r['child']:<8s}  CMI={r['cmi_bits']:7.4f}"
              f"{'   <= 当前 DAG 采用' if chosen else ''}")

    print("\n=== 当前 DAG 采用的边 ===")
    adopted = []
    for child, parents in bn.FEATURE_PARENTS.items():
        for parent in parents:
            r = bn.conditional_dependence(feats, y, child, parent)
            rank = [i for i, q in enumerate(pairs) if q["child"] == child and q["parent"] == parent]
            adopted.append({**r, "rank_among_candidates_for_child": (rank[0] + 1) if rank else None})
            print(f"  {parent:<8s} -> {child:<8s}  CMI={r['cmi_bits']:7.4f}")

    report = {
        "n_samples": int(X.shape[0]),
        "ink_threshold": bn.INK_THRESHOLD,
        "feature_order": list(bn.FEATURE_ORDER),
        "cardinalities": bn.feature_cardinalities(),
        "specs": {k: {"edges": list(v["edges"]), "labels": list(v["labels"]), "desc": v["desc"]}
                  for k, v in bn.FEATURE_SPECS.items()},
        "raw_distribution": dist,
        "mutual_information_bits": {k: round(v, 6) for k, v in mi.items()},
        "cmi_top50": [{**r, "cmi_bits": round(r["cmi_bits"], 6)} for r in pairs[:50]],
        "adopted_edges": [{**r, "cmi_bits": round(r["cmi_bits"], 6)} for r in adopted],
        "structure": bn.structure_description(),
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
