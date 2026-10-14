"""Assignment 2 —— 贝叶斯网络特征设计搜索（只用训练集，训练/验证切分）。

12 个「区域墨迹密度 + 形态」特征的信息量有限。本脚本在同一套原始特征库上比较
几类设计，选出在验证集上最好的一个，再把它固化进 ``bayes_net.FEATURE_SPECS``：

* 分档数：每特征 3 / 4 / 5 档（分界点取训练分位数）；
* 区域划分：六块语义区域（上/下/左/右/中/全图）vs 3×3 网格；
* 结构：特征之间不加边（朴素式）vs 加纵向链等语义边；
* 平滑系数 alpha。

同时报告一个对照基线：对每个「特征向量取值组合」取训练集多数类再在验证集上预测。
这不是理论上界 —— 分档越多、特征向量越稀疏，查表法反而记住不了，数值会下降；
它衡量的是「完全不建模、直接记忆」能做到什么程度。

用法::

    python assignment2/experiments/run_bn_search.py [--n 40000] [--out results/bn_search.json]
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

SEED = 20251014
IMG = 28
BANDS = ((0, 9), (9, 19), (19, 28))


def grid_raw(images: np.ndarray) -> dict[str, np.ndarray]:
    """3×3 网格的区域平均墨迹强度（归一到 0–1）。"""
    out = {}
    for i, (r0, r1) in enumerate(BANDS):
        for j, (c0, c1) in enumerate(BANDS):
            out[f"g{i}{j}"] = images[:, r0:r1, c0:c1].mean(axis=(1, 2)) / 255.0
    return out


def quantile_edges(vals: np.ndarray, n_bins: int) -> tuple[float, ...]:
    """用训练值分位数造 ``n_bins`` 档的分界点；退化时自动减少档数。

    与 :mod:`bayes_net` 里的固定分界点规则一致：分位数为 0 会造出一个永远取不到的
    档位（数据非负），因此去掉。
    """
    qs = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
    edges = np.unique(np.percentile(vals, qs))
    edges = edges[edges > float(np.min(vals))]
    if edges.size == 0:
        edges = np.unique(np.percentile(vals, [50.0]))
    return tuple(float(v) for v in edges)


# ----------------------------------------------------------------------
# 候选配置
# ----------------------------------------------------------------------
# 每个配置给出：(特征顺序, 每个特征的原始名, 整数型特征集合, 特征父节点)
#: 3×3 网格 + 三个整体形态/拓扑特征，共 12 个特征（讲义上限）。
GRID9 = [f"g{i}{j}" for i in range(3) for j in range(3)]


def _grid_edges(kind: str) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    """网格特征之间的边集，返回 ``(拓扑序, 父节点)``。

    每个子节点恰好有 1 个特征父节点，因此含类别节点后父节点数 = 2，满足讲义约束。
    """
    if kind == "none":
        return list(GRID9), {}
    p: dict[str, tuple[str, ...]] = {}
    if kind == "chain_v":            # 竖向链：同一列上下相邻区域的墨迹量相关
        for j in range(3):
            p[f"g1{j}"] = (f"g0{j}",)
            p[f"g2{j}"] = (f"g1{j}",)
        return list(GRID9), p
    if kind == "chain_h":            # 横向链：同一行左右相邻区域的墨迹量相关
        for i in range(3):
            p[f"g{i}1"] = (f"g{i}0",)
            p[f"g{i}2"] = (f"g{i}1",)
        return list(GRID9), p
    if kind == "hub":                # 中心枢纽：中心区域墨量牵动四周，再向外扩散
        for name in ("g01", "g10", "g12", "g21"):
            p[name] = ("g11",)
        p["g00"] = ("g01",)
        p["g02"] = ("g01",)
        p["g20"] = ("g21",)
        p["g22"] = ("g12",)
        order = ["g11", "g01", "g10", "g12", "g21", "g00", "g02", "g20", "g22"]
        return order, p
    raise ValueError(kind)


def configs():
    """返回 ``name -> (特征顺序, 特征父节点, 分档数)``。"""
    base_order = ["ink", "top", "bottom", "left", "right", "center", "comps",
                  "aspect", "extent", "hsym", "vsym", "holes"]
    base_parents = {"top": ("ink",), "bottom": ("top",), "right": ("left",),
                    "comps": ("ink",), "aspect": ("right",), "extent": ("comps",),
                    "hsym": ("left",), "vsym": ("bottom",), "holes": ("comps",)}

    out: dict[str, tuple[list[str], dict, int]] = {
        # 第一轮对照：区域语义特征 vs 3×3 网格；分档数；有无特征边
        "base3_naive": (base_order, {k: () for k in base_order}, 3),
        "base3_edges": (base_order, base_parents, 3),
        "base5_edges": (base_order, base_parents, 5),
    }

    def grid(name, kind, bins, tail_order, tail_parents):
        prefix, parents = _grid_edges(kind)
        parents = dict(parents)
        parents.update(tail_parents)
        out[name] = (prefix + list(tail_order), parents, bins)

    TAIL_ORDER = ["aspect", "extent", "holes"]
    TAIL_V = {"aspect": ("g02",), "extent": ("g11",), "holes": ("g11",)}
    TAIL_H = {"aspect": ("g20",), "extent": ("g11",), "holes": ("g11",)}

    # 讲义 4.2 节限定每个特征取 2–5 个值，因此分档数最多试到 5。
    for b in (3, 4, 5):
        grid(f"grid_chainv_b{b}", "chain_v", b, TAIL_ORDER, TAIL_V)
    grid("grid_chainh_b5", "chain_h", 5, TAIL_ORDER, TAIL_H)
    grid("grid_hub_b5", "hub", 5, TAIL_ORDER, TAIL_V)
    #: 末端的三个整体特征改为「与特征边无关」的纯朴素基线，用于干净地度量
    #: 「网格单元之间加边」带来的收益。
    out["grid_naive_b5"] = (GRID9 + TAIL_ORDER, {}, 5)
    out["grid_tailonly_b5"] = (GRID9 + TAIL_ORDER, dict(TAIL_V), 5)

    # 末端整体特征的替代方案（都在「网格 + 5 档 + 竖向链」下）
    grid("tail_comps", "chain_v", 5, ["aspect", "comps", "holes"],
         {"aspect": ("g02",), "comps": ("g11",), "holes": ("comps",)})
    grid("tail_vsym", "chain_v", 5, ["aspect", "vsym", "holes"],
         {"aspect": ("g02",), "vsym": ("g20",), "holes": ("g11",)})
    grid("tail_hsym", "chain_v", 5, ["aspect", "hsym", "holes"],
         {"aspect": ("g02",), "hsym": ("g02",), "holes": ("g11",)})
    return out


INTEGER_FEATURES = {"holes", "comps"}


def build_matrix(raw_train, raw_val, order, parents, n_bins, integer_fixed=INTEGER_FEATURES):
    """按配置把原始特征离散化，返回 (F_train, F_val, specs, parents)。"""
    ftr, fva, specs = [], [], {}
    for name in order:
        raw_name = name if name in raw_train else name
        tr = np.asarray(raw_train[raw_name], dtype=np.float64)
        va = np.asarray(raw_val[raw_name], dtype=np.float64)
        if raw_name in integer_fixed:
            edges = (0.5, 1.5) if raw_name == "holes" else (1.5, 2.5)
        else:
            edges = quantile_edges(tr, n_bins)
        if len(edges) < 1 or len(edges) + 1 < 2:
            edges = (float(np.median(tr)),)
        ftr.append(np.digitize(tr, edges).astype(np.int64))
        fva.append(np.digitize(va, edges).astype(np.int64))
        specs[name] = {"edges": tuple(float(e) for e in edges), "labels": (),
                       "desc": ""}
    return (np.column_stack(ftr), np.column_stack(fva), specs,
            {k: parents.get(k, ()) for k in order}, tuple(order))


def apply_structure(order, specs, parents, *, strict: bool = True):
    """把候选结构临时装进 bayes_net 模块（实验专用）。"""
    bn.FEATURE_ORDER = tuple(order)
    bn.FEATURE_SPECS = specs
    bn.FEATURE_PARENTS = {k: tuple(parents.get(k, ())) for k in order}
    if strict:
        bn.validate_structure()


class _ExperimentNet(bn.BayesNetClassifier):
    """绕过讲义结构约束的模型，仅用于「不加特征边」这类消融基线。

    这些基线本身不满足讲义 4.2 节的「特征之间至少有 2 条边」，
    因此只作为对照，不会成为提交结构。
    """

    def _validate(self) -> None:
        pass


def lookup_baseline(F_tr, y_tr, F_va, y_va) -> float:
    """「按特征向量查表取训练集多数类」在验证集上的准确率。

    注意：这**不是**理论上界。分档越多，特征向量越稀疏，查表法越记不住，
    数值反而会下降，所以它只是「不建模、直接记忆」的对照基线。
    """
    key_tr = [tuple(row) for row in F_tr]
    best: dict[tuple, list[int]] = {}
    for k, lab in zip(key_tr, y_tr.tolist()):
        slot = best.get(k)
        if slot is None:
            best[k] = [0] * 10
            slot = best[k]
        slot[lab] += 1
    table = {k: int(np.argmax(v)) for k, v in best.items()}
    hits = 0
    for row, lab in zip(F_va, y_va.tolist()):
        if table.get(tuple(row)) == lab:
            hits += 1
    return hits / len(y_va)


def main() -> int:
    ap = argparse.ArgumentParser(description="BN 特征/结构设计搜索")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--n", type=int, default=40000, help="第一阶段使用的训练样本数")
    ap.add_argument("--val", type=int, default=8000, help="第一阶段验证集大小")
    ap.add_argument("--cv-top", type=int, default=4, help="第二阶段做 5 折 CV 的前几名个数")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_path = Path(args.out) if args.out else (root / "results" / "bn_search.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data_dir = find_data_dir(args.data_dir)
    Xtr, ytr, _, _ = load_mnist(data_dir)
    X = flatten(Xtr)[: args.n]
    y = ytr[: args.n]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(X.shape[0])
    val_idx = perm[: args.val]
    fit_idx = perm[args.val:]
    Xfit, yfit = X[fit_idx], y[fit_idx]
    Xval, yval = X[val_idx], y[val_idx]
    print(f"拟合集 {Xfit.shape}，验证集 {Xval.shape}（随机种子 {SEED}）")

    t0 = time.time()
    raw_fit = bn.raw_features(Xfit)
    raw_val = bn.raw_features(Xval)
    print(f"原始特征计算完成：{time.time() - t0:.1f}s")

    report: dict = {"seed": SEED, "n_fit": int(Xfit.shape[0]), "n_val": int(Xval.shape[0]),
                    "configs": [], "selected": None}
    original = (bn.FEATURE_ORDER, bn.FEATURE_SPECS, bn.FEATURE_PARENTS)

    try:
        for name, (order, parents, n_bins) in configs().items():
            Ftr, Fva, specs, pars, order_t = build_matrix(raw_fit, raw_val, order, parents, n_bins)
            n_edges = sum(len(v) for v in pars.values())
            apply_structure(order_t, specs, pars, strict=(n_edges >= 2))
            nb_values = [len(specs[k]["edges"]) + 1 for k in order_t]
            lb = lookup_baseline(Ftr, yfit, Fva, yval)
            entry = {"name": name, "n_features": len(order_t), "n_bins": n_bins,
                     "values_per_feature": nb_values,
                     "feature_to_feature_edges": n_edges,
                     "lookup_baseline": round(lb, 5), "alphas": []}
            for alpha in (0.01, 0.1, 0.5, 1.0):
                net = _ExperimentNet(alpha=alpha).fit_features(Ftr, yfit)
                acc = accuracy(yval, net.predict_from_features(Fva))
                entry["alphas"].append({"alpha": alpha, "val_acc": round(float(acc), 5)})
            best = max(entry["alphas"], key=lambda r: r["val_acc"])
            entry["best_alpha"] = best["alpha"]
            entry["best_val_acc"] = best["val_acc"]
            report["configs"].append(entry)
            print(f"  {name:<18s} k={len(order_t):2d} bins={n_bins} edges="
                  f"{n_edges:2d}  查表基线={lb:.4f}  "
                  f"最佳 val_acc={best['val_acc']:.4f} (alpha={best['alpha']})")
    finally:
        bn.FEATURE_ORDER, bn.FEATURE_SPECS, bn.FEATURE_PARENTS = original
        bn.validate_structure()

    valid = [r for r in report["configs"] if r["feature_to_feature_edges"] >= 2]
    if not valid:
        raise RuntimeError("没有任何候选配置满足「特征之间至少 2 条边」")
    ranked = sorted(valid, key=lambda r: -r["best_val_acc"])

    # ---------- 第二轮：对单次划分的前几名做 5 折交叉验证 ----------
    # 单次 8,000 张验证集的标准误约 0.5 个百分点，前几名之间的差距多半是噪声，
    # 因此再用全部 60,000 张训练图做 5 折交叉验证复核。
    print("\n=== 第二轮：前 %d 名的 5 折交叉验证（全部训练集）===" % args.cv_top)
    Xall, yall = flatten(Xtr), ytr
    t0 = time.time()
    raw_all = bn.raw_features(Xall)
    print(f"原始特征计算完成：{time.time() - t0:.1f}s")

    cfg_all = configs()
    folds = np.array_split(np.random.default_rng(SEED).permutation(Xall.shape[0]), 5)
    report["cv"] = []
    try:
        for entry in ranked[: args.cv_top]:
            order, parents, n_bins = cfg_all[entry["name"]]
            # 分界点只用每折的训练部分估计，避免验证折泄漏
            accs = []
            for k in range(5):
                va = folds[k]
                tr = np.concatenate([folds[j] for j in range(5) if j != k])
                Ftr, Fva, specs, pars, order_t = build_matrix(
                    {n: v[tr] for n, v in raw_all.items()},
                    {n: v[va] for n, v in raw_all.items()},
                    order, parents, n_bins)
                n_edges = sum(len(v) for v in pars.values())
                apply_structure(order_t, specs, pars, strict=(n_edges >= 2))
                net = _ExperimentNet(alpha=entry["best_alpha"]).fit_features(Ftr, yall[tr])
                accs.append(accuracy(yall[va], net.predict_from_features(Fva)))
            arr = np.asarray(accs)
            rec = {"name": entry["name"], "alpha": entry["best_alpha"],
                   "cv_mean_acc": round(float(arr.mean()), 5),
                   "cv_std_acc": round(float(arr.std(ddof=0)), 5),
                   # per_fold 保留全精度：否则由它反算均值会与 cv_mean_acc 有 1e-5 级偏差
                   "per_fold": [float(a) for a in accs]}
            report["cv"].append(rec)
            print(f"  {entry['name']:<18s} alpha={entry['best_alpha']:<5} "
                  f"CV acc = {arr.mean():.4f} ± {arr.std(ddof=0):.4f}")
    finally:
        bn.FEATURE_ORDER, bn.FEATURE_SPECS, bn.FEATURE_PARENTS = original
        bn.validate_structure()

    winner = max(report["cv"], key=lambda r: r["cv_mean_acc"]) if report["cv"] else None
    if winner is not None:
        base = next(r for r in report["configs"] if r["name"] == winner["name"])
        report["selected"] = {
            "name": winner["name"], "n_features": base["n_features"], "n_bins": base["n_bins"],
            "alpha": winner["alpha"], "cv_mean_acc": winner["cv_mean_acc"],
            "cv_std_acc": winner["cv_std_acc"], "single_split_val_acc": base["best_val_acc"],
            "lookup_baseline": base["lookup_baseline"],
            "rule": "第二阶段 5 折交叉验证平均准确率最高者（只比较合规配置）。",
        }
    print("\n选定配置：", json.dumps(report["selected"], ensure_ascii=False))

    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

