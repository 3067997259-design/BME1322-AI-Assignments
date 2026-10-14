"""测试用的「暴力参考实现」：故意写得又慢又直白，用来对拍被测代码。

这些函数只出现在测试里，不是提交模型的一部分。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "brute_naive_bayes_scores",
    "brute_bayes_net_scores",
    "brute_components",
    "brute_holes",
]


# ----------------------------------------------------------------------
# 朴素贝叶斯
# ----------------------------------------------------------------------

def brute_naive_bayes_scores(X, y, alpha, *, likelihood="discrete", binarize_threshold=128.0,
                             n_bins=5, value_range=(0.0, 255.0)):
    """按定义逐特征循环计算 ``log P(y) + log P(X|y)``，返回 ``(classes, scores)``。"""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    n, f = X.shape
    scores = np.zeros((n, classes.size))

    if likelihood == "bernoulli":
        design = (X > binarize_threshold).astype(np.float64)
    elif likelihood == "multinomial":
        design = X
    elif likelihood == "discrete":
        lo, hi = value_range
        edges = lo + (hi - lo) * np.arange(1, n_bins) / n_bins
        design = np.digitize(X, edges)
    else:
        raise ValueError(likelihood)

    for ci, c in enumerate(classes):
        sel = y == c
        nc = float(sel.sum())
        scores[:, ci] = np.log((nc + alpha) / (n + alpha * classes.size))
        if likelihood == "multinomial":
            # θ_j = (类内第 j 列计数和 + α) / (类内总计数 + F·α)
            col_sums = X[sel].sum(axis=0)
            total = float(col_sums.sum())
            for j in range(f):
                theta_j = (col_sums[j] + alpha) / (total + alpha * f)
                scores[:, ci] += X[:, j] * np.log(theta_j)
            continue
        for j in range(f):
            col = design[:, j]
            if likelihood == "bernoulli":
                theta = (col[sel].sum() + alpha) / (nc + 2 * alpha)
                scores[:, ci] += col * np.log(theta) + (1 - col) * np.log(1 - theta)
            else:  # discrete
                cnt = np.bincount(col[sel], minlength=n_bins).astype(np.float64)
                theta = (cnt + alpha) / (nc + alpha * n_bins)
                scores[:, ci] += np.log(theta)[col]
    return classes, scores


# ----------------------------------------------------------------------
# 贝叶斯网络
# ----------------------------------------------------------------------

def brute_bayes_net_scores(F, y, order, parents, cardinalities, alpha):
    """按 CPT 定义逐节点循环计算对数联合概率 ``log P(y) + Σ log P(F_i | Pa(F_i))``。"""
    F = np.asarray(F)
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    n = F.shape[0]
    idx = {name: i for i, name in enumerate(order)}
    scores = np.zeros((n, classes.size))

    for ci, c in enumerate(classes):
        sel = y == c
        nc = float(sel.sum())
        scores[:, ci] = np.log((nc + alpha) / (n + alpha * classes.size))
        for name in order:
            vals = F[:, idx[name]]
            nv = int(cardinalities[name])
            par = parents.get(name, ())
            if par:
                pv = F[:, idx[par[0]]]
                npc = int(cardinalities[par[0]])
            else:
                pv = np.zeros(n, dtype=np.int64)
                npc = 1
            for a in range(npc):
                row = sel & (pv == a)
                cnt = np.bincount(vals[row], minlength=nv).astype(np.float64)
                theta = (cnt + alpha) / (cnt.sum() + alpha * nv)
                m = pv == a
                scores[m, ci] += np.log(theta)[vals[m]]
    return classes, scores


# ----------------------------------------------------------------------
# 连通域 / 孔洞
# ----------------------------------------------------------------------

def brute_components(mask2d, eight_connected=True):
    """洪泛法标记连通块，返回 ``(n_components, labels)``。"""
    mask2d = np.asarray(mask2d, dtype=bool)
    H, W = mask2d.shape
    labels = -np.ones((H, W), dtype=np.int64)
    offs = ([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
            if eight_connected else [(-1, 0), (1, 0), (0, -1), (0, 1)])
    n = 0
    for i in range(H):
        for j in range(W):
            if mask2d[i, j] and labels[i, j] == -1:
                stack = [(i, j)]
                labels[i, j] = n
                while stack:
                    a, b = stack.pop()
                    for da, db in offs:
                        x, y = a + da, b + db
                        if 0 <= x < H and 0 <= y < W and mask2d[x, y] and labels[x, y] == -1:
                            labels[x, y] = n
                            stack.append((x, y))
                n += 1
    return n, labels


def brute_holes(mask2d):
    """封闭孔洞数 = 不接触图像边界的 4-连通背景块数量。"""
    mask2d = np.asarray(mask2d, dtype=bool)
    bg = ~mask2d
    n, labels = brute_components(bg, eight_connected=False)
    if n == 0:
        return 0
    h, w = mask2d.shape
    touching = set()
    for j in range(w):
        if bg[0, j]:
            touching.add(int(labels[0, j]))
        if bg[h - 1, j]:
            touching.add(int(labels[h - 1, j]))
    for i in range(h):
        if bg[i, 0]:
            touching.add(int(labels[i, 0]))
        if bg[i, w - 1]:
            touching.add(int(labels[i, w - 1]))
    return n - len(touching)
