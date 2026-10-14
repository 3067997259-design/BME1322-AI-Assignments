"""BME1322 Assignment 2 —— Small Bayesian Network 统一协议模型。

对应讲义「二、统一模型协议 → 2.2 Small Bayesian Network」与「四、实现要求 → 4.2」：

* 类名 ``BayesNetClassifier``，构造签名 ``__init__(self, alpha: float = 1.0)``，
  ``fit(X, y) -> self``、``predict(X) -> np.ndarray``，可直接被评测程序加载；
* 模块级 ``extract_features(X)``：从 ``(n, 784)`` 原始图像提取 ``(n, k)`` 离散特征，
  ``k ∈ [6, 12]``，每个特征取值数 ``∈ [2, 5]``；
* 手工设计的 DAG：类别节点 ``Y`` 为根，其余为特征节点；
  **每个特征节点的父节点数 ≤ 2**（含 ``Y``），因此最多再挂 1 个特征父节点；
  **特征之间存在 ≥ 2 条有向边**；无隐藏变量；不使用任何自动结构学习算法；
* 全部 CPT 用加 ``alpha`` 的拉普拉斯平滑估计；
* 预测时所有特征都被观测，直接比较对数联合概率

      score(c) = log P(Y=c) + Σ_i log P(F_i | Parents(F_i))

  取 ``argmax_c score(c)``，不需要近似推理。

概率建模、参数估计与预测逻辑全部由本文件实现，未使用 pgmpy / bnlearn 等库。

结构概览
--------
``Y`` 是根；每个特征节点 ``F_i`` 的父集合为 ``{Y} ∪ (至多一个特征)``。特征之间额外
加入的边只用于刻画「在给定数字类别后仍然存在」的依赖，例如「墨迹块数 → 孔洞数」。
具体边集见 :data:`FEATURE_PARENTS`，其经验依据见 :func:`conditional_dependence`。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "BayesNetClassifier",
    "extract_features",
    "FEATURE_ORDER",
    "FEATURE_SPECS",
    "FEATURE_PARENTS",
    "CLASS_NODE",
    "IMAGE_SHAPE",
    "INK_THRESHOLD",
    "conditional_dependence",
    "structure_description",
]

# ----------------------------------------------------------------------
# 基本常量
# ----------------------------------------------------------------------

#: 图像尺寸（协议约定输入为展平后的 784 维）。
IMAGE_SHAPE = (28, 28)
_N_PIXELS = IMAGE_SHAPE[0] * IMAGE_SHAPE[1]

#: 结构特征（连通块、孔洞）使用的二值化阈值。
#: 128 是 0–255 的中点：低于它的像素多为抗锯齿边缘，计入会让笔画「粘连」或「断裂」，
#: 从而改变连通块与孔洞数。报告 3.5 节表 3.6 给出了阈值敏感性实验。
INK_THRESHOLD = 128.0

#: 类别节点名。
CLASS_NODE = "Y"

#: 3×3 网格的分带边界：行/列各切成 0–8、9–18、19–27 三段。
_BANDS: tuple[tuple[int, int], ...] = ((0, 9), (9, 19), (19, 28))

#: 平滑系数下界（与 naive_bayes.py 一致的数值保护）。
_ALPHA_FLOOR = 1e-12


# ----------------------------------------------------------------------
# 特征定义
# ----------------------------------------------------------------------
# 每个特征给出：raw 名称、离散分界点（不含两端）、各档语义标签。
# 分界点取自训练集（60,000 张）上该特征的经验分位数，取整后固定为常量；
# 因此 extract_features 是纯函数（不需要 fit），也不会接触测试集。
#
# 取值数都在 2–5 之间，满足讲义 4.2 节要求。

FEATURE_SPECS: dict[str, dict] = {
    # ---- 3×3 网格区域墨迹密度（最终采用的 9 个区域特征）----
    # 分界点 = 训练集 60,000 张上该量的 20/40/60/80 分位数（取 4 位小数后固定），
    # 因此 extract_features 是纯函数，不需要 fit，也不会接触测试集。
    # 某些角落区域（如 g00/g22）有大量样本墨迹为 0，其 20 分位数正好是 0.0；
    # 保留这样的分界点会产生一个永远取不到的档位，因此直接去掉。
    "g00": {"edges": (0.0173,), "labels": ("空", "有墨"),
            "desc": "左上区域（行 0–8，列 0–8）平均墨迹强度"},
    "g01": {"edges": (0.1045, 0.1536, 0.2026, 0.2614), "labels": ("很少", "少", "中", "多", "很多"),
            "desc": "上中区域（行 0–8，列 9–18）平均墨迹强度"},
    "g02": {"edges": (0.0073, 0.0422, 0.0947), "labels": ("空", "少", "中", "多"),
            "desc": "右上区域（行 0–8，列 19–27）平均墨迹强度"},
    "g10": {"edges": (0.0158, 0.0594, 0.1305), "labels": ("空", "少", "中", "多"),
            "desc": "左中区域（行 9–18，列 0–8）平均墨迹强度"},
    "g11": {"edges": (0.2817, 0.3565, 0.4234, 0.5066), "labels": ("很少", "少", "中", "多", "很多"),
            "desc": "正中区域（行 9–18，列 9–18）平均墨迹强度"},
    "g12": {"edges": (0.0049, 0.0489, 0.1049, 0.1822), "labels": ("很少", "少", "中", "多", "很多"),
            "desc": "右中区域（行 9–18，列 19–27）平均墨迹强度"},
    "g20": {"edges": (0.0221, 0.0865), "labels": ("空", "少", "多"),
            "desc": "左下区域（行 19–27，列 0–8）平均墨迹强度"},
    "g21": {"edges": (0.155, 0.2032, 0.249, 0.3066), "labels": ("很少", "少", "中", "多", "很多"),
            "desc": "下中区域（行 19–27，列 9–18）平均墨迹强度"},
    "g22": {"edges": (0.0057, 0.0531), "labels": ("空", "少", "多"),
            "desc": "右下区域（行 19–27，列 19–27）平均墨迹强度"},
    # ---- 整体形态与拓扑 ----
    "aspect": {"edges": (0.6, 0.7, 0.8, 0.95), "labels": ("很竖长", "竖长", "方正", "横宽", "很横宽"),
               "desc": "墨迹外接框的宽高比 w/h"},
    "hsym": {"edges": (0.8258, 0.8528, 0.8734, 0.8954), "labels": ("很低", "低", "中", "高", "很高"),
             "desc": "左右镜像一致性 1 - mean|I - I[:, ::-1]|/255"},
    "holes": {"edges": (0.5, 1.5), "labels": ("0 个", "1 个", "≥2 个"),
              "desc": "封闭背景孔洞数（不接触图像边界的 4-连通背景块）"},
    # ---- 以下候选特征不进入最终模型。----
    # 它们仍然由 _raw_batch 计算（供 experiments/ 复现「区域划分方式」的对比实验），
    # 这里保留当初的参考分档点，便于 run_bn_design.py 把它们连同分布一起写进
    # results/bn_design.json 存档。注意：run_bn_search.py 的对比实验会针对每种
    # 配置重新推导分档点，并不读取下面这些 edges。
    "ink": {"edges": (0.109, 0.147), "labels": ("稀疏", "中等", "浓密"),
            "desc": "全图平均墨迹强度（x/255）"},
    "top": {"edges": (0.062, 0.100), "labels": ("少", "中", "多"),
            "desc": "上三分之一（行 0–8）平均墨迹强度"},
    "bottom": {"edges": (0.077, 0.120), "labels": ("少", "中", "多"),
               "desc": "下三分之一（行 19–27）平均墨迹强度"},
    "left": {"edges": (0.016, 0.052), "labels": ("少", "中", "多"),
             "desc": "左三分之一（列 0–8）平均墨迹强度"},
    "right": {"edges": (0.031, 0.075), "labels": ("少", "中", "多"),
              "desc": "右三分之一（列 19–27）平均墨迹强度"},
    "center": {"edges": (0.334, 0.449), "labels": ("空", "中", "实"),
               "desc": "中央 10×10 区域平均墨迹强度"},
    "extent": {"edges": (0.317, 0.396), "labels": ("细瘦", "中等", "饱满"),
               "desc": "墨迹像素数 / 外接框面积"},
    "vsym": {"edges": (0.827, 0.869), "labels": ("低", "中", "高"),
             "desc": "上下镜像一致性 1 - mean|I - I[::-1, :]|/255"},
    "comps": {"edges": (1.5, 2.5), "labels": ("1 块", "2 块", "≥3 块"),
              "desc": "8-连通墨迹连通块数量"},
}

#: 最终进入模型的 12 个离散特征（讲义允许 6–12 个，每个特征 2–5 个取值）。
#:
#: 排列顺序即拓扑序：任何特征父节点都排在其子节点之前，因此
#: :data:`FEATURE_PARENTS` 定义的图必然无环。
#: 设计过程与两种区域划分方式的对比见报告 3.1–3.3 节，原始数据在
#: ``results/bn_search.json``。
FEATURE_ORDER: tuple[str, ...] = (
    "g00", "g01", "g02",
    "g10", "g11", "g12",
    "g20", "g21", "g22",
    "aspect", "hsym", "holes",
)

#: DAG 中特征节点额外（除类别节点 ``Y`` 之外）的父节点。
#:
#: 约束：``len(parents) <= 1``，于是含 ``Y`` 后每个特征节点父节点数 ≤ 2；
#: 且每个父节点在 :data:`FEATURE_ORDER` 中都更靠前，结构必然无环。
#: 边集不是拍脑袋定的：先在候选结构之间做消融（``results/bn_search.json``），
#: 再对保留的每条边度量条件互信息 ``I(child ; parent | Y)``
#: （:func:`conditional_dependence`，结果在 ``results/bn_design.json``）。
#:
#: * ``g0j → g1j → g2j``：同一列上/中/下相邻区域的墨迹量相关。
#:   数字笔画常常纵向贯穿多行，因此「上面有墨」会提高「中间/下面也有墨」的概率；
#:   朴素贝叶斯强行假设三者条件独立，这三条链是对该假设的直接修正。
#: * ``g02 → aspect``：右上区域是否有墨，直接决定外接框的右边界，从而决定宽高比 w/h。
#: * ``g02 → hsym``：左右镜像一致性由两侧墨量共同决定，右上区域的墨量会改变
#:   「左右是否对称」的条件分布（两侧都空时天然对称）。
#: * ``g11 → holes``：中心区域墨量越少，越可能是围成环状的数字（0、6、8、9），
#:   它们才会产生封闭孔洞；反之实心数字孔洞为 0。
FEATURE_PARENTS: dict[str, tuple[str, ...]] = {
    "g00": (),
    "g01": (),
    "g02": (),
    "g10": ("g00",),
    "g11": ("g01",),
    "g12": ("g02",),
    "g20": ("g10",),
    "g21": ("g11",),
    "g22": ("g12",),
    "aspect": ("g02",),
    "hsym": ("g02",),
    "holes": ("g11",),
}


# ----------------------------------------------------------------------
# 原始特征（连续/计数）
# ----------------------------------------------------------------------

def _as_images(X) -> np.ndarray:
    """把 ``(n, 784)`` 或 ``(n, 28, 28)`` 统一成 ``(n, 28, 28)`` float32。"""
    arr = np.asarray(X)
    if arr.ndim == 2:
        if arr.shape[1] != _N_PIXELS:
            raise ValueError(f"X 的第二维应为 {_N_PIXELS}，收到 {arr.shape[1]}")
        arr = arr.reshape(-1, *IMAGE_SHAPE)
    elif arr.ndim == 3 and tuple(arr.shape[1:]) == IMAGE_SHAPE:
        pass
    else:
        raise ValueError(f"X 形状应为 (n, {_N_PIXELS}) 或 (n, 28, 28)，收到 {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("X 不能为空")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _region_mean(images: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """区域平均墨迹强度（已归一到 0–1）。``r1``/``c1`` 为开区间上界。"""
    return images[:, r0:r1, c0:c1].mean(axis=(1, 2)) / 255.0


# ----------------------------------------------------------------------
# 拓扑特征：连通块数与封闭孔洞数
# ----------------------------------------------------------------------
# 这里自行实现了一个「行程（run）+ 并查集」的连通域标记：
#   1. 每行把连续前景像素压成一个 run（行内不可能再分裂，8-连通也一样）；
#   2. 只在相邻两行之间建立候选等价对（8-连通看 3 个列偏移，4-连通只看同列）；
#   3. 用「钩挂 + 指针跳跃」把等价对合并成连通块。
# 全过程只依赖 NumPy，且对整批图像向量化，因此 6 万张图也能在可接受时间内跑完。

def _run_ids(mask: np.ndarray):
    """把 ``(B,H,W)`` 布尔掩码压缩成行程编号。

    :return: ``(run_id, run_start_col, run_end_col, n_runs)``
        ``run_id`` 为每个前景像素所属 run 的全局编号（背景处为 -1），
        ``run_start_col`` / ``run_end_col`` 为 run 的列范围（背景处无意义）。
    """
    B, H, W = mask.shape
    pad = np.zeros((B, H, W + 2), dtype=np.int8)
    pad[:, :, 1:W + 1] = mask
    d = np.diff(pad, axis=2)                      # (B,H,W+1)：d[c] = mask[c] - mask[c-1]
    pos = np.arange(W + 1, dtype=np.int32)

    # 前景列 c 所属 run 的起点：c 左侧（含 c）最近的 d==1 位置 —— 需要前缀「最大值」
    run_start_padded = np.maximum.accumulate(np.where(d == 1, pos, np.int32(-1)), axis=2)
    # run 的终点：c 右侧最近的 d==-1 位置减 1 —— 需要后缀「最小值」
    big = np.int32(W + 10)
    next_end = np.minimum.accumulate(
        np.where(d == -1, pos, big)[:, :, ::-1], axis=2
    )[:, :, ::-1]
    run_start = run_start_padded[:, :, :W]                    # (B,H,W)
    run_end = next_end[:, :, 1:W + 1] - 1                     # (B,H,W)

    # run 在「padded 列轴」上的编号：起点计数前缀和
    cum = np.cumsum((d == 1).reshape(B, -1), axis=1).reshape(B, H, W + 1)
    # 背景位置的 run_start 仍是哨兵值 -1，直接拿去 gather 会越界；
    # 这些位置的 run_id 之后会被 where(mask, ...) 置为 -1，这里先钳到合法下标即可。
    rs_safe = np.where(mask, np.maximum(run_start, np.int32(0)), np.int32(0))
    rows = np.arange(H, dtype=np.int64)[:, None] * (W + 1)
    gather_idx = (rows[None, :, :] + rs_safe.astype(np.int64)).reshape(B, -1)
    run_no = np.take_along_axis(cum.reshape(B, -1), gather_idx, axis=1).reshape(B, H, W)

    max_runs = H * (W + 1)                       # 每行最多 ceil(W/2) 个 run，这里取安全上界
    img_idx = np.arange(B, dtype=np.int64)[:, None, None]
    run_id = np.where(mask, img_idx * max_runs + (run_no - 1), np.int64(-1))
    return run_id, run_start, run_end, max_runs


def _union_find_roots(parent: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """对 ``ids`` 做指针跳跃，返回它们各自的根（``parent`` 已被就地合并过）。"""
    p = parent[ids]
    for _ in range(64):
        q = parent[p]
        if np.array_equal(q, p):
            return p
        p = q
    raise RuntimeError("并查集指针跳跃未在 64 轮内收敛（不应发生）")


def _component_stats(mask: np.ndarray, *, eight_connected: bool):
    """统计 ``(B,H,W)`` 掩码里每张图的连通块数与「不接触边界」的块数。

    :return: ``(total_per_image, non_border_per_image)``，均为 ``(B,)`` int64。
    """
    B, H, W = mask.shape
    run_id, run_start, run_end, max_runs = _run_ids(mask)
    total_nodes = B * max_runs

    # ---- 1) 收集相邻两行之间的候选等价对 ----
    top_ids = run_id[:, :-1, :]                     # (B,H-1,W)
    top_ok = mask[:, :-1, :]
    bottom_ids = run_id[:, 1:, :]                   # (B,H-1,W)
    bottom_ok = mask[:, 1:, :]

    def _shift_cols(arr, off):
        """把 ``arr[:, :, c]`` 平移到第 ``c - off`` 列（越界处补 0）。

        掩码与 run 编号必须用同一个平移，否则会拿到错位的 run id。
        """
        if off == 0:
            return arr
        out = np.zeros_like(arr)
        if off == -1:
            out[:, :, 1:] = arr[:, :, :-1]
        else:
            out[:, :, :-1] = arr[:, :, 1:]
        return out

    pairs_u, pairs_v = [], []
    offsets = (-1, 0, 1) if eight_connected else (0,)
    for off in offsets:
        shifted_ok = _shift_cols(bottom_ok, off)
        shifted_ids = _shift_cols(bottom_ids, off)
        valid = top_ok & shifted_ok
        if not valid.any():
            continue
        pairs_u.append(top_ids[valid])
        pairs_v.append(shifted_ids[valid])

    # ---- 2) 并查集合并 ----
    parent = np.arange(total_nodes, dtype=np.int64)
    if pairs_u:
        u = np.concatenate(pairs_u)
        v = np.concatenate(pairs_v)
        key = np.minimum(u, v) * total_nodes + np.maximum(u, v)
        key = np.unique(key)
        u = key // total_nodes
        v = key % total_nodes
        # 路径折半的 find；候选对已被 np.unique 压到与图像数同阶
        for i in range(u.size):
            a, b = u[i], v[i]
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[max(a, b)] = min(a, b)

    # ---- 3) 每个 run 的根、行号、列范围 ----
    flat = run_id.ravel()
    present = flat >= 0
    flat_present = flat[present]
    uniq, first = np.unique(flat_present, return_index=True)

    rr = np.broadcast_to(np.arange(H, dtype=np.int64)[:, None], (B, H, W)).ravel()
    rs_flat = run_start.ravel()
    re_flat = run_end.ravel()
    row_of_run = rr[present][first]
    col_lo = rs_flat[present][first]
    col_hi = re_flat[present][first]

    roots = _union_find_roots(parent, uniq)

    # ---- 4) 按 (图像, 根) 聚合 ----
    img_of_run = uniq // max_runs
    comp_key = img_of_run * total_nodes + roots
    keys, inv = np.unique(comp_key, return_inverse=True)
    total_per_image = np.bincount(keys // total_nodes, minlength=B).astype(np.int64)

    touches_border = (row_of_run == 0) | (row_of_run == H - 1) | (col_lo == 0) | (col_hi == W - 1)
    comp_touch = np.bincount(inv, weights=touches_border.astype(np.float64),
                             minlength=keys.size) > 0.0
    img_of_comp = keys // total_nodes
    non_border = np.bincount(img_of_comp[~comp_touch], minlength=B).astype(np.int64)
    return total_per_image, non_border


def _topology_raw(images: np.ndarray, *, batch: int = 1024, threshold: float = INK_THRESHOLD):
    """逐批计算 ``(comps, holes)`` 两个原始计数特征。"""
    n = images.shape[0]
    comps = np.zeros(n, dtype=np.int64)
    holes = np.zeros(n, dtype=np.int64)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        chunk = images[s:e]
        fg = chunk > threshold
        # 8-连通前景块数
        total_fg, _ = _component_stats(fg, eight_connected=True)
        comps[s:e] = total_fg
        # 4-连通背景块中，不接触边界的块 = 孔洞
        bg = ~fg
        _, non_border_bg = _component_stats(bg, eight_connected=False)
        holes[s:e] = non_border_bg
    return comps, holes


# ----------------------------------------------------------------------
# 原始特征总表
# ----------------------------------------------------------------------

def _raw_batch(images: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """对一小批 ``(b, 28, 28)`` 图像计算全部候选特征的原始值。"""
    norm = images / 255.0
    feats: dict[str, np.ndarray] = {}
    feats["ink"] = norm.mean(axis=(1, 2))

    # 3×3 网格区域墨迹密度：最终采用的 9 个区域特征
    for i, (r0, r1) in enumerate(_BANDS):
        for j, (c0, c1) in enumerate(_BANDS):
            feats[f"g{i}{j}"] = _region_mean(images, r0, r1, c0, c1)

    # 六块语义区域（保留作对照：实验里它明显不如 3×3 网格）
    feats["top"] = _region_mean(images, 0, 9, 0, 28)
    feats["bottom"] = _region_mean(images, 19, 28, 0, 28)
    feats["left"] = _region_mean(images, 0, 28, 0, 9)
    feats["right"] = _region_mean(images, 0, 28, 19, 28)
    feats["center"] = _region_mean(images, 9, 19, 9, 19)

    # 镜像一致性：1 - 平均绝对差/255，取值 0（完全不对称）–1（完全对称）
    feats["hsym"] = 1.0 - np.abs(norm - norm[:, :, ::-1]).mean(axis=(1, 2))
    feats["vsym"] = 1.0 - np.abs(norm - norm[:, ::-1, :]).mean(axis=(1, 2))
    del norm

    fg = images > threshold
    ink_px = fg.sum(axis=(1, 2)).astype(np.float64)
    has_ink = ink_px > 0

    # 外接框；没有墨迹的极端输入退化为整幅图，避免除零
    rows_any = fg.any(axis=2)          # (b, H)：该行是否有墨
    cols_any = fg.any(axis=1)          # (b, W)：该列是否有墨
    H, W = IMAGE_SHAPE
    row_min = np.where(has_ink, np.argmax(rows_any, axis=1), 0)
    row_max = np.where(has_ink, H - 1 - np.argmax(rows_any[:, ::-1], axis=1), H - 1)
    col_min = np.where(has_ink, np.argmax(cols_any, axis=1), 0)
    col_max = np.where(has_ink, W - 1 - np.argmax(cols_any[:, ::-1], axis=1), W - 1)

    box_h = (row_max - row_min + 1).astype(np.float64)
    box_w = (col_max - col_min + 1).astype(np.float64)
    feats["aspect"] = np.where(has_ink, box_w / box_h, 0.0)
    feats["extent"] = np.where(has_ink, ink_px / (box_h * box_w), 0.0)
    del fg, rows_any, cols_any

    comps, holes = _topology_raw(images, threshold=threshold)
    feats["comps"] = comps.astype(np.float64)
    feats["holes"] = holes.astype(np.float64)
    return feats


def raw_features(X, *, threshold: float = INK_THRESHOLD, batch: int = 4096) -> dict:
    """返回全部候选特征的原始（未离散化）取值，键为特征名。

    分批计算以限制峰值内存（60,000 张图整批转 float32 会多占几百 MB）。
    """
    images = _as_images(X)
    n = images.shape[0]
    chunks: list[dict[str, np.ndarray]] = []
    for s in range(0, n, batch):
        chunks.append(_raw_batch(images[s:s + batch], threshold))
    return {name: np.concatenate([c[name] for c in chunks]) for name in chunks[0]}


def _discretize(name: str, raw: np.ndarray) -> np.ndarray:
    """按 :data:`FEATURE_SPECS` 把原始值离散成 0..(档数-1) 的整数。"""
    edges = np.asarray(FEATURE_SPECS[name]["edges"], dtype=np.float64)
    return np.digitize(np.asarray(raw, dtype=np.float64), edges).astype(np.int64)


def extract_features(X) -> np.ndarray:
    """
    从原始 784 维图像中提取离散特征。

    :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
    :return: shape 为 (n_samples, k) 的离散特征矩阵，``k = len(FEATURE_ORDER)``，
             元素为 ``0..(档数-1)`` 的整数（每列档数在 2–5 之间）。
    """
    raw = raw_features(X)
    cols = [_discretize(name, raw[name]) for name in FEATURE_ORDER]
    return np.column_stack(cols).astype(np.int64)


def feature_cardinalities() -> dict[str, int]:
    """每个特征的取值档数。"""
    return {name: len(FEATURE_SPECS[name]["edges"]) + 1 for name in FEATURE_ORDER}


# ----------------------------------------------------------------------
# 结构描述与合法性检查
# ----------------------------------------------------------------------

def structure_description() -> dict:
    """返回 DAG 的结构描述（节点、边、每个特征节点的父节点），供报告与画图使用。"""
    edges: list[tuple[str, str]] = []
    for name in FEATURE_ORDER:
        edges.append((CLASS_NODE, name))
        for p in FEATURE_PARENTS.get(name, ()):
            edges.append((p, name))
    return {
        "class_node": CLASS_NODE,
        "feature_nodes": list(FEATURE_ORDER),
        "feature_parents": {k: list(v) for k, v in FEATURE_PARENTS.items()},
        "edges": [list(e) for e in edges],
        "n_feature_to_feature_edges": sum(len(v) for v in FEATURE_PARENTS.values()),
        "cardinalities": feature_cardinalities(),
    }


def validate_structure() -> None:
    """检查讲义 4.2 节对结构的全部硬性约束，不合规直接抛错。"""
    k = len(FEATURE_ORDER)
    if not (6 <= k <= 12):
        raise ValueError(f"特征数必须在 6–12 之间，当前 {k}")
    if len(set(FEATURE_ORDER)) != k:
        raise ValueError("FEATURE_ORDER 存在重复特征")
    for name in FEATURE_ORDER:
        c = len(FEATURE_SPECS[name]["edges"]) + 1
        if not (2 <= c <= 5):
            raise ValueError(f"特征 {name} 的取值数 {c} 不在 2–5 之间")
    order_index = {n: i for i, n in enumerate(FEATURE_ORDER)}
    n_feature_edges = 0
    for name in FEATURE_ORDER:
        parents = FEATURE_PARENTS.get(name, ())
        # 含类别节点后，父节点总数不超过 2
        if len(parents) + 1 > 2:
            raise ValueError(f"特征节点 {name} 的父节点数 {len(parents) + 1} 超过 2")
        for p in parents:
            if p not in order_index:
                raise ValueError(f"特征 {name} 的父节点 {p} 不是已知特征节点")
            if order_index[p] >= order_index[name]:
                raise ValueError(f"边 {p}->{name} 违反了拓扑序，结构可能成环")
            n_feature_edges += 1
    if n_feature_edges < 2:
        raise ValueError(f"特征之间的有向边至少 2 条，当前 {n_feature_edges}")
    if set(FEATURE_PARENTS) != set(FEATURE_ORDER):
        raise ValueError("FEATURE_PARENTS 与 FEATURE_ORDER 的键不一致")


# ----------------------------------------------------------------------
# 条件依赖度量（用于论证「为什么加这条边」）
# ----------------------------------------------------------------------

def _observed_cardinality(values: np.ndarray, declared: int) -> int:
    """实际要用的档位数：取「声明档数」与「数据中出现的最大档位+1」的较大者。

    分析函数不该因为调用方传了越界档位就崩掉；同时把越界这件事暴露在返回值里
    也没有意义，所以这里直接用数据自身的取值范围兜住。
    """
    v = np.asarray(values)
    if v.size == 0:
        return int(declared)
    return max(int(declared), int(v.max()) + 1)


def conditional_dependence(features: np.ndarray, y: np.ndarray, child: str, parent: str) -> dict:
    """度量 ``I(child ; parent | Y)``：给定类别后仍然存在的依赖强度。

    如果该值接近 0，说明在类别已知时两者近似条件独立，这条边就没有必要；
    数值越大，说明朴素贝叶斯「类内条件独立」假设在这里被违反得越明显，
    用 ``parent`` 作为 ``child`` 的额外父节点越有价值。

    :return: ``{"cmi": 条件互信息(bit), "n": 样本数, "child":…, "parent":…}``
    """
    feats = np.asarray(features)
    y = np.asarray(y).ravel()
    if feats.ndim != 2 or feats.shape[1] != len(FEATURE_ORDER):
        raise ValueError(f"特征矩阵形状应为 (n, {len(FEATURE_ORDER)})，收到 {feats.shape}")
    ci = FEATURE_ORDER.index(child)
    pi = FEATURE_ORDER.index(parent)
    C = _observed_cardinality(feats[:, ci], feature_cardinalities()[child])
    P = _observed_cardinality(feats[:, pi], feature_cardinalities()[parent])
    classes = np.unique(y)

    cmi = 0.0
    n = float(y.size)
    for c in classes:
        sel = y == c
        x = feats[sel, pi]
        z = feats[sel, ci]
        nc = float(x.size)
        if nc == 0:
            continue
        joint = np.bincount(x * C + z, minlength=P * C).reshape(P, C).astype(np.float64) / nc
        px = joint.sum(axis=1, keepdims=True)
        pz = joint.sum(axis=0, keepdims=True)
        denom = px * pz
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(joint > 0, joint / np.where(denom > 0, denom, 1.0), 1.0)
            contrib = np.where(joint > 0, joint * np.log2(np.maximum(ratio, 1e-300)), 0.0)
        cmi += (nc / n) * float(contrib.sum())
    return {"child": child, "parent": parent, "cmi_bits": cmi, "n_samples": int(y.size)}


def mutual_information(features: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """每个离散特征与标签之间的互信息 ``I(F ; Y)``（bit）。"""
    feats = np.asarray(features)
    y = np.asarray(y).ravel()
    if feats.ndim != 2 or feats.shape[1] != len(FEATURE_ORDER):
        raise ValueError(f"特征矩阵形状应为 (n, {len(FEATURE_ORDER)})，收到 {feats.shape}")
    classes = np.unique(y)
    n = float(y.size)
    out: dict[str, float] = {}
    for j, name in enumerate(FEATURE_ORDER):
        C = _observed_cardinality(feats[:, j], feature_cardinalities()[name])
        joint = np.zeros((C, classes.size), dtype=np.float64)
        y_idx = np.searchsorted(classes, y)
        np.add.at(joint, (feats[:, j], y_idx), 1.0)
        joint /= n
        px = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        denom = px * py
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(joint > 0, joint / np.where(denom > 0, denom, 1.0), 1.0)
            mi = float(np.where(joint > 0, joint * np.log2(np.maximum(ratio, 1e-300)), 0.0).sum())
        out[name] = mi
    return out


# ----------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------

class BayesNetClassifier:
    """Small Bayesian Network Protocol v1 —— 课程评测程序将按此接口加载并调用你的模型。"""

    def __init__(self, alpha: float = 1.0):
        """
        :param alpha: 平滑系数。默认为 1.0，对应 Laplace smoothing。
        """
        if alpha is None:
            raise ValueError("alpha 不能为 None")
        alpha = float(alpha)
        if not np.isfinite(alpha):
            raise ValueError(f"alpha 必须是有限数，收到 {alpha!r}")
        if alpha < 0.0:
            raise ValueError(f"alpha 必须非负，收到 {alpha!r}")
        self.alpha = alpha

        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_: tuple[str, ...] = FEATURE_ORDER
        self.cardinalities_: dict[str, int] = feature_cardinalities()
        #: 每个特征节点的对数 CPT，形状 ``(n_classes * n_parent_configs, n_values)``
        self.log_cpt_: dict[str, np.ndarray] = {}
        self.parent_config_count_: dict[str, int] = {}

    # ---------------- 内部工具 ----------------

    def _alpha(self) -> float:
        return max(float(self.alpha), _ALPHA_FLOOR)

    def _validate(self) -> None:
        validate_structure()

    def _log_softmax(self, scores: np.ndarray) -> np.ndarray:
        mx = np.max(scores, axis=1, keepdims=True)
        shifted = scores - mx
        return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))

    # ---------------- 协议接口 ----------------

    def fit(self, X, y):
        """
        使用训练数据训练贝叶斯网络。

        :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
        :param y: shape 为 (n_samples,) 的数字标签，取值为 0–9。
        :return: 返回 self。
        """
        return self.fit_features(extract_features(X), y)

    def fit_features(self, F, y):
        """用**已经提取好**的离散特征矩阵估计 CPT。

        等价于 ``fit``，只是把特征提取拆出来：结构/平滑系数消融实验只改变 CPT，
        特征可以只算一次，因此本方法让 :mod:`experiments` 里的对比更快也更一致。
        """
        self._validate()
        F = np.asarray(F)
        if F.ndim != 2 or F.shape[1] != len(FEATURE_ORDER):
            raise ValueError(f"特征矩阵形状应为 (n, {len(FEATURE_ORDER)})，收到 {F.shape}")
        y = np.asarray(y).ravel()
        if y.shape[0] != F.shape[0]:
            raise ValueError(f"X 与 y 的样本数不一致：{F.shape[0]} vs {y.shape[0]}")

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = int(self.classes_.size)
        self.n_samples_seen_ = int(y.shape[0])
        alpha = self._alpha()

        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        self.class_log_prior_ = np.log(
            (counts + alpha) / (counts.sum() + alpha * n_classes)
        )

        idx_of = {name: j for j, name in enumerate(FEATURE_ORDER)}
        self.log_cpt_ = {}
        self.parent_config_count_ = {}

        for name in FEATURE_ORDER:
            values = F[:, idx_of[name]]
            n_values = self.cardinalities_[name]
            parents = FEATURE_PARENTS.get(name, ())
            if parents:
                pname = parents[0]
                p_val = F[:, idx_of[pname]]
                n_pcfg = self.cardinalities_[pname]
            else:
                p_val = np.zeros_like(values)
                n_pcfg = 1

            # 父配置索引：类别 × 特征父取值
            pcfg = y_idx * n_pcfg + p_val
            flat = pcfg * n_values + values
            cnt = np.bincount(flat, minlength=n_classes * n_pcfg * n_values)
            cnt = cnt.reshape(n_classes * n_pcfg, n_values).astype(np.float64)
            theta = (cnt + alpha) / (cnt.sum(axis=1, keepdims=True) + alpha * n_values)
            self.log_cpt_[name] = np.log(theta)
            self.parent_config_count_[name] = n_pcfg

        return self

    def log_joint(self, X) -> np.ndarray:
        """返回未归一化的对数联合概率 ``log P(y, F)``，shape ``(n_samples, n_classes)``。"""
        if not self.log_cpt_:
            raise RuntimeError("模型尚未 fit，请先调用 fit(X, y)")
        F = extract_features(X)
        return self.log_joint_from_features(F)

    def log_joint_from_features(self, F: np.ndarray) -> np.ndarray:
        """给定已提取的离散特征矩阵，计算对数联合概率（便于实验复用）。"""
        if self.classes_ is None or not self.log_cpt_:
            raise RuntimeError("模型尚未 fit，请先调用 fit(X, y)")
        F = np.asarray(F)
        if F.ndim != 2 or F.shape[1] != len(FEATURE_ORDER):
            raise ValueError(f"特征矩阵形状应为 (n, {len(FEATURE_ORDER)})，收到 {F.shape}")
        n = F.shape[0]
        n_classes = int(self.classes_.size)
        scores = np.repeat(self.class_log_prior_[None, :], n, axis=0)

        idx_of = {name: j for j, name in enumerate(FEATURE_ORDER)}
        class_axis = np.arange(n_classes, dtype=np.int64)[None, :]
        for name in FEATURE_ORDER:
            values = F[:, idx_of[name]]
            parents = FEATURE_PARENTS.get(name, ())
            if parents:
                p_val = F[:, idx_of[parents[0]]]
            else:
                p_val = np.zeros(n, dtype=np.int64)
            n_pcfg = self.parent_config_count_[name]
            # 每个 (样本, 类别) 对应一行 CPT
            rows = class_axis * n_pcfg + p_val[:, None]          # (n, n_classes)
            scores += self.log_cpt_[name][rows, values[:, None]]
        return scores

    def predict(self, X):
        """
        预测输入图像的数字类别。

        :param X: shape 为 (n_samples, 784) 的原始图像特征矩阵。
        :return: shape 为 (n_samples,) 的预测标签数组。
            dtype 与 ``fit`` 时传入的 ``y`` 一致（标签取值直接来自 ``np.unique(y)``）。
        """
        return self.predict_from_features(extract_features(X))

    def predict_from_features(self, F):
        """给定已提取的离散特征矩阵，返回预测标签。"""
        scores = self.log_joint_from_features(F)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        """返回归一化后验概率 ``P(y | F)``，shape ``(n_samples, n_classes)``，行和为 1。"""
        return np.exp(self._log_softmax(self.log_joint(X)))

    def predict_proba_from_features(self, F):
        """给定已提取的离散特征矩阵，返回归一化后验概率。"""
        return np.exp(self._log_softmax(self.log_joint_from_features(F)))

    def predict_log_proba(self, X):
        """返回归一化后验的对数，shape ``(n_samples, n_classes)``。"""
        return self._log_softmax(self.log_joint(X))

    # ---------------- 报告辅助 ----------------

    def describe(self) -> dict:
        """返回模型结构、超参数与 CPT 形状（用于实验记录与报告）。"""
        return {
            "model": "BayesNetClassifier",
            "alpha": self.alpha,
            "n_samples_seen_": self.n_samples_seen_,
            "classes_": None if self.classes_ is None else self.classes_.tolist(),
            "structure": structure_description(),
            "cpt_shapes": {k: list(v.shape) for k, v in self.log_cpt_.items()},
        }
