"""BME1322 Assignment 2 —— 报告插图生成（仅依赖 Pillow）。

环境里没有 matplotlib，因此这里直接用 Pillow 画：混淆矩阵热力图、贝叶斯网络
结构图、误分类样例、以及若干指标对比图。所有图先按 ``ss`` 倍超采样绘制，
再用 LANCZOS 缩回目标尺寸，以获得平滑的文字与线条边缘。

中文字体优先使用 Microsoft YaHei，找不到时依次回退到 SimHei / SimSun / Arial。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["Canvas", "font", "heatmap", "bar_chart", "grouped_bar_chart", "line_chart",
           "image_grid", "dag_figure"]

_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\arial.ttf",
)
_font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """按字号取一个中文字体（带缓存与回退链）。"""
    key = (int(size), bool(bold))
    if key in _font_cache:
        return _font_cache[key]
    order = list(_FONT_CANDIDATES)
    if bold:
        order = [order[1]] + [p for p in order if p != order[1]]
    for path in order:
        if Path(path).is_file():
            try:
                f = ImageFont.truetype(path, int(size))
                _font_cache[key] = f
                return f
            except Exception:
                continue
    f = ImageFont.load_default()
    _font_cache[key] = f
    return f


class Canvas:
    """带超采样的绘图画布；所有对外坐标都是「逻辑像素」。"""

    def __init__(self, width: int, height: int, bg=(255, 255, 255), ss: int = 2):
        self.w, self.h, self.ss = int(width), int(height), int(ss)
        self.img = Image.new("RGB", (self.w * ss, self.h * ss), bg)
        self.d = ImageDraw.Draw(self.img)

    # ---- 基本图元（接受逻辑坐标）----
    def _s(self, v):
        return v * self.ss

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1):
        self.d.rectangle([self._s(x0), self._s(y0), self._s(x1), self._s(y1)],
                         fill=fill, outline=outline, width=int(width * self.ss))

    def line(self, pts, fill=(0, 0, 0), width=1):
        self.d.line([(self._s(x), self._s(y)) for x, y in pts], fill=fill,
                    width=max(1, int(width * self.ss)), joint="curve")

    def ellipse(self, x0, y0, x1, y1, fill=None, outline=None, width=1):
        self.d.ellipse([self._s(x0), self._s(y0), self._s(x1), self._s(y1)],
                       fill=fill, outline=outline, width=max(1, int(width * self.ss)))

    def arrow(self, x0, y0, x1, y1, fill=(60, 60, 60), width=1.4, head=6.0):
        """带箭头的直线。"""
        self.line([(x0, y0), (x1, y1)], fill=fill, width=width)
        ang = math.atan2(y1 - y0, x1 - x0)
        for sign in (+1, -1):
            a = ang + math.pi + sign * math.radians(22)
            self.line([(x1, y1), (x1 + head * math.cos(a), y1 + head * math.sin(a))],
                      fill=fill, width=width)

    def text(self, x, y, s, size=12, color=(0, 0, 0), bold=False, anchor="la"):
        self.d.text((self._s(x), self._s(y)), str(s), font=font(int(size * self.ss), bold),
                    fill=color, anchor=anchor)

    def text_size(self, s, size=12, bold=False) -> tuple[int, int]:
        f = font(int(size * self.ss), bold)
        box = self.d.textbbox((0, 0), str(s), font=f)
        return ((box[2] - box[0]) / self.ss, (box[3] - box[1]) / self.ss)

    def paste_image(self, im: Image.Image, x, y):
        """把一张 PIL 图贴到逻辑坐标 (x, y)。"""
        self.img.paste(im, (int(self._s(x)), int(self._s(y))))

    def save(self, path, quality: int = 95):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = self.img.resize((self.w, self.h), Image.LANCZOS)
        if path.suffix.lower() in (".jpg", ".jpeg"):
            out.save(path, quality=quality)
        else:
            out.save(path)
        return path


# ----------------------------------------------------------------------
# 图表
# ----------------------------------------------------------------------

def heatmap(matrix, row_labels, col_labels, title, path, *,
            cell: int = 46, left: int = 78, top: int = 86, right: int = 30, bottom: int = 66,
            fmt: str = "{v}", cmap=((255, 255, 255), (32, 78, 150)), title_size=16,
            label_size=12, show_diagonal: bool = True):
    """混淆矩阵热力图：单元格颜色越深表示样本越多，并在格内标注数值。"""
    m = np.asarray(matrix, dtype=np.float64)
    rows, cols = m.shape
    w = left + cols * cell + right
    h = top + rows * cell + bottom
    c = Canvas(w, h)
    c.text(w / 2, 16, title, size=title_size, bold=True, anchor="ma")

    mx = m.max() if m.max() > 0 else 1.0
    lo, hi = np.array(cmap[0], float), np.array(cmap[1], float)
    for i in range(rows):
        for j in range(cols):
            t = (m[i, j] / mx) ** 0.5            # 开方压缩，让中小数值也看得清
            if not show_diagonal and i == j:
                t = t * 0.35
            fill = tuple(int(round(lo[k] + (hi[k] - lo[k]) * t)) for k in range(3))
            x0, y0 = left + j * cell, top + i * cell
            c.rect(x0, y0, x0 + cell - 1, y0 + cell - 1, fill=fill)
            txt_color = (255, 255, 255) if t > 0.55 else (20, 20, 20)
            val = fmt.format(v=int(m[i, j]) if float(m[i, j]).is_integer() else m[i, j])
            c.text(x0 + cell / 2, y0 + cell / 2, val, size=label_size, color=txt_color, anchor="mm")

    for j, lab in enumerate(col_labels):
        c.text(left + j * cell + cell / 2, top - 20, lab, size=label_size, anchor="mm")
    for i, lab in enumerate(row_labels):
        c.text(left - 12, top + i * cell + cell / 2, lab, size=label_size, anchor="rm")
    c.text(left + cols * cell / 2, top + rows * cell + 24, "预测类别 →", size=label_size + 1, anchor="ma")
    c.text(16, top - 20, "真实类别 ↓", size=label_size + 1, anchor="la", color=(80, 80, 80))
    return c.save(path)


def bar_chart(values, labels, title, path, *, bar_w: int = 46, gap: int = 16,
              left: int = 70, top: int = 66, bottom: int = 132, height: int = 300,
              color=(70, 130, 200), value_fmt: str = "{:.4f}", title_size=16,
              label_size=12, y_min=None, rotate_labels: bool = False):
    """简单柱状图（本项目的分类指标都是「越大越好」）。

    ``rotate_labels=True`` 时把类别名**整体旋转 90°**（先画到小图再旋转），
    适合 ``nb_variant_cv`` 这种标签又长又多的图；否则过长的标签会互相压叠。
    """
    values = [float(v) for v in values]
    n = len(values)
    w = left + n * (bar_w + gap) + gap
    h = top + height + bottom
    c = Canvas(w, h)
    c.text(w / 2, 16, title, size=title_size, bold=True, anchor="ma")

    vmin = min(values) if y_min is None else y_min
    vmax = max(values)
    span = (vmax - vmin) or 1.0
    lo = vmin - span * 0.15
    hi = vmax + span * 0.15
    if min(values) >= 0.0:
        # 非负指标（准确率、互信息…）不该出现负刻度，下界钳到 0；
        # 上界保持留白，避免最高柱顶到画布边缘。
        lo = 0.0
        hi = max(hi, vmax * 1.02 if vmax > 0 else 1.0)

    def y_of(v):
        return top + height * (1 - (v - lo) / (hi - lo))

    c.line([(left - 8, top), (left - 8, top + height)], fill=(120, 120, 120), width=1)
    c.line([(left - 8, top + height), (w - gap, top + height)], fill=(120, 120, 120), width=1)
    for tick in np.linspace(lo, hi, 5):
        y = y_of(tick)
        c.line([(left - 12, y), (left - 8, y)], fill=(150, 150, 150), width=1)
        c.text(left - 16, y, f"{tick:.3f}", size=label_size - 2, anchor="rm")

    for i, (v, lab) in enumerate(zip(values, labels)):
        x0 = left + gap + i * (bar_w + gap)
        y0 = y_of(v)
        c.rect(x0, y0, x0 + bar_w, top + height, fill=color, outline=(40, 80, 130), width=1)
        c.text(x0 + bar_w / 2, y0 - 6, value_fmt.format(v), size=label_size - 2, anchor="mb")
        if rotate_labels:
            _rotated_label(c, x0 + bar_w / 2, top + height + 10, str(lab), label_size)
        else:
            c.text(x0 + bar_w / 2, top + height + 12, lab, size=label_size, anchor="ma")
    return c.save(path)


def _rotated_label(canvas: "Canvas", cx: float, top_y: float, text: str, size: int,
                   color=(20, 20, 20), pad: int = 3):
    """把标签整体旋转 90° 后贴到画布上（水平居中于 ``cx``，上边缘为 ``top_y``）。

    逐字竖排虽然简单，但长标签读起来很费劲；这里先在临时画布上正常排版，
    再用 ``rotate(expand=True)`` 转过来。
    """
    ss = canvas.ss
    probe = Canvas(1, 1, ss=ss)
    tw, th = probe.text_size(text, size=size)          # 逻辑像素
    tmp = Canvas(int(tw) + 2 * pad, int(th) + 2 * pad, ss=ss)
    tmp.text(pad, pad, text, size=size, color=color)
    rotated = tmp.img.rotate(90, expand=True)
    canvas.img.paste(rotated, (int(round(cx * ss - rotated.size[0] / 2)),
                               int(round(top_y * ss))))


def grouped_bar_chart(groups, series, title, path, *, group_w: int = 120, bar_w: int = 30,
                      left: int = 74, top: int = 62, bottom: int = 74, height: int = 300,
                      title_size=16, label_size=12, y_fmt: str = "{:.3f}", y_min=None,
                      legend: bool = True):
    """分组柱状图。``series`` 为 ``[(name, [values], color), ...]``，长度与 ``groups`` 一致。"""
    n_groups = len(groups)
    n_series = len(series)
    width = left + n_groups * group_w + 160
    c = Canvas(width, height + top + bottom)
    c.text((left + n_groups * group_w / 2), 16, title, size=title_size, bold=True, anchor="ma")

    all_vals = [v for _, vals, _ in series for v in vals]
    vmin = min(all_vals) if y_min is None else y_min
    vmax = max(all_vals)
    span = (vmax - vmin) or 1.0
    lo, hi = vmin - span * 0.18, vmax + span * 0.18
    if min(all_vals) >= 0.0:
        # 与 bar_chart 保持一致：非负指标从 0 起画，柱子高度比例才诚实
        lo = 0.0
        hi = max(hi, vmax * 1.02 if vmax > 0 else 1.0)

    def Y(v):
        return top + height * (1 - (v - lo) / (hi - lo))

    c.line([(left - 8, top), (left - 8, top + height)], fill=(120, 120, 120), width=1)
    c.line([(left - 8, top + height), (left + n_groups * group_w, top + height)],
           fill=(120, 120, 120), width=1)
    for tick in np.linspace(lo, hi, 5):
        y = Y(tick)
        c.line([(left - 12, y), (left + n_groups * group_w, y)], fill=(235, 235, 235), width=1)
        c.text(left - 16, y, f"{tick:.2f}", size=label_size - 2, anchor="rm")

    for g in range(n_groups):
        gx = left + g * group_w
        for si, (_, vals, color) in enumerate(series):
            x0 = gx + (group_w - n_series * bar_w) / 2 + si * bar_w
            y0 = Y(vals[g])
            c.rect(x0, y0, x0 + bar_w - 2, top + height, fill=color, outline=(50, 50, 50), width=1)
            c.text(x0 + (bar_w - 2) / 2, y0 - 5, y_fmt.format(vals[g]), size=label_size - 3,
                   anchor="mb")
        c.text(gx + group_w / 2, top + height + 12, groups[g], size=label_size, anchor="ma")

    if legend:
        for si, (name, _, color) in enumerate(series):
            ly = top + 4 + si * 22
            c.rect(left + n_groups * group_w + 22, ly, left + n_groups * group_w + 44, ly + 14,
                   fill=color, outline=(50, 50, 50), width=1)
            c.text(left + n_groups * group_w + 52, ly + 1, name, size=label_size, anchor="la")
    return c.save(path)


def line_chart(series, title, path, *, x_values=None, xlabel="", ylabel="",
               left: int = 122, top: int = 62, bottom: int = 84, right: int = 220,
               height: int = 300, width: int = 760, title_size=16, label_size=12,
               log_x: bool = False):
    """折线图。``series`` 为 ``[(name, xs, ys, color), ...]``。

    ``left`` 默认留得较宽以容纳纵向的 y 轴标题；x 轴刻度超过 5 个时改为逐字竖排，
    避免标签互相压叠。
    """
    c = Canvas(width, height + top + bottom)
    c.text((left + (width - right)) / 2, 16, title, size=title_size, bold=True, anchor="ma")
    plot_w = width - left - right

    all_x = [x for _, xs, _, _ in series for x in xs]
    all_y = [y for _, _, ys, _ in series for y in ys]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if xmin == xmax:
        xmax = xmin + 1
    pad = (ymax - ymin) * 0.15 or 0.005
    ylo, yhi = ymin - pad, ymax + pad

    def X(v):
        if log_x:
            t = (math.log10(v) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin))
        else:
            t = (v - xmin) / (xmax - xmin)
        return left + t * plot_w

    def Y(v):
        return top + height * (1 - (v - ylo) / (yhi - ylo))

    c.line([(left, top), (left, top + height)], fill=(120, 120, 120), width=1)
    c.line([(left, top + height), (left + plot_w, top + height)], fill=(120, 120, 120), width=1)
    for tick in np.linspace(ylo, yhi, 6):
        y = Y(tick)
        c.line([(left, y), (left + plot_w, y)], fill=(233, 233, 233), width=1)
        c.text(left - 10, y, f"{tick:.4f}", size=label_size - 2, anchor="rm")

    ticks_x = sorted(set(all_x))
    tick_labels = [f"{v:g}" for v in ticks_x]
    # 横向放得下就用横向标签；估算宽度超过绘图区宽度的 85% 时才逐字竖排。
    est_char = (label_size - 2) * 0.62
    est_total = len(tick_labels) * (max(len(s) for s in tick_labels) * est_char + est_char * 2)
    vertical = est_total > plot_w * 0.85 and len(tick_labels) > 1
    for v, label in zip(ticks_x, tick_labels):
        if vertical:
            for k, ch in enumerate(label):
                c.text(X(v), top + height + 8 + k * (label_size - 1), ch,
                       size=label_size - 2, anchor="ma")
        else:
            c.text(X(v), top + height + 10, label, size=label_size - 2, anchor="ma")
    xlabel_y = (top + height + max(len(s) for s in tick_labels) * (label_size - 1) + 22
                if vertical else top + height + 34)
    c.text(left + plot_w / 2, xlabel_y, xlabel, size=label_size + 1, anchor="ma")
    c.text(left - 62, top + height / 2, ylabel, size=label_size + 1, anchor="mm")

    for name, xs, ys, color in series:
        pts = sorted(zip(xs, ys))
        if len(pts) > 1:
            c.line([(X(a), Y(b)) for a, b in pts], fill=color, width=2)
        for a, b in pts:
            c.ellipse(X(a) - 3, Y(b) - 3, X(a) + 3, Y(b) + 3, fill=color, outline=(255, 255, 255))
    for k, (name, _, _, color) in enumerate(series):
        ly = top + 6 + k * 22
        c.line([(left + plot_w + 22, ly + 6), (left + plot_w + 46, ly + 6)], fill=color, width=3)
        c.text(left + plot_w + 52, ly, name, size=label_size, anchor="la")
    return c.save(path)


def image_grid(images, titles, path, *, cols: int = 4, cell: int = 118, pad: int = 14,
               title: str = "", title_size=16, label_size=11, sub_titles=None,
               upscale: int = 4):
    """MNIST 灰度图网格。``images`` 为 ``(28,28)`` 的 0–255 数组序列。"""
    n = len(images)
    rows = (n + cols - 1) // cols
    top = 62 if title else 20
    w = pad + cols * (cell + pad)
    h = top + rows * (cell + pad + 16) + pad
    c = Canvas(w, h)
    if title:
        c.text(w / 2, 16, title, size=title_size, bold=True, anchor="ma")

    for i, (im, t) in enumerate(zip(images, titles)):
        r, col = divmod(i, cols)
        x0 = pad + col * (cell + pad)
        y0 = top + r * (cell + pad + 16)
        arr = np.asarray(im, dtype=np.uint8).reshape(28, 28)
        pil = Image.fromarray(255 - arr, mode="L").resize(
            (cell * upscale, cell * upscale), Image.NEAREST)
        pil = pil.resize((cell, cell), Image.LANCZOS).convert("RGB")
        c.paste_image(pil, x0, y0)
        c.rect(x0, y0, x0 + cell, y0 + cell, outline=(120, 120, 120), width=1)
        c.text(x0 + cell / 2, y0 + cell + 4, t, size=label_size, anchor="ma")
        if sub_titles:
            c.text(x0 + cell / 2, y0 + cell + 20, sub_titles[i], size=label_size - 1,
                   anchor="ma", color=(110, 110, 110))
    return c.save(path)


def dag_figure(structure, path, *, node_w: int = 150, node_h: int = 46,
               h_gap: int = 40, v_gap: int = 84, margin: int = 46,
               title: str = "", title_size=17, label_size=12, notes=None):
    """画贝叶斯网络结构图。

    ``structure`` 取自 :func:`bayes_net.structure_description`。布局按拓扑层级
    分列：``Y`` 在左上，特征节点按「最长父链」分层，因此所有箭头都指向右侧，
    不会出现交叉回头线。

    类别节点到每个特征的边用浅灰细线表示（数量多，避免压过主结构），
    特征之间的边用橙色粗线强调。
    """
    features = list(structure["feature_nodes"])
    parents = {k: list(v) for k, v in structure["feature_parents"].items()}
    cards = structure.get("cardinalities", {})

    # 最长父链分层
    level: dict[str, int] = {}
    for name in features:                      # FEATURE_ORDER 已是拓扑序
        level[name] = 1 + max((level[p] for p in parents.get(name, [])), default=-1)
    layers: dict[int, list[str]] = {}
    for name in features:
        layers.setdefault(level[name], []).append(name)

    n_cols = len(layers)
    max_rows = max(len(v) for v in layers.values())
    y_w = int(node_w * 0.92)
    x_base = margin + y_w + 54                      # 给左侧的 Y 节点单独留一列
    width = x_base + n_cols * (node_w + h_gap) - h_gap + margin
    top = 74 if title else margin
    height = top + max_rows * (node_h + v_gap) + 118
    c = Canvas(width, height)

    if title:
        c.text(width / 2, 18, title, size=title_size, bold=True, anchor="ma")

    pos: dict[str, tuple[float, float]] = {}
    for lv, names in layers.items():
        x = x_base + lv * (node_w + h_gap)
        for r, name in enumerate(names):
            pos[name] = (x, top + r * (node_h + v_gap))

    # Y 节点：单独一列，纵向居中
    span_center = top + (max_rows - 1) * (node_h + v_gap) / 2 + node_h / 2
    pos[structure["class_node"]] = (margin, span_center - node_h / 2)

    def center(name):
        x, y = pos[name]
        return x + node_w / 2, y + node_h / 2

    # ---- 边 ----
    yc = structure["class_node"]
    for f in features:                       # Y -> 特征：浅灰
        x0, y0 = pos[yc][0] + y_w, pos[yc][1] + node_h / 2
        x1, y1 = pos[f][0], pos[f][1] + node_h / 2
        c.line([(x0, y0), (x1 - 6, y1)], fill=(196, 202, 210), width=1.2)
    for f, ps in parents.items():            # 特征 -> 特征：橙色
        for p in ps:
            x0, y0 = pos[p][0] + node_w, pos[p][1] + node_h / 2
            x1, y1 = pos[f][0], pos[f][1] + node_h / 2
            c.arrow(x0 + 2, y0, x1 - 8, y1, fill=(214, 108, 30), width=2.0, head=7)

    # ---- 节点 ----
    for name in features:
        x, y = pos[name]
        c.rect(x, y, x + node_w, y + node_h, fill=(238, 245, 252),
               outline=(90, 130, 180), width=1.4)
        c.text(x + node_w / 2, y + 13, name, size=label_size + 1, bold=True, anchor="mm")
        card = cards.get(name)
        c.text(x + node_w / 2, y + 32, f"取值数 {card}" if card else "", size=label_size - 2,
               anchor="mm", color=(90, 90, 90))
    x, y = pos[yc]
    c.rect(x, y, x + y_w, y + node_h, fill=(255, 244, 214),
           outline=(190, 140, 30), width=1.6)
    c.text(x + y_w / 2, y + 16, f"{yc}：数字类别", size=label_size + 1, bold=True, anchor="mm")
    c.text(x + y_w / 2, y + 34, "0–9（根节点）", size=label_size - 2, anchor="mm",
           color=(120, 90, 20))

    # ---- 图例与说明 ----
    ly = height - 96
    c.line([(margin, ly), (margin + 30, ly)], fill=(196, 202, 210), width=1.4)
    c.text(margin + 38, ly - 7, f"{yc} → 每个特征节点（共 {len(features)} 条，条件概率 P(F|Y)）",
           size=label_size - 1, anchor="la")
    ly += 22
    c.arrow(margin, ly, margin + 30, ly, fill=(214, 108, 30), width=2.0, head=7)
    n_pair = structure["n_feature_to_feature_edges"]
    c.text(margin + 38, ly - 7, f"特征之间的依赖边（共 {n_pair} 条，本作业要求 ≥ 2 条）",
           size=label_size - 1, anchor="la")
    if notes:
        ly += 26
        for note in notes:
            c.text(margin, ly, note, size=label_size - 1, anchor="la", color=(90, 90, 90))
            ly += 18
    return c.save(path)
