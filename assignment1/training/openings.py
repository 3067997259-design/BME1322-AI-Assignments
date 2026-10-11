"""Versioned train/development prefixes, partitioned by the entire D4 family.

Up to four alternating legal moves cannot finish a K>=3 game. Development
openings are reusable validation, never a final held-out playing-strength test.
"""
import hashlib
import numpy as np
from .encoding import transform_move


def family_key(moves, n, k):
    canonical = min(tuple(transform_move(r, c, n, sym) for r, c in moves)
                    for sym in range(8))
    return hashlib.sha256(repr((n, k, canonical)).encode()).hexdigest()


def is_development(moves, n, k):
    # Keep the empty-board training example, as in the frozen BC dataset.
    return bool(moves) and int(family_key(moves, n, k)[:8], 16) % 5 == 0


def draw_training_prefix(n, k, rng, blocked_families=()):
    for _ in range(10000):
        length = int(rng.choice([0, 1, 2, 4]))
        cells = rng.choice(n*n, size=length, replace=False)
        moves = tuple((int(a//n), int(a % n)) for a in cells)
        key = family_key(moves, n, k)
        if not is_development(moves, n, k) and key not in blocked_families:
            return moves, key
    raise RuntimeError('cannot draw training prefix outside validation families')


def _nearby_empty(n, cell, occupied, radius):
    """cell 周围（切比雪夫半径 radius，含自身）内的空点。"""
    r0, c0 = cell
    return [(r, c) for r in range(max(0, r0 - radius), min(n, r0 + radius + 1))
            for c in range(max(0, c0 - radius), min(n, c0 + radius + 1))
            if (r, c) not in occupied]


def draw_balanced_prefix(n, k, rng, blocked_families=()):
    """抽一个 2 或 4 手的平衡开局前缀（黑先、双方手数相同）。

    自由规则五子棋先手优势极大：**空盘开局**的自我对弈会退化成"黑方碾压"（pilot-07 实测
    黑胜 81.8%），价值目标因此主要由颜色而非局面质量决定，执白能力被系统性欠训练
    （对 B1 执白 8 胜 49 负）。这里让白方紧贴黑方落子回应，压低先手优势，同时保持
    development/heldout 家族隔离。4 手以内不可能连成 K>=3，所以前缀天然终局安全。
    """
    span = max(1, n // 5)
    center = n // 2
    lo, hi = max(0, center - span), min(n, center + span + 1)
    for _ in range(10000):
        occupied = set()
        br, bc = int(rng.integers(lo, hi)), int(rng.integers(lo, hi))
        occupied.add((br, bc))
        reply = _nearby_empty(n, (br, bc), occupied, 2)
        if not reply:
            continue
        wr, wc = reply[int(rng.integers(len(reply)))]
        occupied.add((wr, wc))
        moves = [(br, bc), (wr, wc)]
        if float(rng.random()) < 0.5:
            second = _nearby_empty(n, (br, bc), occupied, 3)
            if second:
                br2, bc2 = second[int(rng.integers(len(second)))]
                occupied.add((br2, bc2))
                reply2 = _nearby_empty(n, (br2, bc2), occupied, 2)
                if reply2:
                    wr2, wc2 = reply2[int(rng.integers(len(reply2)))]
                    occupied.add((wr2, wc2))
                    moves.extend([(br2, bc2), (wr2, wc2)])
        prefix = tuple(moves)
        key = family_key(prefix, n, k)
        if not is_development(prefix, n, k) and key not in blocked_families:
            return prefix, key
    raise RuntimeError('cannot draw balanced training prefix outside validation families')


def development_prefixes(n, k, count, seed):
    rng = np.random.default_rng(seed)
    seen = set(); out = []
    for _ in range(max(10000, count * 1000)):
        length = int(rng.choice([1, 2, 4]))
        cells = rng.choice(n*n, size=length, replace=False)
        moves = tuple((int(a//n), int(a % n)) for a in cells)
        key = family_key(moves, n, k)
        if key not in seen and is_development(moves, n, k):
            seen.add(key); out.append(moves)
            if len(out) == count:
                return out
    raise RuntimeError('insufficient distinct development prefixes')
