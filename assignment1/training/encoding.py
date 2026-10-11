# -*- coding: utf-8 -*-
"""相对行棋方的状态编码、合法掩码与 D4 对称变换。

约定（TRAINING_IMPLEMENTATION_PLAN.md §3.1）：

- 第一版固定 15×15 padding 与 225 个动作，索引 ``r*15 + c``。
- 状态以**当前行棋方**为视角：通道 0/1 分别是己方/对方棋子。
- 通道 2 是有效区域掩码；通道 3/4 是 N/15、K/15，只在有效区域内非零。
- 落子掩码 = 有效且为空。
- 对称增强只在**实际 N×N 内**做 D4 变换，再放回 15×15；不能旋转 15×15 外框。

本模块只依赖 numpy。
"""
from __future__ import annotations

import numpy as np

from .config import MAX_BOARD

NUM_ACTIONS = MAX_BOARD * MAX_BOARD  # 225
EMPTY, BLACK, WHITE = 0, 1, 2
SYMMETRY_COUNT = 8
_LOAD_FACTOR = MAX_BOARD * MAX_BOARD


def action_index(r, c):
    if not (0 <= r < MAX_BOARD and 0 <= c < MAX_BOARD):
        raise ValueError(f"action out of range: ({r},{c})")
    return r * MAX_BOARD + c


def action_to_rc(idx):
    if not (0 <= idx < NUM_ACTIONS):
        raise ValueError(f"action index out of range: {idx}")
    return divmod(idx, MAX_BOARD)


def board_to_array(board, n):
    """把 N×N 的 list[list[int]] 规范为 int8 numpy，并校验取值。"""
    if n < 1 or n > MAX_BOARD:
        raise ValueError(f"invalid N: {n}")
    if len(board) != n or any(len(row) != n for row in board):
        raise ValueError("board shape mismatch")
    arr = np.asarray(board, dtype=np.int8)
    if arr.shape != (n, n):
        raise ValueError("board shape mismatch")
    if np.any((arr < 0) | (arr > 2)):
        raise ValueError("board contains invalid cell values")
    return arr


def validate_player(player):
    if player not in (BLACK, WHITE):
        raise ValueError(f"invalid player: {player!r}")
    return player


def legal_action_mask(board, n=None):
    """返回长度 225 的 bool 掩码：有效区域内且为空。"""
    if n is None:
        n = len(board)
    arr = np.zeros((MAX_BOARD, MAX_BOARD), dtype=bool)
    grid = board if isinstance(board, np.ndarray) else np.asarray(board, dtype=np.int8)
    arr[:n, :n] = grid[:n, :n] == EMPTY
    return arr.reshape(-1).copy()


def has_legal(mask):
    return bool(np.any(mask))


def masked_softmax(logits, mask):
    """在 mask 为真的位置做 softmax；mask 外概率为 0（纯 numpy，无 torch 依赖）。"""
    logits = np.asarray(logits, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != logits.shape:
        raise ValueError("logits/mask shape mismatch")
    if not np.any(mask):
        raise ValueError("cannot softmax with no legal actions")
    masked = np.where(mask, logits, -np.inf)
    m = np.max(masked)
    exp = np.where(mask, np.exp(masked - m), 0.0)
    total = exp.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("invalid softmax normalizer")
    return (exp / total).astype(np.float32)


def encode(board, player, n, k):
    """返回 shape (5, 15, 15) 的 float32 状态张量（行棋方视角）。"""
    validate_player(player)
    grid = board if isinstance(board, np.ndarray) else board_to_array(board, n)
    if len(grid) < n:
        raise ValueError("board shape mismatch")
    own = np.zeros((MAX_BOARD, MAX_BOARD), dtype=np.float32)
    opp = np.zeros((MAX_BOARD, MAX_BOARD), dtype=np.float32)
    valid = np.zeros((MAX_BOARD, MAX_BOARD), dtype=np.float32)
    nchan = np.zeros((MAX_BOARD, MAX_BOARD), dtype=np.float32)
    kchan = np.zeros((MAX_BOARD, MAX_BOARD), dtype=np.float32)
    sub = grid[:n, :n]
    own[:n, :n] = (sub == player)
    opp[:n, :n] = (sub == (WHITE if player == BLACK else BLACK))
    valid[:n, :n] = 1.0
    nchan[:n, :n] = n / MAX_BOARD
    kchan[:n, :n] = k / MAX_BOARD
    return np.stack([own, opp, valid, nchan, kchan], axis=0)


# -------------------------------------------------------------- D4 对称群

def transform_move(r, c, n, sym):
    if not 0 <= sym < SYMMETRY_COUNT:
        raise ValueError(f"invalid symmetry: {sym}")
    if sym == 0:
        return r, c
    if sym == 1:            # 顺时针 90°
        return c, n - 1 - r
    if sym == 2:            # 180°
        return n - 1 - r, n - 1 - c
    if sym == 3:            # 270°
        return n - 1 - c, r
    if sym == 4:            # 左右镜像
        return r, n - 1 - c
    if sym == 5:            # 上下镜像
        return n - 1 - r, c
    if sym == 6:            # 主对角转置
        return c, r
    return n - 1 - c, n - 1 - r  # 副对角转置


def inverse_symmetry(sym):
    if not 0 <= sym < SYMMETRY_COUNT:
        raise ValueError(f"invalid symmetry: {sym}")
    return {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}[sym]


def transform_board(board, n, sym):
    """在 N×N 内做变换，返回新的 (N, N) 数组（不改变外框）。"""
    grid = board if isinstance(board, np.ndarray) else board_to_array(board, n)
    out = np.zeros((n, n), dtype=grid.dtype)
    for r in range(n):
        for c in range(n):
            rr, cc = transform_move(r, c, n, sym)
            out[rr, cc] = grid[r, c]
    return out


def transform_mask(mask, n, sym):
    """把长度 225 的掩码/策略按同一次 D4 变换重排。"""
    flat = np.asarray(mask)
    if flat.shape != (NUM_ACTIONS,):
        raise ValueError("mask must have 225 entries")
    out = np.zeros(NUM_ACTIONS, dtype=flat.dtype)
    grid = flat.reshape(MAX_BOARD, MAX_BOARD)
    for r in range(n):
        for c in range(n):
            rr, cc = transform_move(r, c, n, sym)
            out[rr * MAX_BOARD + cc] = grid[r, c]
    return out


def transform_action(action, n, sym):
    r, c = action_to_rc(action)
    if r >= n or c >= n:
        raise ValueError(f"action {action} outside board {n}")
    rr, cc = transform_move(r, c, n, sym)
    return rr * MAX_BOARD + cc


def augment(state, pi, mask, action, n, sym):
    """对 (state, pi, mask, action) 同步施加 D4 变换。

    state 既可以是已编码的 (5,15,15) 张量，也可以是原始 (N,N) 棋盘。
    """
    if pi is None:
        new_pi = None
    else:
        new_pi = transform_mask(pi, n, sym)
    new_mask = transform_mask(mask, n, sym) if mask is not None else None
    new_action = transform_action(action, n, sym) if action is not None else None
    if isinstance(state, np.ndarray) and state.shape == (5, MAX_BOARD, MAX_BOARD):
        raise ValueError("augment expects an unencoded board, not an encoded tensor")
    if state is None:
        new_state = None
    else:
        new_state = transform_board(state, n, sym)
    return new_state, new_pi, new_mask, new_action


def board_from_result(winner, n):
    """构造一个已终局的小棋盘用于测试（返回 0/1/2 矩阵）。"""
    if winner not in (EMPTY, BLACK, WHITE):
        raise ValueError("invalid winner")
    return np.zeros((n, n), dtype=np.int8)
