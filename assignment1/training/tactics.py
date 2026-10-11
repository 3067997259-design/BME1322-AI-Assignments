"""精确的一步胜/唯一必挡：只收缩搜索候选，不伪造访问或价值标签。"""
import time
import numpy as np
from ..gomoku_ai import opponent_of
from .encoding import legal_action_mask


class SearchDeadline(TimeoutError):
    pass


def check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise SearchDeadline('search budget exhausted')


_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _shifted(mask, sr, sc, n):
    """out[r, c] = mask[r+sr, c+sc]；越界为 False。"""
    out = np.zeros((n, n), dtype=bool)
    rows = n - abs(sr)
    cols = n - abs(sc)
    if rows <= 0 or cols <= 0:
        return out
    out[max(0, sr):max(0, sr) + rows, max(0, sc):max(0, sc) + cols] = \
        mask[max(0, -sr):max(0, -sr) + rows, max(0, -sc):max(0, -sc) + cols]
    return out


def winning_actions(board, player, n, k, *, deadline=None):
    """player 一步获胜的全部空点，索引 r*15+c，行主序。

    与「对每个空点做 check_win_after_placed」精确等价：落子只影响所在点，某空点
    获胜 ⇔ 存在一个含该点的 K 窗口，窗口内其余 K-1 点均为 player。逐方向、逐
    窗口内偏移用位移掩码 AND 完成，避免每个候选点做 Python 级四方向扫描。
    """
    check_deadline(deadline)
    grid = board if isinstance(board, np.ndarray) else np.asarray(board, dtype=np.int8)
    sub = grid[:n, :n]
    if np.count_nonzero(sub == player) < k - 1:
        return []
    mask = sub == player
    wins = np.zeros((n, n), dtype=bool)
    for dr, dc in _DIRECTIONS:
        for offset in range(k):
            ok = np.ones((n, n), dtype=bool)
            for step in range(k):
                if step == offset:
                    continue
                ok &= _shifted(mask, (step - offset) * dr, (step - offset) * dc, n)
                if not ok.any():
                    break
            wins |= ok
        check_deadline(deadline)
    wins &= sub == 0
    return [int(r * 15 + c) for r, c in np.argwhere(wins)]


def search_mask(board, player, n, k, *, deadline=None, enabled=True):
    legal=legal_action_mask(board,n)
    if not enabled:return legal,'none'
    wins=winning_actions(board,player,n,k,deadline=deadline)
    if wins:
        allowed=np.zeros_like(legal);allowed[wins]=True
        return allowed,'immediate_win'
    threats=winning_actions(board,opponent_of(player),n,k,deadline=deadline)
    if len(threats)==1:
        allowed=np.zeros_like(legal);allowed[threats[0]]=True
        return allowed,'forced_block'
    return legal,'none'
