# -*- coding: utf-8 -*-
"""gomoku_game.py — Assignment 1 的对局控制器（无界面、可复用）。

职责按 PLAN.md §3.1/§4：**复用 `gomoku_ai.py` 中的规则函数**（依赖方向有意如此，
不在此另写胜负判定），维护排序、合法性、终局与结束原因；AI 只提出落子，
控制器校验后才应用。GUI 与 `experiments/run_matches.py` 都复用本控制器。

区分结束原因（§4.4）：连线胜 / 满盘和棋 / AI 超时 / AI 异常 / AI 非法落子 /
用户主动停止（停止不计成和棋或任何一方失败）。

注意：超时/异常/非法的判定与「惩罚为负」由**调用层**（GUI 的 worker 进程、
实验脚本、官方 arena）负责；本控制器只维护状态机与规则正确性。
"""

from copy import deepcopy

from .gomoku_ai import (
    EMPTY, BLACK, WHITE,
    legal_moves, check_win_after_placed, winning_moves, opponent_of as _opponent_of,
)

# 结束原因常量（终局类别；详见 end_reason 文本）
REASON_WIN = "win"                    # 正常连线胜
REASON_BOARD_FULL = "board_full"      # 满盘无胜者（和棋）
REASON_TIMEOUT = "timeout"            # AI 超时（由调用层上报）
REASON_EXCEPTION = "exception"        # AI 抛异常（由调用层上报）
REASON_ILLEGAL = "illegal_move"       # AI/玩家非法落子（由调用层上报）
REASON_STOPPED = "stopped"            # 用户主动停止（非胜非和）

TERMINAL_REASONS = frozenset(
    {REASON_WIN, REASON_BOARD_FULL, REASON_TIMEOUT, REASON_EXCEPTION,
     REASON_ILLEGAL, REASON_STOPPED})


def opponent_of(player):
    """同 gomoku_ai.opponent_of 的语义；控制器复用之，不另写规则。"""
    return _opponent_of(player)


class GameError(RuntimeError):
    """对局控制器的非法操作/状态违约。

    继承 RuntimeError：`gomoku_ai` 在「满盘/已有胜者仍被请求走子」等不合约输入下
    抛 RuntimeError（保持 gomoku_ai 独立加载、不依赖本控制器）；控制器把同类违约
    表述为语义更明确的 GameError。裁判侧的故障分类（超时/异常/非法）由调用层上报。"""



class GameState:
    """一盘对局的完整可变状态。

    - `board[r][c]`：EMPTY/BLACK/WHITE，N×N，坐标从 0 起。
    - `current_player`：当前应落子方；终局后为 None。
    - `last_move_by`：dict[player] -> (r, c) 或 None（开局首方为 None）。
    - `moves`：已下步数。
    - `winner`：EMPTY（未决/和）/ BLACK / WHITE；和棋时仍为 EMPTY 且 end_reason=BOARD_FULL。
    - `end_reason`：REASON_* 之一；未终局为 None。
    """

    def __init__(self, board_size, win_length):
        n, k = _validate_config(board_size, win_length)
        self.board_size = n
        self.win_length = k
        self.board = [[EMPTY] * n for _ in range(n)]
        self.current_player = BLACK      # 黑先行（§2）
        self.last_move_by = {BLACK: None, WHITE: None}
        self.moves = 0
        self.history = []
        self.winner = EMPTY
        self.end_reason = None           # 终局类别
        self.end_detail = ""             # 可读的原因文本

    # ---- 状态查询 ----
    @property
    def game_over(self):
        return self.end_reason is not None

    def legal(self):
        """当前未终局时的全部空位。"""
        return legal_moves(self.board)

    def is_legal_move(self, player, move):
        """对给定玩家校验落子合法性（§4.2）：未终局、轮到该玩家、坐标为
        两个非 bool 的 int、界内、目标为第三方空位。"""
        if self.game_over or player != self.current_player:
            return False
        if not isinstance(move, (tuple, list)) or len(move) != 2:
            return False
        r, c = move
        if isinstance(r, bool) or isinstance(c, bool) \
                or not isinstance(r, int) or not isinstance(c, int):
            return False
        n = self.board_size
        return 0 <= r < n and 0 <= c < n and self.board[r][c] == EMPTY

    # ---- 落子 ----
    def place(self, player, move, *, elapsed_s=None, search_info=None):
        """为指定玩家落子并推进轮次；终局或被论道/非法会抛 GameError。

        返回 True 表示本手形成连线并终局（胜）；否则 False。
        判胜优先于满盘和棋；最后一个空位形成连线必须判胜（§4.3）。
        """
        if self.game_over:
            raise GameError("game already over; refusing further moves")
        if player != self.current_player:
            raise GameError(f"not player {player}'s turn")
        if not self.is_legal_move(player, move):
            raise GameError(f"illegal move: {move!r}")
        r, c = move
        self.board[r][c] = player
        self.last_move_by[player] = (r, c)
        self.moves += 1
        self.history.append({"move_no": self.moves, "player": player,
                             "move": [r, c], "elapsed_s": elapsed_s,
                             "search_info": deepcopy(search_info)})

        if check_win_after_placed(self.board, r, c, player, self.win_length):
            self.winner = player
            self.end_reason = REASON_WIN
            self.end_detail = f"{self.win_length}-in-a-row"
            self.current_player = None
            return True
        if self._board_full():
            self.winner = EMPTY
            self.end_reason = REASON_BOARD_FULL
            self.end_detail = "board full (draw)"
            self.current_player = None
            return False
        self.current_player = _opponent_of(player)
        return False

    def force_end(self, end_reason, winner=EMPTY, detail=""):
        """由调用层上报告式终局（timeout/exception/illegal/stopped）。

        stopped 不计任何一方胜负（winner=EMPTY 且 reason=REASON_STOPPED）。
        对已结束的局再次上报会被忽略（终局后拒绝继续落子/改判）。"""
        if end_reason not in TERMINAL_REASONS:
            raise ValueError(f"unknown end_reason: {end_reason!r}")
        if self.game_over:
            return
        if end_reason == REASON_WIN:  # 胜利应由 place() 产生，不从此路径设
            raise ValueError("use place() to register a line win")
        self.end_reason = end_reason
        self.winner = winner if end_reason != REASON_STOPPED else EMPTY
        self.end_detail = detail
        self.current_player = None

    # ---- 工具 ----
    def board_copy(self):
        """棋盘深拷贝副本（喂 AI 时给副本，避免共享可变状态）。"""
        return [row[:] for row in self.board]

    def _board_full(self):
        return not legal_moves(self.board)

    # ---- 序列化（实验记录用，可选） ----
    def snapshot(self):
        return {
            "board_size": self.board_size,
            "win_length": self.win_length,
            "board": self.board_copy(),
            "current_player": self.current_player,
            "last_move_by": dict(self.last_move_by),
            "moves": self.moves,
            "winner": self.winner,
            "end_reason": self.end_reason,
            "end_detail": self.end_detail,
        }


def _validate_config(board_size, win_length):
    """§4.1：校验整数 N/K、3 ≤ K ≤ N。返回 (n, k)。"""
    if isinstance(board_size, bool) or not isinstance(board_size, int):
        raise ValueError("board_size must be int")
    if isinstance(win_length, bool) or not isinstance(win_length, int):
        raise ValueError("win_length must be int")
    n, k = board_size, win_length
    if n < 3:
        raise ValueError("board_size must be >= 3")
    if not (3 <= k <= n):
        raise ValueError("require 3 <= win_length <= board_size")
    return n, k
