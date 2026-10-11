# -*- coding: utf-8 -*-
"""gomoku_ai.py — Assignment 1 基础版 AI：协议面 + 一步战术 + 规则函数（P1）。

这个文件按官方裁判 `vendor/arena.py` 的加载方式设计为**可脱离当前工作目录
独立加载**：仅 import 标准库，不 import 任何同目录模块，import 时不启动游戏、
进程或窗口（见 PLAN.md §3.1、§2）。

要点：
- 对外协议是类 `GomokuAI`（`player_id, board_size, win_length`）与
  `get_move(board, last_opponent_move, time_limit) -> (row: int, col: int)`。
- 同时定义题面/计划要求的小型规则函数 `legal_moves` / `is_winning_move` /
  `winning_moves`，作为单文件评测的自包含副本；这些纯逻辑在 `gomoku_utils.py`
  中同样是唯一实现，两者刻意保持同步（见 §3.1）。
- 本阶段实现到「一步战术 + 排序兜底」，完整 Alpha-Beta 搜索在 P2 接入（见 §5）。
  决策顺序固定为 §5.1：校验输入并立刻保留合法兜底 → 一步胜点直接取胜 →
  对方唯一胜点必须封堵 → 非强制局面排序兜底（空盘取靠中心）。
"""

import time

EMPTY, BLACK, WHITE = 0, 1, 2
# 横、竖、主对角线、副对角线
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# 分值域（§5.4）：终局明显高于启发式上界；非终局夹到 [-10_000, 10_000]。
WIN_SCORE = 1_000_000
MAX_EVAL = 10_000


class SearchTimeout(Exception):
    """内部搜索截止统一退出的专用异常；make/unmake 在 finally 中保障棋盘恢复。"""

# 基础版 AI 的唯一实现标识。自我对战实验用「NAME + 实例 A/B + 棋色」作键，
# 不能只按显示名汇总（官方裁判对同名列会碰撞）；见 PLAN.md §8.4。
NAME = "基础搜索AI(P2-AlphaBeta)"


# ---------------------------------------------------------------- 规则函数
# 以下纯规则逻辑与 gomoku_utils.py 保持同步，这是有意为之的重复：
# gomoku_ai.py 必须能独立加载，不能依赖同目录模块（§3.1）。

def _opponent_of(player):
    if player == BLACK:
        return WHITE
    if player == WHITE:
        return BLACK
    raise ValueError(f"invalid player: {player!r}")


# 公共别名：依赖方向是 gomoku_game / GUI / experiments 复用 gomoku_ai 的规则
# 函数（§3.1），公开接口不应含下划线前缀。
def opponent_of(player):
    """返回对手颜色：BLACK↔WHITE；其余抛 ValueError。"""
    return _opponent_of(player)


def _line_run_length(board, r, c, player):
    """经过 (r, c)、任意方向可达的最长同色连续子数（含自身）。"""
    n = len(board)
    best = 1
    for dr, dc in DIRECTIONS:
        count = 1
        for sign in (1, -1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                count += 1
                rr += sign * dr
                cc += sign * dc
        if count > best:
            best = count
    return best


def is_winning_move(board, r, c, player, k):
    """player 在 (r, c) 落子后是否立即形成 K 连及以上（含长连）。"""
    n = len(board)
    if not (0 <= r < n and 0 <= c < n) or board[r][c] != EMPTY:
        return False
    board[r][c] = player
    try:
        return _line_run_length(board, r, c, player) >= k
    finally:
        board[r][c] = EMPTY


def winning_moves(board, player, k):
    """player 的全部一步胜点（字典序）。覆盖全盘，不受候选数量上限过滤，
    同一空位只算一个胜点（§5.2）。"""
    n = len(board)
    return [(r, c) for r in range(n) for c in range(n)
            if board[r][c] == EMPTY and is_winning_move(board, r, c, player, k)]


def check_win_after_placed(board, r, c, player, k):
    """player 已在 (r, c) 落定后，是否经四点方向文云的 K 连及以上。
    这是裁判/控制器在“子已落定”后调用的查询；与 is_winning_move 语义不同——
    后者要求 (r,c) 为 EMPTY 并先虚拟落子再判定。"""
    return _line_run_length(board, r, c, player) >= k


def legal_moves(board):
    """全部空位坐标（字典序）。轮到谁、是否开局、是否终局由对局控制器判定。"""
    n = len(board)
    return [(r, c) for r in range(n) for c in range(n) if board[r][c] == EMPTY]


# ---------------------------------------------------------------- 校验与兜底

def _to_board_grid(board):
    """把传入棋盘规范为 int 的二维列表副本。AI 只在私有副本上工作，绝不修改入参。"""
    return [[int(cell) for cell in row] for row in board]


def _is_valid_move_shape(board, move):
    """校验 (row, col)：两个非 bool 的 Python int、在界内、目标为空（§4.2）。
    规则引擎不判断「轮到谁」——那是控制器的职责。"""
    if not isinstance(move, (tuple, list)) or len(move) != 2:
        return False
    r, c = move
    if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int) \
            or not isinstance(c, int):
        return False
    n = len(board)
    return 0 <= r < n and 0 <= c < n and board[r][c] == EMPTY


def _is_bool(v):
    return isinstance(v, bool)


def _chebyshev(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


# ---------------------------------------------------------------- AI 主体

class GomokuAI:
    """基础版 AI。每个对局用独立实例（裁判/控制器每局重新创建），NAME 是唯一实现标识。"""

    # 决策在软截止前完成；soft 上限 = 时限 × 该比例，给返回与裁判调度留余量。
    # 不把 5 秒写死：一切按传入的 time_limit 走（§5.5）。
    SOFT_FRACTION = 0.90
    # 邻域候选 Chebyshev 半径与非强制兜底上限（速度向的起始参数，可调，见 §5.2）。
    NEAR_RADIUS = 2
    MAX_FALLBACK_CANDIDATES = 16
    # 候选/根节点数量上限（§5.2；速度/战术折中可调）
    ROOT_CANDIDATE_CAP = 16
    INNER_CANDIDATE_CAP = 10
    NAME = NAME

    def __init__(self, player_id, board_size, win_length):
        self.player_id = int(player_id)
        self.board_size = int(board_size)
        self.win_length = int(win_length)
        # 每局的诊断信息，由 GUI/实验按需读取；不影响标准返回值（§5.5）。
        self.last_search_info = None
        self._opponent = _opponent_of(self.player_id)
        # 下一局搜索的访问节点 / 剪枝计数（_iterative_deepening 重置后更新）。
        self._nodes = 0
        self._prunes = 0
        self._root_depth = 1

    # -- 非强制局面的排序兜底 --
    def _ordered_fallback(self, grid, moves):
        """给候选空位排序（进攻潜力、防守威胁、靠中心；分数相同按坐标定序），
        使空盘取靠中心、且同局面同结果以便复现。"""
        n = self.board_size
        k = self.win_length
        center2 = n - 1  # 中心坐标的 2 倍（避免浮点）

        def score(mv):
            r, c = mv
            # 进攻：我方在该点的成段潜力
            off = self._potential(grid, r, c, self.player_id)
            # 防守：对方在同一点的成段潜力（越高越要堵）
            dfn = self._potential(grid, r, c, self._opponent)
            near_center = -(_chebyshev((r, c), (center2 / 2.0, center2 / 2.0)))
            return (off, dfn, near_center, (r, c))

        return max(moves, key=score)

    def _potential(self, board, r, c, player):
        """在 (r, c) 放 player 后能沿各方向得到的最长同色连续子数（用于排序线索）。
        这是启发线索而非判胜结论；判胜只走 is_winning_move / winning_moves。"""
        board[r][c] = player
        try:
            return _line_run_length(board, r, c, player)
        finally:
            board[r][c] = EMPTY

    # ---- 候选生成 ----
    def _candidate_moves(self, board, moves, stones, cap):
        """§5.2/§3.1.2：邻域（Chebyshev<=R）+ 去重 + 数量上限；根/内层分别限制。"""
        if stones:
            near = {(r, c) for (r, c) in moves
                    if any(_chebyshev((r, c), s) <= self.NEAR_RADIUS for s in stones)}
            cands = sorted(near) if near else list(moves)
        else:
            cands = list(moves)
        return cands[: cap]

    def _order_candidates(self, board, cands, player, k):
        """启发式排序：进攻潜力、对方威胁、靠中心程度；分数相同按坐标（复现性好）。"""
        n = self.board_size
        center2 = n - 1

        def score(mv):
            r, c = mv
            off = self._potential(board, r, c, player)
            dfn = self._potential(board, r, c, opponent_of(player))
            near_center = -(_chebyshev((r, c), (center2 / 2.0, center2 / 2.0)))
            return (off, dfn, near_center, (r, c))

        return sorted(cands, key=score, reverse=True)

    # ---- 随 K 调整的评估（§5.4） ----
    @staticmethod
    def _window_weight(m, k, open_ends):
        """窗口中己方 m 子、外开口数 open_ends (0..2)。
        起始权重：w(m,K)=4 ** (m-K+1)（可负指数趋近 0）；开口有辅助加成。"""
        base = 4 ** (m - k + 1)
        # 开口为辅助因子：一端带气 vs 两端带气，权重粗略以 1 + open_ends*0.25 调
        return base * (1.0 + 0.25 * open_ends)

    def _eval_windows(self, board):
        """四方向长度 K 滑动窗口；同时含双方的窗口不计；全空记 0。
        仅含某方与空位的窗口按该方棋子数 + 窗口两端开口加权；最终取
        「己方窗口总分 - 对方窗口总分」（攻防对称初版）。"""
        n = len(board)
        k = self.win_length
        total = {self.player_id: 0.0, self._opponent: 0.0}

        for dr, dc in DIRECTIONS:
            # 起点：能出窗 (r..r+（K-1）dr , c..c+(K-1)dc) 都落到界内
            for r in range(n):
                for c in range(n):
                    cells = []
                    ok = True
                    for t in range(k):
                        rr, cc = r + dr * t, c + dc * t
                        if not (0 <= rr < n and 0 <= cc < n):
                            ok = False
                            break
                        cells.append(board[rr][cc])
                    if not ok:
                        continue
                    black_ct = sum(1 for v in cells if v == BLACK)
                    white_ct = sum(1 for v in cells if v == WHITE)
                    if black_ct and white_ct:
                        continue  # 混色只算阻挡
                    side = BLACK if black_ct else WHITE if white_ct else None
                    if side is None:
                        continue  # 全空
                    m = black_ct if side == BLACK else white_ct
                    # 窗外起止的开口（不约束 window 端在界内）
                    pre = (r - dr, c - dc)
                    post = (r + dr * k, c + dc * k)
                    open_ends = 0
                    for rr, cc in (pre, post):
                        if 0 <= rr < n and 0 <= cc < n and board[rr][cc] == EMPTY:
                            open_ends += 1
                    total[side] += self._window_weight(m, k, open_ends)

        return total

    def _evaluate(self, board):
        """终局已经是 ±WIN 的差值由调用处理；非终局评估夹到 [-MAX_EVAL, MAX_EVAL]。"""
        total = self._eval_windows(board)
        val = total[self.player_id] - total[self._opponent]
        return max(-MAX_EVAL, min(MAX_EVAL, int(val)))

    # ---- 迭代加深 + Alpha-Beta（§5.3） ----
    def _search(self, node_board, depth, alpha, beta, deadline, side, last_move):
        """从 root AI（self.player_id）视角的 Alpha-Beta。

        终结条件（先终局、再深度截断）：
        - `last_move` 非空时，刚走完的一方可能成 K 连：我方走成 -> +WIN，对方走成 -> -WIN。
        - 满盘无胜 -> 评估函数处理（返回夹到 MAX_EVAL 内的值）。
        - depth==0 -> 评估。
        - 非终局的节点按 MAX/MIN 展开；统一分数视角下同树剪枝不改变根价值。
        """
        if time.perf_counter() >= deadline:
            raise SearchTimeout
        self._nodes += 1

        # 终结按“上一手”处理（§5.3）
        if last_move is not None:
            lr, lc = last_move
            if check_win_after_placed(node_board, lr, lc,
                                      opponent_of(side), self.win_length):
                return -WIN_SCORE if opponent_of(side) == self._opponent else WIN_SCORE
                # 对方刚走成胜（我方视角负）；我方刚走成胜（我方视角正）。

        if depth == 0:
            return self._evaluate(node_board)

        moves = legal_moves(node_board)
        if not moves:
            return self._evaluate(node_board)   # 满盘无胜已夹到 MAX_EVAL 范围

        stones = {(r, c) for r, row in enumerate(node_board)
                  for c, cell in enumerate(row) if cell != EMPTY}
        cap = self.INNER_CANDIDATE_CAP  # 内部节点按内层上限
        cands = self._candidate_moves(node_board, moves, stones, cap=cap)
        ordered = self._order_candidates(node_board, cands, side, self.win_length)

        if side == self.player_id:
            value = -WIN_SCORE
            for mv in ordered:
                r, c = mv
                node_board[r][c] = side
                try:
                    child = self._search(node_board, depth - 1, alpha, beta,
                                         deadline, opponent_of(side), (r, c))
                    value = max(value, child)
                    alpha = max(alpha, value)
                    if alpha >= beta:
                        self._prunes += 1
                        break
                finally:
                    node_board[r][c] = EMPTY
            return value
        else:
            value = WIN_SCORE
            for mv in ordered:
                r, c = mv
                node_board[r][c] = side
                try:
                    child = self._search(node_board, depth - 1, alpha, beta,
                                         deadline, opponent_of(side), (r, c))
                    value = min(value, child)
                    beta = min(beta, value)
                    if alpha >= beta:
                        self._prunes += 1
                        break
                finally:
                    node_board[r][c] = EMPTY
            return value

    def _root_search(self, board, root_cands, deadline, depth):
        """根节点：对每个候选落子调用深度 depth-1 的搜索，选价值最大者。"""
        if time.perf_counter() >= deadline:
            raise SearchTimeout
        self._nodes += 1
        best_val = -WIN_SCORE
        best_mv = root_cands[0]
        ordered = self._order_candidates(board, root_cands, self.player_id,
                                         self.win_length)
        alpha, beta = -WIN_SCORE, WIN_SCORE
        for mv in ordered:
            r, c = mv
            board[r][c] = self.player_id
            try:
                if check_win_after_placed(board, r, c, self.player_id, self.win_length):
                    val = WIN_SCORE
                else:
                    val = self._search(board, depth - 1, alpha, beta,
                                       deadline, self._opponent, (r, c))
                if val > best_val:
                    best_val = val
                    best_mv = mv
                alpha = max(alpha, best_val)
            finally:
                board[r][c] = EMPTY
        return best_mv, best_val

    def _iterative_deepening(self, board, root_cands, start, time_limit):
        """从深度 1 起逐层加深；仅在整层根搜索完成后更新正式答案；
        中断层不覆盖上一层（§5.3）。返回 (move, info)。"""
        deadline = start + max(0.0, time_limit) * self.SOFT_FRACTION
        max_depth = min(len(legal_moves(board)), 32)  # 上限不超过剩余空位数
        self._nodes = 0
        self._prunes = 0

        best_move = self._ordered_fallback(board, root_cands)
        best_depth = 0
        best_val = None
        completed = 0

        for depth in range(1, max_depth + 1):
            self._root_depth = depth
            if time.perf_counter() >= deadline:
                break  # 极短时限：不启动下一深度，返回兜底（§5.5）
            try:
                move, val = self._root_search(board, root_cands, deadline, depth)
            except SearchTimeout:
                break  # 中断层不覆盖已完成的上一层
            best_move, best_val, completed = move, val, depth
            if abs(val) >= WIN_SCORE:
                break  # 本层已见分胜/负，无需更深
        return best_move, {
            "completed_depth": completed,
            "root_value": best_val,
            "nodes": self._nodes,
            "prunes": self._prunes,
            "decision": "search_iterative_deepening",
        }

    def get_move(self, board, last_opponent_move, time_limit):
        # 进入即起算墙钟；P1 决策恒定快、构造兜底极快，但仍保留计时框架供 P2 用。
        _deadline_start = time.perf_counter()
        nodes = {"fallback": False}

        grid = _to_board_grid(board)
        if len(grid) != self.board_size:
            raise ValueError(
                f"board size mismatch: expected {self.board_size}, got {len(grid)}")

        moves = legal_moves(grid)
        if not moves:
            # 满盘/已有胜者的状态不应交给 AI；不合约输入，按 §4.6 不伪造落点。
            # 本文件须可独立加载，不能 import 包内控制器，因此统一用 RuntimeError
            # （gomoku_game.GameError 继承 RuntimeError，保持同类违约语义一致）。
            raise RuntimeError("no legal move (board full / game already decided)")

        # 1) 战术：己方立即胜点——存在就直接取胜（§5.1）
        mine = winning_moves(grid, self.player_id, self.win_length)
        self.last_search_info = {
            "phase": "P1-tactics",
            "my_win_moves": mine,
            "opp_win_moves": None,
            "nodes": nodes,
            "time_budget_s": float(time_limit),
        }
        if mine:
            self.last_search_info["decision"] = "win_now"
            return mine[0]

        # 2) 防守：对方立即胜点——唯一胜点必须首手封堵（§5.2）
        opp = winning_moves(grid, self._opponent, self.win_length)
        self.last_search_info["opp_win_moves"] = opp
        if opp:
            self.last_search_info["decision"] = "block_unique" if len(opp) == 1 \
                else "block_one_of_two(forced_loss)"
        if len(opp) == 1:
            return opp[0]
        if opp:
            # 对方有两个不同胜点、我方不能立刻取胜：一子一步规则下无法同时封堵，
            # 属强制败势（§5.2）。仍须返回合法落子，择一封堵。
            return opp[0]

        # 3) 非强制局面
        #    §5.1 的通用开局规则优先于候选截断：空盘直接取靠中心，
        #    否则数量上限可能截掉中心空位（如 15×15 截前 16 个=左上角）。
        if not any(cell != EMPTY for row in grid for cell in row):
            n = self.board_size
            center = (n // 2, n // 2)
            choice = center if grid[center[0]][center[1]] == EMPTY else \
                min(moves, key=lambda mv: (_chebyshev(mv, center), mv))
            self.last_search_info["decision"] = "opening_center"
            return choice

        #    邻域筛选/数量截断是启发近似，可能漏掉好棋；判胜与一步战术不受此限。
        stones = {(r, c) for r, row in enumerate(grid)
                  for c, cell in enumerate(row) if cell != EMPTY}
        root_cands = self._candidate_moves(grid, moves, stones,
                                           cap=self.ROOT_CANDIDATE_CAP)

        info = self.last_search_info
        info["candidates"] = len(root_cands)
        info["decision"] = "search"
        info["completed_depth"] = 0
        info["nodes"] = 0
        info["prunes"] = 0

        best_move = self._ordered_fallback(grid, root_cands)
        # P2：迭代加深（深度1已由本层涵盖；后续层逐层加深直到超时/没法更深）
        try:
            best_move, best_info = self._iterative_deepening(
                grid, root_cands, _deadline_start, float(time_limit))
            info.update(best_info)
            return best_move
        except SearchTimeout:
            # 中断的一层不覆盖上一层答案（§5.3）——现行 best_move 来自已完成层
            return best_move
        # 不吞真正错误（§5.5）；让真实异常沿栈传给裁判/控制器作为 failure



# 兼容少量直接以模块当 AI 用的脚本（官方协议以 GomokuAI 类为准）。
__all__ = ["NAME", "GomokuAI", "legal_moves", "is_winning_move", "winning_moves",
           "check_win_after_placed", "opponent_of", "EMPTY", "BLACK", "WHITE"]
