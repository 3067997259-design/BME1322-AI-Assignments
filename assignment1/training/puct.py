# -*- coding: utf-8 -*-
"""网络 PUCT 搜索（不替换无网络 UCT 对照）。

- 终局使用真实结果；非终局扩展调用 evaluator 获取 p/v，不做随机 rollout。
- 子边 Q 站在**父节点行动方**视角存储，跨颜色回传时符号翻转。
- 导出完整 225 项根访问计数、完整 π 与合法掩码；未访问的合法动作可以是 0。
- 默认固定模拟次数；超时/取消时允许合法回退，但零完成访问不导出 π。
- 评估调用方负责关闭噪声/温度；本模块默认无噪声，温度由参数控制。

批量叶评估（``batch_eval=True``）：

- 每次先从树中收集至多 ``batch_leaves`` 个叶子（用虚拟损失阻止同一路径被重复
  选中），再把未展开叶子合并成一次 evaluator.evaluate_batch 调用，然后按序
  撤销虚拟损失并回传。终局叶子不进入网络。
- 虚拟损失只在批次收集期间生效：选中边计数 +1、Q 估计减去 virtual_loss；
  批次处理完（或异常/超时退出）必须撤销，保证不污染后续选择。
- 该模式会改变选中路径（探索顺序），π 仍是根访问计数；``batch_leaves=1`` 时
  与单叶模式在同一 rng/评估器下应得到相同的树与动作（回归测试覆盖）。
- 未提供 evaluate_batch 的评估器按叶子逐个调用；批量收集与语义不变。

依赖 gomoku_ai 的规则函数（唯一规则实现）。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..gomoku_ai import check_win_after_placed, opponent_of
from .encoding import NUM_ACTIONS, action_to_rc, has_legal, legal_action_mask
from .tactics import search_mask, SearchDeadline, check_deadline


@dataclass
class PUCTResult:
    action: int
    pi: np.ndarray | None
    visits: np.ndarray
    legal_mask: np.ndarray
    simulations_done: int
    root_value: float
    complete: bool
    decision: str
    elapsed_s: float = 0.0
    stats: dict = field(default_factory=dict)

    @property
    def action_rc(self):
        return action_to_rc(self.action)


class _Node:
    __slots__ = ("player", "terminal_value", "P", "N", "W", "children",
                 "expanded", "legal", "reply", "NV")

    def __init__(self, player, legal=None, terminal_value=None):
        self.player = player
        self.terminal_value = terminal_value
        self.legal = legal
        self.P = None
        self.N = np.zeros(NUM_ACTIONS, dtype=np.int64)
        self.W = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self.children = {}
        self.expanded = terminal_value is not None
        self.reply = None
        self.NV = None  # 批量模式的虚拟损失计数；单叶模式不分配


_Deadline = SearchDeadline


def _score(node, action, c_puct, total, virtual=False, virtual_loss=0.0):
    n = int(node.N[action])
    if virtual:
        nv = int(node.NV[action]) if node.NV is not None else 0
        n_eff = n + nv
        q = (float(node.W[action]) - virtual_loss * nv) / n_eff if n_eff else 0.0
    else:
        n_eff = n
        q = float(node.W[action]) / n if n else 0.0
    u = c_puct * node.P[action] * math.sqrt(max(1, total)) / (1 + n_eff)
    return q + u


def _select(node, c_puct, rng, total, *, virtual=False, virtual_loss=0.0):
    """在所有合法动作里选 Q+U 最大者；未访问动作 N=0、Q=0，由探索项自然提升。

    ``total`` 为本节点已累计访问数（批量模式下含虚拟访问），只计算一次。
    """
    legal = node.legal
    actions = np.flatnonzero(legal) if legal is not None else np.flatnonzero(node.P > 0)
    best = -math.inf
    best_actions = []
    for action in actions:
        s = _score(node, int(action), c_puct, total, virtual, virtual_loss)
        if s > best + 1e-12:
            best, best_actions = s, [int(action)]
        elif abs(s - best) <= 1e-12:
            best_actions.append(int(action))
    if not best_actions:
        raise ValueError("no selectable action")
    if len(best_actions) == 1:
        return best_actions[0]
    return int(rng.choice(best_actions))


def _valid_priors(priors, mask):
    p = np.asarray(priors, dtype=np.float64)
    if p.shape != (NUM_ACTIONS,):
        raise ValueError("priors must have 225 entries")
    p = np.where(mask, p, 0.0)
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        # 兜底：均匀分布（例如网络输出 NaN 时仍返回合法分布）
        p = mask.astype(np.float64)
        total = p.sum()
        if total <= 0:
            raise ValueError("no legal actions")
    return (p / total).astype(np.float64)


class _Episode:
    """一次叶子收集：路径、值、待撤销的虚拟损失标记。"""

    __slots__ = ("leaf", "board", "path", "actions", "value", "needs_eval",
                 "markers", "released")

    def __init__(self, leaf, board, path, actions, value, needs_eval, markers):
        self.leaf = leaf
        self.board = board
        self.path = path
        self.actions = actions
        self.value = value
        self.needs_eval = needs_eval
        self.markers = markers
        self.released = False


class _Searcher:
    """一棵树的推导、展开与回传；单叶与批量叶共用同一实现。"""

    def __init__(self, grid, player, n, k, evaluator, rng, *, c_puct,
                 tactical_checks, deadline, opponent_reply, virtual_loss=None):
        self.grid = grid
        self.player = player
        self.n = n
        self.k = k
        self.evaluator = evaluator
        self.rng = rng
        self.c_puct = c_puct
        self.tactical_checks = tactical_checks
        self.deadline = deadline
        self.opponent_reply = opponent_reply
        self.virtual_loss = virtual_loss
        self.expanded_nodes = 0

    # ---------------------------------------------------------- 虚拟损失
    def _mark(self, node, action, markers):
        if node.NV is None:
            node.NV = np.zeros(NUM_ACTIONS, dtype=np.int64)
        node.NV[action] += 1
        markers.append((node, action))

    def release(self, markers):
        for node, action in markers:
            node.NV[action] -= 1
        markers.clear()

    # ---------------------------------------------------------- 推导
    def descend(self, root):
        """从根推导到一个叶子；返回 _Episode。需要网络时 needs_eval=True。"""
        board_copy = self.grid.copy()
        node = root
        path, actions, markers = [], [], []
        virtual = self.virtual_loss is not None
        try:
            while True:
                if time.perf_counter() >= self.deadline:
                    raise _Deadline
                if node.terminal_value is not None:
                    return _Episode(node, board_copy, path, actions,
                                    float(node.terminal_value), False, markers)
                if not node.expanded:
                    return _Episode(node, board_copy, path, actions, None, True, markers)
                total = int(node.N.sum())
                if virtual and node.NV is not None:
                    total += int(node.NV.sum())
                action = _select(node, self.c_puct, self.rng, total,
                                 virtual=virtual,
                                 virtual_loss=self.virtual_loss or 0.0)
                if virtual:
                    self._mark(node, action, markers)
                actions.append(action)
                path.append(node)
                r, c = action_to_rc(action)
                board_copy[r, c] = node.player
                child = node.children.get(action)
                if child is None:
                    folded = self.opponent_reply is not None
                    if check_win_after_placed(board_copy, r, c, node.player, self.k):
                        child = _Node(self.player if folded else opponent_of(node.player),
                                      terminal_value=1.0 if folded else -1.0)
                    elif not has_legal(legal_action_mask(board_copy, self.n)):
                        child = _Node(self.player if folded else opponent_of(node.player),
                                      terminal_value=0.0)
                    elif folded:
                        check_deadline(self.deadline)
                        remaining = (None if math.isinf(self.deadline)
                                     else max(0., self.deadline-time.perf_counter()))
                        reply = self.opponent_reply(board_copy.copy(), opponent_of(self.player),
                                                    self.n, self.k, (r, c), remaining)
                        check_deadline(self.deadline)
                        if (not isinstance(reply, (tuple, list)) or len(reply) != 2
                                or any(not isinstance(x, (int, np.integer))
                                       or isinstance(x, (bool, np.bool_)) for x in reply)):
                            raise ValueError(f'illegal opponent reply: {reply!r}')
                        rr, cc = map(int, reply)
                        if not (0 <= rr < self.n and 0 <= cc < self.n
                                and board_copy[rr, cc] == 0):
                            raise ValueError(f'illegal opponent reply: {reply!r}')
                        board_copy[rr, cc] = opponent_of(self.player)
                        terminal = (-1.0 if check_win_after_placed(
                                        board_copy, rr, cc, opponent_of(self.player), self.k)
                                    else (0.0 if not has_legal(
                                        legal_action_mask(board_copy, self.n)) else None))
                        child = _Node(self.player, terminal_value=terminal)
                        child.reply = (rr, cc)
                    else:
                        child = _Node(opponent_of(node.player))
                    node.children[action] = child
                elif child.reply is not None:
                    rr, cc = child.reply
                    board_copy[rr, cc] = opponent_of(self.player)
                node = child
        except BaseException:
            self.release(markers)
            raise

    # ---------------------------------------------------------- 展开与回传
    def expand(self, episode):
        """单叶模式的展开：调用 evaluator 并写入节点，返回叶值。"""
        node, board = episode.leaf, episode.board
        p, v = self.evaluator(board, node.player, self.n, self.k)
        return self._apply_expansion(episode, p, v)

    def expand_with(self, episode, priors, value):
        """批量模式：使用已取得的 (priors, value) 写入节点。"""
        return self._apply_expansion(episode, priors, value)

    def _apply_expansion(self, episode, priors, value):
        node, board = episode.leaf, episode.board
        if not math.isfinite(float(value)):
            raise ValueError('non-finite leaf value')
        node.legal, _ = search_mask(board, node.player, self.n, self.k,
                                    deadline=self.deadline,
                                    enabled=self.tactical_checks)
        node.P = _valid_priors(priors, node.legal)
        if not node.expanded:
            node.expanded = True
            self.expanded_nodes += 1
        episode.value = float(value)
        return float(value)

    def backup(self, path, actions, value):
        """把叶值沿路径回传；子边 Q 站在父节点行动方视角。"""
        cur = float(value)
        folded = self.opponent_reply is not None
        for i in range(len(path) - 1, -1, -1):
            parent = path[i]
            a = actions[i]
            parent_value = cur if folded else -cur
            parent.N[a] += 1
            parent.W[a] += parent_value
            cur = parent_value


def search(board, player, n, k, evaluator, *, simulations,
           c_puct=1.5, dirichlet_alpha=0.0, dirichlet_epsilon=0.0,
           temperature=0.0, max_nodes=20000, time_limit_s=0.0,
           rng=None, add_noise=False, tactical_checks=True, opponent_reply=None,
           batch_eval=False, batch_leaves=8, virtual_loss=1.0):
    """PUCT；opponent_reply 启用固定对手折叠，网络只在学习方回合估值。

    对手回调 (board, opponent_player, n, k, last_move, remaining) -> (r,c)。
    折叠模式的所有节点均保持根学习方视角，回传不翻转；普通模式逐色翻转。

    batch_eval=True 时按 batch_leaves 个叶子一批收集与估值（见模块 docstring）。
    """
    if simulations is None or simulations < 1:
        raise ValueError("simulations must be >= 1")
    if c_puct < 0:
        raise ValueError("c_puct must be >= 0")
    batch_leaves = int(batch_leaves)
    if batch_eval and batch_leaves < 1:
        raise ValueError("batch_leaves must be >= 1")
    rng = rng or np.random.default_rng()
    grid = np.asarray(board, dtype=np.int8)
    legal = legal_action_mask(grid, n)
    if not has_legal(legal):
        raise ValueError("no legal move in search root")
    start = time.perf_counter()
    deadline = start + time_limit_s if time_limit_s and time_limit_s > 0 else math.inf

    try:
        allowed, tactic = search_mask(grid, player, n, k, deadline=deadline,
                                      enabled=tactical_checks)
    except _Deadline:
        action = int(rng.choice(np.flatnonzero(legal)))
        return PUCTResult(action, None, np.zeros(NUM_ACTIONS, dtype=np.int64), legal, 0, 0.,
                          False, 'zero_visits_fallback', time.perf_counter()-start)
    root = _Node(player, legal=allowed)
    priors, root_leaf_value = evaluator(grid, player, n, k)
    if not math.isfinite(float(root_leaf_value)):
        raise ValueError('non-finite root value')
    priors = _valid_priors(priors, allowed)
    if add_noise and dirichlet_alpha > 0 and dirichlet_epsilon > 0:
        count = int(allowed.sum())
        noise = rng.dirichlet([dirichlet_alpha] * count)
        idx = np.flatnonzero(allowed)
        mixed = priors.copy()
        mixed[idx] = (1 - dirichlet_epsilon) * priors[idx] + dirichlet_epsilon * noise
        priors = _valid_priors(mixed, allowed)
    root.P = priors
    root.expanded = True

    searcher = _Searcher(grid, player, n, k, evaluator, rng, c_puct=c_puct,
                         tactical_checks=tactical_checks, deadline=deadline,
                         opponent_reply=opponent_reply,
                         virtual_loss=virtual_loss if batch_eval else None)
    searcher.expanded_nodes = 1
    completed = 0
    decision = "fixed_simulations"

    if not batch_eval:
        while completed < simulations:
            if time.perf_counter() >= deadline:
                decision = "deadline"
                break
            try:
                ep = searcher.descend(root)
                if ep.needs_eval:
                    searcher.expand(ep)
                check_deadline(deadline)
                searcher.backup(ep.path, ep.actions, ep.value)
                completed += 1
            except _Deadline:
                # 当前模拟作废：不回传、不计数，直接停止搜索
                decision = "deadline"
                break
            if searcher.expanded_nodes >= max_nodes:
                decision = "node_limit"
                break
    else:
        while completed < simulations:
            if time.perf_counter() >= deadline:
                decision = "deadline"
                break
            limit = min(batch_leaves, simulations - completed)
            episodes = []
            try:
                for _ in range(limit):
                    episodes.append(searcher.descend(root))
                misses = [ep for ep in episodes if ep.needs_eval]
                if misses:
                    items = [(ep.board, ep.leaf.player, n, k) for ep in misses]
                    batch_fn = getattr(evaluator, "evaluate_batch", None)
                    if batch_fn is not None:
                        results = batch_fn(items)
                    else:
                        results = [evaluator(b, p, nn, kk)
                                   for (b, p, nn, kk) in items]
                    if len(results) != len(misses):
                        raise ValueError("batch evaluator returned wrong count")
                    for ep, (p, v) in zip(misses, results):
                        searcher.expand_with(ep, p, v)
                for ep in episodes:
                    check_deadline(deadline)
                    searcher.release(ep.markers)
                    ep.released = True
                    searcher.backup(ep.path, ep.actions, ep.value)
                    completed += 1
                    if searcher.expanded_nodes >= max_nodes:
                        decision = "node_limit"
                        break
                if decision == "node_limit":
                    break
            except _Deadline:
                decision = "deadline"
                break
            finally:
                for ep in episodes:
                    if not ep.released:
                        searcher.release(ep.markers)
                        ep.released = True

    visits = root.N.copy()
    total_visits = int(visits.sum())
    elapsed = time.perf_counter() - start
    complete = (completed >= simulations) and decision == "fixed_simulations"
    if total_visits == 0:
        # 零完成访问：合法回退，不伪造 π
        fallback = int(rng.choice(np.flatnonzero(allowed)))
        return PUCTResult(fallback, None, visits, legal, 0, root_leaf_value,
                          False, "zero_visits_fallback", elapsed,
                          {"expanded_nodes": searcher.expanded_nodes})
    if temperature > 0:
        weights = np.where(visits > 0, visits.astype(np.float64) ** (1.0 / temperature), 0.0)
        weights /= weights.sum()
        action = int(rng.choice(NUM_ACTIONS, p=weights))
    else:
        best = np.flatnonzero(visits == visits.max())
        action = int(rng.choice(best))
    pi = (visits.astype(np.float64) / total_visits).astype(np.float32)
    # 只有完成固定预算且非截断的搜索才作为标准 π 标签导出
    pi_out = pi if complete else None
    root_value = float(root_leaf_value)
    if root.N.sum() > 0:
        mask_visits = visits > 0
        roots_q = np.where(mask_visits, root.W / np.maximum(visits, 1), 0.0)
        root_value = float(roots_q[action])
    return PUCTResult(action, pi_out, visits, legal, completed, root_value,
                      complete, decision, elapsed,
                      {"expanded_nodes": searcher.expanded_nodes, "visits": total_visits,
                       "root_tactic": tactic,
                       "value_semantics": "fixed_b1" if opponent_reply else "alternating",
                       "batch_eval": bool(batch_eval), "batch_leaves": batch_leaves})


def visits_to_pi(visits, mask):
    """把任意访问计数归一化为合法掩码上的 π；非法位置置零。"""
    v = np.asarray(visits, dtype=np.float64)
    out = np.where(mask, v, 0.0)
    total = out.sum()
    if total <= 0:
        raise ValueError("no visits on legal actions")
    return (out / total).astype(np.float32)
