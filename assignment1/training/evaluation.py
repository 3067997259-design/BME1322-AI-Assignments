# -*- coding: utf-8 -*-
"""小批次配对评估、复核、晋级与回滚判断。

区分三类数据（TRAINING_IMPLEMENTATION_PLAN.md §5）：

1. 训练局面；2. 可反复使用的开发评估池；3. 最终测试开局（本模块不触碰）。

- 每次评估冻结 candidate/accepted/对手清单，对相同开局交换颜色，双方同预算。
- 小批次只做筛查；触发后做确认批次，用配对 bootstrap 给判定。
- 故障先触发实现健康告警，不当作正常棋力波动。
- 合成对阵结果可验证状态机，但真实棋力结论必须来自真实对局。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..gomoku_ai import BLACK, WHITE, opponent_of
from .actors import ActorContext, _apply
from .encoding import action_to_rc, transform_move
from .puct import search
from .openings import development_prefixes, family_key
from .tactics import SearchDeadline

PROMOTE = "promote"
ROLLBACK = "rollback"
CONFIRM = "confirm"
CONTINUE = "continue"
HEALTH_ALERT = "health_alert"


@dataclass
class PairResult:
    wins: int = 0
    losses: int = 0
    draws: int = 0
    faults: int = 0
    fault_details: list = field(default_factory=list)
    pair_scores: list = field(default_factory=list)
    per_rule: dict = field(default_factory=dict)
    color_detail: list = field(default_factory=list)
    truncated: bool = False
    elapsed_s: float = 0.0
    rule_weights: dict = field(default_factory=dict)

    @property
    def games(self):
        return self.wins + self.losses + self.draws

    @property
    def score(self):
        if not self.pair_scores:
            return 0.0
        if self.rule_weights:
            return float(sum(w * self.per_rule.get(key, {}).get("score", 0.0)
                             for key, w in self.rule_weights.items()))
        return float(np.mean(self.pair_scores))

    def rule_scores(self):
        return {key: info["score"] for key, info in self.per_rule.items()}


def _fault_result(exc, side):
    return {"side": side, "error": repr(exc)}


def play_eval_game(ctx: ActorContext, n, k, black_spec, white_spec,
                   opening_move, seed, search_cfg, deadline=None, opening_moves=None):
    """一发一收的确定性对局（无噪声、温度 0）；返回 (winner, fault)。

    每局开始时一次性加载双方模型（同一局内版本固定），避免每步重复读盘/哈希。
    ``deadline`` 为绝对 perf_counter 截止；超期返回 fault（评估整体截断由调用方判定）。
    """
    rng = np.random.default_rng(seed)
    # 预加载：每局只加载一次
    for mover in (black_spec, white_spec):
        if mover.get("kind") != "b1" and mover.get("path"):
            ctx.registry.load(mover["path"], model_id=mover["model_id"])
    board = np.zeros((n, n), dtype=np.int8)
    current = BLACK
    last = None
    prefix = opening_moves if opening_moves is not None else (() if opening_move is None else (opening_move,))
    for r, c in prefix:
        if not (0 <= r < n and 0 <= c < n and board[r, c] == 0):
            return None, {"side": current, "error": "invalid_eval_opening"}
        if _apply(board, r, c, current, n, k) != 'continue':
            return None, {"side": current, "error": "terminal_eval_opening"}
        last = (r, c); current = opponent_of(current)
    folded = search_cfg.get('opponent_mode') == 'fixed_b1'
    if folded and sum(p['kind'] == 'b1' for p in (black_spec, white_spec)) != 1:
        return None, {"side": current, "error": "fixed_b1_requires_one_B1"}
    while True:
        if deadline is not None and time.perf_counter() >= deadline:
            return None, {"side": current, "error": "eval_budget_exhausted"}
        if not board_size_has_move(board, n):
            return 0, None
        mover = black_spec if current == BLACK else white_spec
        try:
            if mover["kind"] == "b1":
                ai = ctx.b1_class(current, n, k)
                remaining = None if deadline is None else max(0., deadline-time.perf_counter())
                mv = (ctx.b1_reply(board,current,n,k,last,remaining) if folded else
                      ai.get_move([list(row) for row in board], last, ctx.b1_time_limit_s))
                if not (isinstance(mv, (tuple, list)) and len(mv) == 2
                        and board[mv[0], mv[1]] == 0):
                    raise RuntimeError(f"B1 illegal move {mv!r}")
                action = mv[0] * 15 + mv[1]
            else:
                adapter = ctx.adapter(mover["model_id"])
                remaining = None
                if deadline is not None:
                    remaining = max(0.0, deadline - time.perf_counter())
                result = search(board, current, n, k, adapter,
                                simulations=search_cfg["simulations"],
                                c_puct=search_cfg.get("c_puct", 1.5),
                                temperature=0.0, add_noise=False,
                                max_nodes=search_cfg.get("max_nodes", 20000),
                                time_limit_s=_cap_time(search_cfg.get("time_limit_s", 0.0),
                                                       remaining),
                                rng=rng, tactical_checks=search_cfg.get('tactical_checks', True),
                                opponent_reply=ctx.b1_reply if folded else None,
                                batch_eval=bool(search_cfg.get("batch_eval", False)),
                                batch_leaves=int(search_cfg.get("batch_eval_leaves", 8)))
                action = result.action
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, SearchDeadline) or (deadline is not None and time.perf_counter() >= deadline):
                return None, {"side": current, "error": "eval_budget_exhausted"}
            return None, _fault_result(exc, current)
        if deadline is not None and time.perf_counter() >= deadline:
            return None, {"side": current, "error": "eval_budget_exhausted"}
        r, c = action_to_rc(action)
        status = _apply(board, r, c, current, n, k)
        if deadline is not None and time.perf_counter() >= deadline:
            return None, {"side": current, "error": "eval_budget_exhausted"}
        last = (r, c)
        if status == "win":
            return current, None
        if status == "full":
            return 0, None
        current = opponent_of(current)


def _cap_time(configured, remaining):
    if remaining is None:
        return configured or 0.0
    return min(configured or remaining, remaining)


def board_size_has_move(board, n):
    return any(board[r, c] == 0 for r in range(n) for c in range(n))


def _canonical(r, c, n):
    return min(transform_move(r, c, n, sym) for sym in range(8))


def make_openings(n, count, seed):
    """固定、可追溯的开发开局族：中心优先、按对称族去重、种子决定顺序。

    同一对称族只取一个代表；数量不足时返回较少观测，不循环复用。
    更多独立开局需要另外扩展多手开局生成器。
    """
    cells = sorted(((r, c) for r in range(n) for c in range(n)),
                   key=lambda rc: (abs(rc[0] - n // 2) + abs(rc[1] - n // 2),
                                   rc[0], rc[1]))
    reps, seen = [], set()
    for (r, c) in cells:
        key = _canonical(r, c, n)
        if key in seen:
            continue
        seen.add(key)
        reps.append((r, c))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(reps)) if reps else np.array([], dtype=int)
    out = [reps[int(i)] for i in order[:count]]
    return out


def build_eval_games(*, rules, candidate, opponent, openings_per_rule, seed,
                     search_cfg, multi_prefix=False):
    """按与顺序评估完全相同的顺序构建评估对局列表；返回 (groups, games)。

    groups 每个规则一项：{"n","k","openings","opening_keys","game_indices"}；
    games 为可序列化 dict（供 worker 执行）。随机种子只由 seed/规则/开局/颜色决定，
    与执行方式无关。
    """
    groups, games = [], []
    for rule_index, rule in enumerate(rules):
        n, k = rule["n"], rule["k"]
        openings = (development_prefixes(n, k, openings_per_rule, seed + rule_index * 101)
                    if multi_prefix else make_openings(n, openings_per_rule, seed + rule_index * 101))
        group = {"n": n, "k": k, "openings": [list(o) for o in openings],
                 "opening_keys": [], "game_indices": []}
        for i, opening in enumerate(openings):
            group["opening_keys"].append(
                family_key(opening if multi_prefix else (opening,), n, k))
            for cand_color in (BLACK, WHITE):
                black, white = ((candidate, opponent) if cand_color == BLACK
                                else (opponent, candidate))
                games.append({
                    "rule_index": rule_index, "n": n, "k": k,
                    "opening": list(opening),
                    "opening_moves": ([list(m) for m in opening] if multi_prefix else None),
                    "candidate_color": int(cand_color),
                    "black": black, "white": white,
                    "seed": int(seed) + i * 17 + (1 if cand_color == WHITE else 0),
                    "search_cfg": search_cfg,
                })
                group["game_indices"].append(len(games) - 1)
        groups.append(group)
    return groups, games


def _sequential_runner(ctx):
    def run(games, deadline):
        out = []
        for game in games:
            if deadline is not None and time.perf_counter() >= deadline:
                out.append((None, {"side": BLACK, "error": "eval_budget_exhausted"}))
                continue
            out.append(play_eval_game(
                ctx, game["n"], game["k"], game["black"], game["white"],
                None if game["opening_moves"] else tuple(game["opening"]),
                seed=game["seed"], search_cfg=game["search_cfg"],
                deadline=deadline, opening_moves=game["opening_moves"]))
        return out
    return run


def aggregate_eval_results(groups, games, results, *, elapsed_s):
    """按顺序语义聚合：同一规则遇到预算耗尽即标记截断并停止该规则。"""
    result = PairResult()
    for group in groups:
        n, k = group["n"], group["k"]
        rule_pairs, opening_keys = [], []
        for i in range(len(group["openings"])):
            color_scores = []
            for offset in (0, 1):
                gi = group["game_indices"][2 * i + offset]
                game = games[gi]
                winner, fault = results[gi]
                if fault is not None and fault.get("error") == "eval_budget_exhausted":
                    # Budget cancellation is neither a played loss nor a health fault.
                    result.truncated = True
                    break
                if fault is not None:
                    result.faults += 1
                    result.fault_details.append(fault)
                    # 故障按规则判该方负，并计入分母
                    winner = WHITE if fault["side"] == BLACK else BLACK
                cand_color = int(game["candidate_color"])
                if winner == 0:
                    result.draws += 1
                    color_scores.append(0.5)
                elif winner == cand_color:
                    result.wins += 1
                    color_scores.append(1.0)
                else:
                    result.losses += 1
                    color_scores.append(0.0)
                result.color_detail.append({
                    "rule": [n, k], "opening": list(game["opening"]),
                    "candidate_color": cand_color, "winner": winner,
                    "score": color_scores[-1]})
            if len(color_scores) != 2:
                result.truncated = True
                break
            pair = float(np.mean(color_scores))
            rule_pairs.append(pair)
            opening_keys.append(group["opening_keys"][i])
            result.pair_scores.append(pair)
        result.per_rule[(n, k)] = {
            "games": len(rule_pairs) * 2,
            "score": float(np.mean(rule_pairs)) if rule_pairs else 0.0,
            "pair_scores": rule_pairs,
            "opening_keys": opening_keys,
        }
    result.elapsed_s = elapsed_s
    return result


def run_pair_eval(ctx=None, *, rules, candidate, opponent,
                  openings_per_rule, search_cfg, seed, deadline=None,
                  multi_prefix=False, runner=None):
    """对给定 (N,K) 列表跑配对评估；candidate 依次执黑/执白。

    candidate/opponent 形如 {"kind","model_id","path"}；B1 用 {"kind":"b1"}。
    **每个开局交换颜色后取平均，作为一个配对观测**，再交给 bootstrap；同一
    开局的两盘不作为两个独立样本。开始时间/截止由调用方传入。
    ``runner`` 可选：``runner(games, deadline) -> [(winner, fault), ...]``，用于把
    对局派发到 worker 并行执行；为 None 时在主进程顺序执行。两种方式构建与聚合
    完全一致；预算截断时并行执行可能已提前完成部分本会被顺序跳过的对局（只影响
    截断内容，决策语义不变，见 EVAL_SPEED.md）。
    """
    weights = {(r["n"], r["k"]): float(r.get("weight", 1.0)) for r in rules}
    total = sum(weights.values())
    start = time.perf_counter()
    groups, games = build_eval_games(
        rules=rules, candidate=candidate, opponent=opponent,
        openings_per_rule=openings_per_rule, seed=seed,
        search_cfg=search_cfg, multi_prefix=multi_prefix)
    if runner is None:
        results = _sequential_runner(ctx)(games, deadline)
    else:
        results = runner(games, deadline)
        if len(results) != len(games):
            raise ValueError("eval runner returned wrong number of games")
    result = aggregate_eval_results(groups, games, results,
                                    elapsed_s=time.perf_counter() - start)
    result.rule_weights = {k: v / total for k, v in weights.items()}
    return result


def bootstrap_ci(pair_scores, *, resamples=2000, confidence=0.95, rng=None,
                 two_sided=True):
    """对以“开局对”为单位的得分做 bootstrap，返回 (lower, upper)。

    不能把两种颜色当独立观测：调用方必须传每个开局对的平均分。
    """
    arr = np.asarray(pair_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no pair scores")
    rng = rng or np.random.default_rng(12345)
    n = arr.size
    idx = rng.integers(0, n, size=(resamples, n))
    means = arr[idx].mean(axis=1)
    if two_sided:
        alpha = (1.0 - confidence) / 2.0
        return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))
    return float(np.quantile(means, confidence)), float(np.quantile(means, confidence))


def one_sided_upper(pair_scores, *, resamples=2000, confidence=0.95, rng=None):
    arr = np.asarray(pair_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no pair scores")
    rng = rng or np.random.default_rng(999)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    return float(np.quantile(arr[idx].mean(axis=1), confidence))


def one_sided_lower(pair_scores, *, resamples=2000, confidence=0.95, rng=None):
    arr = np.asarray(pair_scores, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no pair scores")
    rng = rng or np.random.default_rng(777)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    return float(np.quantile(arr[idx].mean(axis=1), 1 - confidence))


def result_intervals(result, ev):
    """Stratified pairs; fixed rule weights, simultaneous per-rule intervals."""
    rng = np.random.default_rng(20260929)
    reps = ev["bootstrap_resamples"]
    confidence = ev["confidence"]
    if not result.rule_weights:
        if not result.pair_scores:
            return {"lower": 0., "upper": 1., "rules": {}, "sufficient": False}
        return {"lower": one_sided_lower(result.pair_scores,resamples=reps,confidence=confidence),
                "upper": one_sided_upper(result.pair_scores,resamples=reps,confidence=confidence),
                "rules": {}, "sufficient": True}
    means = np.zeros(reps)
    intervals = {}
    sufficient = True
    tail = (1-confidence) / max(1,len(result.rule_weights))
    for key, weight in result.rule_weights.items():
        pairs = np.asarray(result.per_rule.get(key, {}).get("pair_scores", []))
        enough = len(pairs) >= 6
        sufficient &= enough
        if len(pairs):
            draws = pairs[rng.integers(len(pairs),size=(reps,len(pairs)))].mean(axis=1)
            means += weight * draws
            lo,hi = np.quantile(draws,[tail,1-tail]) if enough else (0.,1.)
        else:
            lo,hi=0.,1.
        intervals[str(key)]={"lower":float(lo),"upper":float(hi),"pairs":len(pairs)}
    lo,hi = np.quantile(means,[1-confidence,confidence]) if sufficient else (0.,1.)
    return {"lower":float(lo),"upper":float(hi),"rules":intervals,"sufficient":sufficient}


def screening_trigger(screen: PairResult, anchor: PairResult | None, ev):
    """小批次是否触发复核；返回 (need_confirm, reasons)。

    同时识别“明显变强”和“明显退化”，否则强候选永远到不了确认批次。
    """
    reasons = []
    if screen.faults:
        return True, ["fault"]
    if screen.truncated:
        return False, ["screen_truncated"]
    if screen.pair_scores:
        if screen.score >= ev.get("screen_high", 0.60):
            reasons.append("candidate_above_screen_high")
        if screen.score < ev["screen_low"]:
            reasons.append("candidate_below_screen_low")
    if any(v["score"] < ev["screen_low"] for v in screen.per_rule.values()):
        reasons.append("rule_below_screen_low")
    baseline = ev.get("_anchor_baseline")
    if (anchor is not None and anchor.pair_scores and baseline is not None
            and ev.get("anchor_required", True)
            and anchor.score < baseline - ev["anchor_drop"]):
        reasons.append("anchor_drop")
    return bool(reasons), reasons


def decide(screen: PairResult | None, confirm: PairResult | None, anchor: PairResult | None,
            ev, *, has_confirm):
    """状态机判定：promote / rollback / continue / confirm / health_alert。"""
    if any(r is not None and r.faults for r in (screen, confirm, anchor)):
        return HEALTH_ALERT, "fault"
    if anchor is not None and anchor.truncated:
        return CONTINUE, "anchor_truncated"
    if not has_confirm:
        if screen is not None and screen.truncated:
            return CONTINUE, "screen_truncated"
        need, reasons = screening_trigger(screen, anchor, ev)
        if need:
            return CONFIRM, ",".join(reasons) or "screening"
        return CONTINUE, "no_signal"
    assert confirm is not None
    if confirm.truncated:
        return CONTINUE, "confirm_truncated"
    bounds = result_intervals(confirm, ev)
    if not bounds["sufficient"]:
        return CONTINUE, "insufficient_pairs"
    upper, lower = bounds["upper"], bounds["lower"]
    regressed = [key for key, ci in bounds["rules"].items()
                 if ci["upper"] < ev["rollback_upper"]]
    if regressed:
        return ROLLBACK, f"rule_upper_below_rollback:{regressed}"
    if upper < ev["rollback_upper"]:
        return ROLLBACK, "confirm_upper_below_rollback"
    if lower > ev["promote_lower"]:
        # 晋级需同时满足：无分规则退化，锚点未明显下降
        regressed = [key for key, value in confirm.rule_scores().items()
                     if value < ev["rollback_upper"]]
        if regressed:
            return CONTINUE, f"rule_regression:{regressed}"
        baseline = ev.get("_anchor_baseline")
        if (anchor is not None and anchor.pair_scores and baseline is not None
                and anchor.score < baseline - ev["anchor_drop"]):
            return CONTINUE, "anchor_drop_on_confirm"
        return PROMOTE, "confirm_lower_above_promote"
    return CONTINUE, "confirm_inconclusive"


class EvaluationStateMachine:
    """记录当前阶段与连续回滚计数，供 coordinator 调度。"""

    def __init__(self, ev_cfg):
        self.cfg = ev_cfg
        self.stage = "training"
        self.consecutive_rollbacks = 0
        self.pending_confirm_reasons = []

    def on_screen(self, screen, anchor):
        decision, reason = decide(screen, None, anchor, self.cfg, has_confirm=False)
        self.stage = {"confirm": "confirming"}.get(decision, "training")
        if decision == CONFIRM:
            self.pending_confirm_reasons = reason.split(",")
        return decision, reason

    def on_confirm(self, confirm, anchor):
        decision, reason = decide(None, confirm, anchor, self.cfg, has_confirm=True)
        if decision == ROLLBACK:
            self.consecutive_rollbacks += 1
        elif decision == PROMOTE:
            self.consecutive_rollbacks = 0
        self.stage = "training" if decision in (CONTINUE, PROMOTE) else (
            "stopped" if (decision == ROLLBACK and
                          self.consecutive_rollbacks >= self.cfg["max_consecutive_rollbacks"])
            else "training")
        return decision, reason
