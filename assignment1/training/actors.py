# -*- coding: utf-8 -*-
"""真实自对弈与教师轨迹生成（actor）。

- 每局固定两个模型版本；“自己”指双方使用同一个已发布快照，允许 actor 与
  learner 有有限版本滞后。
- 每局开始时一次性加载双方模型（同局版本固定），不在每步重复读盘/哈希。
- 当前/历史/B1 三条对手路径都走同一对局循环：当前与历史用 PUCT，B1 用课程
  Alpha-Beta 取一步（普通对局不导出 π）。
- 教师模式（B1 vs B1）记录教师实际动作 one-hot 作为策略热身标签，z 留空，
  不把启发式分数当价值。
- 只有完成固定模拟预算的搜索才导出标准 π；零完成/截断的走子只记动作与真实 z
  （policy_target_kind='none'），不伪造 π。
- 预算沿 coordinator/job/game/search 传播；全局预算耗尽的对局不写正常 z。

actor 可进程内运行（测试/smoke）或独立 spawn 进程（真实联调）。
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass, field

import numpy as np

from ..gomoku_ai import BLACK, WHITE, opponent_of
from .encoding import action_to_rc, encode, legal_action_mask
from .opponents import load_b1_class
from .puct import search
from .samples import make_sample, write_shard
from .b1_policy import B1Policy
from .tactics import SearchDeadline
# 不在模块顶层导入 evaluator/network：共享推理的 actor 进程必须与 torch 无关，
# 本地评估分支在 _actor_process 内按需导入。


@dataclass
class GameSpec:
    game_id: str
    n: int
    k: int
    self_version: str
    self_path: str
    player_specs: dict
    record_players: tuple
    opponent_kind: str
    opening_family: str
    opening_move: tuple | None
    seed: int
    model_lag: int
    search: dict = field(default_factory=dict)
    teacher_mode: bool = False
    opening_moves: tuple = ()
    # 手数上限（None = 不限）。达到上限判和，避免自我对弈出现大量填满棋盘的长和棋。
    ply_limit: int | None = None
    # 是否把开局前缀手数也记为样本（只有价值目标、没有 π）：前缀是强制走的，
    # 不计入会让每次更新少 20–30% 局面，进而拖慢步率。
    record_opening: bool = False


@dataclass
class ActorContext:
    registry: ModelRegistry
    evaluator: Evaluator
    b1_class: object
    run_id: str
    search: dict
    b1_time_limit_s: float = 0.1
    device: str = "cpu"
    torch_threads: int = 1
    verbose: bool = False
    _b1_policy: object = field(default=None,init=False,repr=False)

    def adapter(self, model_id):
        from .adapter import SearchAdapter
        return SearchAdapter(self.evaluator, model_id)

    def b1_reply(self,board,player,n,k,last_move=None,remaining=None):
        if self._b1_policy is None:self._b1_policy=B1Policy(self.b1_class,self.b1_time_limit_s)
        return self._b1_policy(board,player,n,k,last_move,remaining)


class ActorError(RuntimeError):
    pass


def _apply(board, r, c, player, n, k):
    """落子并返回 ('win'|'full'|'continue')。"""
    from ..gomoku_ai import check_win_after_placed
    board[r, c] = player
    if check_win_after_placed(board, r, c, player, k):
        return "win"
    if not legal_action_mask(board, n).any():
        return "full"
    return "continue"


def opening_move_for(n, family, rng):
    """按开局族给出黑方第一手；family 为字符串标签，实际只影响随机种子。"""
    span = max(1, n // 5)
    lo, hi = n // 2 - span, n // 2 + span + 1
    lo, hi = max(0, lo), min(n, hi)
    return (int(rng.integers(lo, hi)), int(rng.integers(lo, hi)))


def ply_limit_for(n, factor):
    """按棋盘大小换算手数上限；factor <= 0 表示不限（None）。"""
    factor = float(factor or 0.0)
    if factor <= 0:
        return None
    return max(2, int(round(factor * int(n))))


def _preload(ctx, spec):
    seen = set()
    if spec.teacher_mode:
        return
    for mover in spec.player_specs.values():
        if mover.get("kind") == "b1":
            continue
        path = mover.get("path")
        model_id = mover.get("model_id")
        if path and model_id not in seen:
            ctx.registry.load(path, model_id=model_id)
            seen.add(model_id)


def play_game(ctx: ActorContext, spec: GameSpec, rng, deadline=None):
    """执行一局，返回 (samples, outcome)。故障或预算截断时 samples 为空。"""
    n, k = spec.n, spec.k
    board = np.zeros((n, n), dtype=np.int8)
    current = BLACK
    last_move = None
    ply = 0
    pending = []
    advice = []
    history = []
    sims_total = 0
    search_cfg = spec.search or ctx.search
    teacher = bool(spec.teacher_mode)
    folded=search_cfg.get('opponent_mode','adversarial')=='fixed_b1' and not teacher
    if folded and (spec.opponent_kind!='b1' or sum(p['kind']=='b1' for p in spec.player_specs.values())!=1):
        raise ActorError('fixed_b1 search requires exactly one actual B1 opponent')
    source = "teacher" if teacher else ("self" if spec.opponent_kind == "self"
                                        else "matchup")
    _preload(ctx, spec)

    prefix = spec.opening_moves or (() if spec.opening_move is None else (spec.opening_move,))
    for move in prefix:
        r, c = move
        if not (0 <= r < n and 0 <= c < n and board[r, c] == 0):
            return [], {"game_id": spec.game_id, "fault": "invalid_opening"}
        if spec.record_opening and current in spec.record_players:
            # 前缀手是强制的：只给价值目标，不给策略目标（不伪造 π）。
            pending.append({
                "state": encode(board, current, n, k),
                "mask": legal_action_mask(board, n),
                "action": int(r * 15 + c), "pi": None, "kind": "none",
                "ply": ply + 1, "current_player": current, "elapsed": 0.0,
                "search_info": {"algorithm": "opening"}, "origin": "opening",
            })
        status = _apply(board, r, c, current, n, k)
        last_move = (r, c)
        history.append({"move_no": ply+1, "player": current, "move": [r, c],
                        "elapsed_s": None, "search_info": {"algorithm": "opening"}})
        ply += 1
        current = opponent_of(current)
        if status != "continue":
            return [], {"game_id": spec.game_id, "fault": "terminal_opening"}

    # 无合法着法退出循环时按和棋记（此前 winner 未赋值，会退化成异常故障）。
    winner = 0
    capped = False
    try:
        while True:
            if deadline is not None and time.perf_counter() >= deadline:
                return [], {"game_id": spec.game_id, "fault": "budget_exhausted",
                            "truncated": True, "moves": ply, "history": history,
                            "n": n, "k": k, "opponent_kind": spec.opponent_kind}
            if spec.ply_limit is not None and ply >= spec.ply_limit:
                capped = True
                break
            mover = spec.player_specs[current]
            mask = legal_action_mask(board, n)
            if not mask.any():
                break
            record = current in spec.record_players
            state_before = encode(board, current, n, k) if record else None
            pi = None
            kind = "none"
            elapsed = 0.0
            search_info = {}
            if mover["kind"] == "b1":
                ai = ctx.b1_class(current, n, k)
                started = time.perf_counter()
                remaining = None if deadline is None else max(0., deadline-time.perf_counter())
                move_rc = (ctx.b1_reply(board,current,n,k,last_move,remaining)
                           if folded else ai.get_move([list(row) for row in board], last_move,ctx.b1_time_limit_s))
                elapsed = time.perf_counter() - started
                if not (isinstance(move_rc, (tuple, list)) and len(move_rc) == 2
                        and 0 <= move_rc[0] < n and 0 <= move_rc[1] < n
                        and board[move_rc[0], move_rc[1]] == 0):
                    raise ActorError(f"B1 returned illegal move: {move_rc!r}")
                action = move_rc[0] * 15 + move_rc[1]
                search_info = {"algorithm": "B1", "elapsed_s": elapsed}
            else:
                model_id = mover["model_id"]
                adapter = ctx.adapter(model_id)
                temperature = search_cfg.get("temperature", 0.0)
                if ply >= search_cfg.get("temperature_moves", 0):
                    temperature = 0.0
                remaining = None
                if deadline is not None:
                    remaining = max(0.0, deadline - time.perf_counter())
                configured = search_cfg.get("time_limit_s", 0.0) or 0.0
                limit = configured if remaining is None else min(
                    configured or remaining, remaining)
                result = search(
                    board, current, n, k, adapter,
                    simulations=search_cfg.get("simulations", 64),
                    c_puct=search_cfg.get("c_puct", 1.5),
                    dirichlet_alpha=search_cfg.get("dirichlet_alpha", 0.0),
                    dirichlet_epsilon=search_cfg.get("dirichlet_epsilon", 0.0),
                    temperature=temperature,
                    max_nodes=search_cfg.get("max_nodes", 20000),
                    time_limit_s=limit,
                    rng=rng, add_noise=True,
                    tactical_checks=search_cfg.get('tactical_checks',True),
                    opponent_reply=ctx.b1_reply if folded else None,
                    batch_eval=bool(search_cfg.get("batch_eval", False)),
                    batch_leaves=int(search_cfg.get("batch_eval_leaves", 8)))
                action = result.action
                pi = result.pi
                kind = "search_pi" if pi is not None else "none"
                elapsed = result.elapsed_s
                sims_total += result.simulations_done
                search_info = {"algorithm": "PUCT", "simulations": result.simulations_done,
                               "decision": result.decision, "complete": result.complete,
                               "elapsed_s": elapsed, **result.stats}

                if (folded and record and len(advice)<search_cfg.get('teacher_advice_max',4)
                        and (deadline is None or deadline-time.perf_counter() >= ctx.b1_time_limit_s)
                        and rng.random()<search_cfg.get('teacher_advice_probability',0.)):
                    remaining=None if deadline is None else max(0.,deadline-time.perf_counter())
                    teacher_move=ctx.b1_reply(board,current,n,k,last_move,remaining)
                    target=teacher_move[0]*15+teacher_move[1]
                    teacher_pi=np.zeros(225,dtype=np.float32);teacher_pi[target]=1.
                    advice.append(make_sample(
                        n=n,k=k,game_id=spec.game_id,opening_family=spec.opening_family,
                        ply=ply+1,current_player=current,state=state_before,mask=mask,
                        action=target,pi=teacher_pi,z=None,policy_target_kind='teacher_action',
                        source='teacher',self_version=spec.self_version,opp_version='B1',teacher_id='B1',
                        model_lag=spec.model_lag,search={'origin':'visited_state_advice','value_semantics':'none'},seed=spec.seed))

            if deadline is not None and time.perf_counter() >= deadline:
                raise SearchDeadline('game budget exhausted during move computation')
            r, c = action_to_rc(action)
            if record:
                if teacher:
                    pi = np.zeros(225, dtype=np.float32)
                    pi[action] = 1.0
                    kind = "teacher_action"
                pending.append({
                    "state": state_before, "mask": mask.copy(), "action": action,
                    "pi": pi, "kind": kind, "ply": ply + 1,
                    "current_player": current, "elapsed": elapsed,
                    "search_info": search_info,
                })
            status = _apply(board, r, c, current, n, k)
            if deadline is not None and time.perf_counter() >= deadline:
                raise SearchDeadline('game budget exhausted before move completion')
            history.append({"move_no": ply + 1, "player": current, "move": [r, c],
                            "elapsed_s": elapsed, "search_info": search_info})
            ply += 1
            last_move = (r, c)
            if status == "win":
                winner = current
                break
            if status == "full":
                winner = 0
                break
            current = opponent_of(current)
    except Exception as exc:  # noqa: BLE001 - 转为可诊断故障记录
        if isinstance(exc, SearchDeadline) or (deadline is not None and time.perf_counter() >= deadline):
            return [], {"game_id": spec.game_id, "fault": "budget_exhausted",
                        "truncated": True, "moves": ply, "history": history,
                        "n": n, "k": k, "opponent_kind": spec.opponent_kind}
        return [], {"game_id": spec.game_id, "fault": repr(exc), "moves": ply,
                    "history": history, "n": n, "k": k,
                    "opponent_kind": spec.opponent_kind}

    samples = []
    for item in pending:
        if teacher:
            z = None
        else:
            z = 0.0 if winner == 0 else (1.0 if winner == item["current_player"] else -1.0)
        opp_player = opponent_of(item["current_player"])
        opp_version = str(spec.player_specs[opp_player]["model_id"])
        if spec.opponent_kind == "self" and not teacher:
            opp_version = spec.self_version
        if item.get("origin") == "opening":
            search_meta = {"algorithm": "opening",
                           "value_semantics": "fixed_b1/v2" if folded else "alternating/v1"}
        else:
            search_meta = {"simulations": search_cfg.get("simulations"),
                           "time_limit_s": search_cfg.get("time_limit_s", 0.0),
                           "c_puct": search_cfg.get("c_puct"),
                           "dirichlet_alpha": search_cfg.get("dirichlet_alpha"),
                           "dirichlet_epsilon": search_cfg.get("dirichlet_epsilon"),
                           "value_semantics": "fixed_b1/v2" if folded else "alternating/v1"}
        sample = make_sample(
            n=n, k=k, game_id=spec.game_id, opening_family=spec.opening_family,
            ply=item["ply"], current_player=item["current_player"],
            state=item["state"], mask=item["mask"], action=item["action"],
            pi=item["pi"], z=z, policy_target_kind=item["kind"],
            source=source,
            self_version=spec.self_version,
            opp_version=opp_version,
            teacher_id="B1" if teacher else None, model_lag=spec.model_lag,
            search=search_meta,
            seed=spec.seed)
        samples.append(sample)
    samples.extend(advice)
    outcome = {"game_id": spec.game_id, "fault": None, "winner": winner,
               "reason": ("ply_cap" if capped else
                          ("board_full" if winner == 0 else "win")),
               "moves": ply, "n": n, "k": k,
               "opponent_kind": spec.opponent_kind, "teacher_mode": teacher,
               "samples": len(samples), "teacher_advice_positions":len(advice),"simulations": sims_total,
               "history": history}
    return samples, outcome


def run_job(ctx: ActorContext, specs, *, seed, deadline=None):
    """顺序执行一组对局；返回 (samples, outcomes, completed_games)。

    预算耗尽时停止启动新对局；剩余未运行的对局不计入 outcomes。
    """
    rng = np.random.default_rng(seed)
    all_samples = []
    outcomes = []
    completed = 0
    for spec in specs:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        samples, outcome = play_game(ctx, spec, rng, deadline=deadline)
        all_samples.extend(samples)
        outcomes.append(outcome)
        completed += 1
    return all_samples, outcomes, completed


# ---------------------------------------------------------------- 进程 actor

def _actor_process(worker_id, req_q, res_q, ready_q, cfg):
    try:
        device = cfg.get("actor_device", "cpu")
        if cfg.get("inference_endpoint") is not None:
            # 共享推理：actor 不接触 torch，省内存与启动时间（numpy 即可）。
            from .inference_server import RemoteRegistry, RemoteEvaluator
            registry = RemoteRegistry()
            evaluator = RemoteEvaluator(registry, cfg["inference_endpoint"])
        else:
            import torch
            from .evaluator import Evaluator, ModelRegistry
            torch.set_num_threads(int(cfg.get("actor_torch_threads", 1)))
            registry = ModelRegistry(device=device)
            evaluator = Evaluator(registry, cache_size=100000,
                                  max_batch=cfg.get("inference_batch", 8))
        b1_class = load_b1_class(cfg["b1_path"])
        ctx = ActorContext(registry=registry, evaluator=evaluator, b1_class=b1_class,
                           run_id=cfg["run_id"], search=cfg["search"],
                           b1_time_limit_s=cfg.get("b1_time_limit_s", 0.1),
                           device=device,
                           torch_threads=int(cfg.get("actor_torch_threads", 1)))
    except BaseException as exc:  # noqa: BLE001
        ready_q.put({"ok": False, "error": repr(exc)})
        return
    ready_q.put({"ok": True})
    while True:
        job = req_q.get()
        if job is None:
            return
        try:
            budget = job.get("budget_s")
            deadline = None if budget is None else time.perf_counter() + max(0.0, budget)
            if cfg.get("inference_endpoint") is not None:
                evaluator.deadline = deadline
            if job.get("kind") == "eval_game":
                # 配对评估的单局任务：无温度、无噪声，语义与 evaluation.play_eval_game 一致。
                from .evaluation import play_eval_game
                game = job["game"]
                winner, fault = play_eval_game(
                    ctx, game["n"], game["k"], game["black"], game["white"],
                    None if game.get("opening_moves") else tuple(game["opening"]),
                    seed=game["seed"], search_cfg=game["search_cfg"],
                    deadline=deadline, opening_moves=game.get("opening_moves"))
                res_q.put({"job_id": job["job_id"], "ok": True,
                           "eval": {"winner": winner, "fault": fault}})
                continue
            samples, outcomes, completed = run_job(
                ctx, job["specs"], seed=job["seed"], deadline=deadline)
            entry = None
            if samples:
                entry = write_shard(job["shard_dir"], samples,
                                    name_hint=f"w{worker_id}-{job['job_id']}")
            res_q.put({"job_id": job["job_id"], "ok": True, "entry": entry,
                       "outcomes": outcomes, "completed": completed,
                       "requested": len(job["specs"]),
                       "checkpoint_id": job["checkpoint_id"]})
        except BaseException as exc:  # noqa: BLE001
            res_q.put({"job_id": job["job_id"], "ok": False, "error": repr(exc)})


class ActorWorker:
    """独立 spawn 进程；有界请求队列，带 job_id/deadline；可诊断退出。"""

    def __init__(self, worker_id, cfg, *, init_timeout_s=30.0):
        self.worker_id = worker_id
        self._ctx = mp.get_context("spawn")
        self.req_q = self._ctx.Queue(maxsize=cfg.get("bounded_queue", 64))
        self.res_q = self._ctx.Queue()
        self.ready_q = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_actor_process,
            args=(worker_id, self.req_q, self.res_q, self.ready_q, cfg), daemon=True)
        self._init_deadline = time.perf_counter() + init_timeout_s
        self._proc.start()
        self._ready_error = None
        while True:
            try:
                msg = self.ready_q.get(timeout=0.05)
                break
            except queue.Empty:
                if not self._proc.is_alive():
                    raise ActorError("actor process exited during init")
                if time.perf_counter() >= self._init_deadline:
                    self.shutdown()
                    raise ActorError("actor init timeout")
        if not msg["ok"]:
            self._ready_error = msg["error"]
            self.shutdown()
            raise ActorError(f"actor init failed: {msg['error']}")

    def alive(self):
        return self._proc.is_alive()

    def send(self, job):
        self.req_q.put(job)

    def recv(self, timeout_s=None):
        deadline = None if not timeout_s else time.perf_counter() + timeout_s
        while True:
            try:
                return self.res_q.get(timeout=0.05)
            except queue.Empty:
                if not self._proc.is_alive():
                    raise ActorError("actor process died while running job")
                if deadline and time.perf_counter() >= deadline:
                    raise ActorError("actor job timeout")

    def poll(self):
        """非阻塞取结果；无结果返回 None（用于动态派发评估单局）。"""
        try:
            return self.res_q.get_nowait()
        except queue.Empty:
            if not self._proc.is_alive():
                raise ActorError("actor process died while running job")
            return None

    def submit(self, job, *, timeout_s=None):
        self.send(job)
        return self.recv(timeout_s=timeout_s)

    def shutdown(self, timeout_s=0.5):
        try:
            self.req_q.put_nowait(None)
        except Exception:  # noqa: BLE001 - 队列可能已满/关闭
            pass
        self._proc.join(timeout_s)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(0.2)
        if self._proc.is_alive():
            self._proc.kill()
            self._proc.join(0.2)
        for q in (self.req_q, self.res_q, self.ready_q):
            q.cancel_join_thread()
            q.close()
