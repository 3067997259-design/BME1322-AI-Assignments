# -*- coding: utf-8 -*-
"""版本发布、采样、训练、评估调度（coordinator）。

调度语义（TRAINING_IMPLEMENTATION_PLAN.md §4/§5/§7，含启动前审计修复）：

- 有一个 accepted 版本（可靠回退/评估基线）和一个 live 训练快照（实际采样版本）。
  live 按 ``run.publish_interval`` 发布，滞后受 ``run.max_version_lag`` 限制；
  不会长期只采初始模型。
- 采样来源按 ``replay.source_weights`` 混合 self/matchup/teacher，并记录实际占比。
- 评估区分筛查与复核：明显变强或退化都会进入确认批次；确认阶段检查分规则与锚点。
- 回滚从最后 accepted 恢复网络/优化器/RNG/replay，并把失败分支分片移入 quarantine；
  keep 为空也会清空内存 replay。
- 恢复优先显式 checkpoint 路径；run 目录恢复使用 latest-live 指针，而非最大步数。
- 预算沿 coordinator/job/game/search/eval 传播；worker 超期可终止并回收。
- 训练前 ``learner.warmstart_steps`` 次使用 B1 教师动作做策略热身（价值头不训练）。
"""
from __future__ import annotations

import copy
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..gomoku_ai import BLACK, WHITE
from .actors import ActorContext, ActorWorker, GameSpec, ply_limit_for, run_job
from .checkpoints import (load_checkpoint, read_accepted, restore_rng_state,
                          rng_state, save_checkpoint, write_accepted)
from .config import resolve_rules
from .evaluation import (CONTINUE, HEALTH_ALERT, PROMOTE, ROLLBACK,
                         EvaluationStateMachine, PairResult, run_pair_eval, result_intervals)
from .evaluator import Evaluator, ModelRegistry
from .learner import Learner
from .network import build_network
from .opponents import HistoryEntry, OpponentPool, choose_self_side, load_b1_class
from .openings import draw_balanced_prefix
from .replay import ReplayBuffer
from .samples import write_shard


class CoordinatorError(RuntimeError):
    pass


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise CoordinatorError("cuda requested but not available")
    return name


class Coordinator:
    def __init__(self, cfg, *, run_dir=None, resume_from=None):
        if cfg.get('b1_stage') and getattr(self,'b1_semantics',None) != 'fixed-b1/v2':
            raise CoordinatorError('versioned B1 config must use b1-stage, not an unguarded coordinator')
        self.cfg = cfg
        self.rules = resolve_rules(cfg)
        self.run_dir = Path(run_dir or Path(cfg["run"]["runs_dir"]) / cfg["run"]["name"])
        self.shards_dir = self.run_dir / "shards"
        self.quarantine_dir = self.shards_dir / "quarantine"
        self.resume_from = Path(resume_from) if resume_from else None
        learner_device = cfg["learner"].get("device", "auto")
        if learner_device == "auto":
            learner_device = cfg["resources"].get("device", "auto")
        self.device = resolve_device(learner_device)
        self.actor_device = resolve_device(cfg["resources"].get("actor_device", "cpu"))
        torch.set_num_threads(int(cfg["learner"].get("torch_threads", 1)))
        self.rng = np.random.default_rng(cfg["run"]["seed"])
        self.audit = {"events": 0, "total_updates": 0, "total_positions": 0,
                      "total_games": 0, "total_simulations": 0,
                      "total_eval_games": 0, "rollbacks": 0, "promotions": 0,
                      "teacher_updates": 0, "truncated_games": 0}
        self.replay = ReplayBuffer(
            cfg["replay"]["capacity_positions"],
            default_source_weights=cfg["replay"].get("source_weights"),
            augment_d4=cfg["replay"].get("augment_d4", False))
        self.pool = OpponentPool(cfg["opponents"])
        self.pool.league_enabled = bool(cfg["league"]["enabled"])
        self.pool.league_keep_top_n = int(cfg["league"]["keep_top_n"])
        self.state_machine = EvaluationStateMachine(cfg["evaluation"])
        self.workers: list[ActorWorker] = []
        self.inference_server = None
        self.inference_stats = {}
        self.next_eval_update = int(cfg["evaluation"]["interval_updates"])
        self.accepted = None
        self.live = None
        self.net = None
        self.learner = None
        self.eval_registry = None
        self.eval_evaluator = None
        self.b1_class = None
        self._closed = False
        self._started_at = None
        self._last_checkpoint = None
        self._anchor_baseline = None
        self._anchor_baseline_accepted = None
        self._update_credit = 0.0
        self.publish_interval = max(1, min(int(cfg["run"].get("publish_interval", 1)),
                                           int(cfg["run"].get("max_version_lag", 4))))
        self.max_version_lag = int(cfg["run"].get("max_version_lag", 4))
        # 自对弈动力学修复（默认关闭，旧配置行为不变）：
        # balanced_openings 用 2/4 手平衡前缀替代空盘开局；ply_cap_factor>0 时按 n 换算手数上限。
        self.balanced_openings = bool(cfg["run"].get("balanced_openings", False))
        self.ply_cap_factor = float(cfg["run"].get("ply_cap_factor", 0.0) or 0.0)
        self.record_opening_samples = bool(cfg["run"].get("record_opening_samples", False))
        self.blocked_openings = set()

    # ---------------------------------------------------------------- setup
    def setup(self):
        self._started_at = time.perf_counter()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.b1_class = load_b1_class(self.cfg["opponents"]["b1_path"])
        self.eval_registry = ModelRegistry(device=self.device)
        self.eval_evaluator = Evaluator(
            self.eval_registry, cache_size=50000,
            max_batch=self.cfg["resources"]["inference_batch"])
        if self.resume_from is not None:
            self._resume()
        else:
            torch.manual_seed(int(self.cfg["run"]["seed"]))
            self.net = build_network(self.cfg["network"]).to(self.device)
            self.learner = Learner(self.net, self.cfg["learner"], device=self.device)
            entry = self._publish_initial()
            self._publish_live(entry)
            self._write_run_config()
        self._log_event("setup", device=self.device, actor_device=self.actor_device,
                        resume=bool(self.resume_from),
                        accepted=self.accepted, live=self.live)
        return self

    def _write_run_config(self):
        cfg = copy.deepcopy({k: v for k, v in self.cfg.items() if not k.startswith("_")})
        if isinstance(cfg.get("rules"), dict):
            cfg["rules"].pop("resolved", None)
        (self.run_dir / "config.json").write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    def _publish_initial(self):
        entry = save_checkpoint(
            self.run_dir, update=0, model=self.net, learner=self.learner,
            cfg=self.cfg, replay_index=[], opponent_manifest=self.pool.manifest(),
            evidence=None, parent=None, audit=dict(self.audit),
            metrics={"seed_initialization": True}, extra=self._extra_state())
        write_accepted(self.run_dir, entry)
        self.accepted = read_accepted(self.run_dir)
        self._last_checkpoint = entry
        self._log_event("initial_checkpoint", checkpoint_id=entry["checkpoint_id"])
        return entry

    def _extra_state(self):
        return {
            "generator": self.rng.bit_generator.state,
            "update_credit": self._update_credit,
            "next_eval_update": self.next_eval_update,
            "consecutive_rollbacks": self.state_machine.consecutive_rollbacks,
            "live": self.live,
            "anchor_baseline": self._anchor_baseline,
            "anchor_baseline_accepted": self._anchor_baseline_accepted,
            "pool": self.pool.manifest(),
        }

    def _publish_live(self, entry):
        self.live = {
            "checkpoint_id": entry["checkpoint_id"],
            "path": entry.get("path", str(Path(entry["dir"]) / "model.pt")),
            "dir": entry["dir"],
            "update": int(entry.get("update") or 0),
            "model_sha256": entry.get("model_sha256"),
        }
        from .checkpoints import _atomic_write_text
        _atomic_write_text(self.run_dir / "live.json",
                           json.dumps(self.live, ensure_ascii=False, indent=2))
        return self.live

    def _ensure_live_snapshot(self):
        """在采样前确保 live 快照存在且滞后不超过上限。"""
        lag = self.learner.updates - (self.live["update"] if self.live else -1)
        if self.live is not None and lag < self.publish_interval:
            return self.live
        entry = self._checkpoint(accept=False, metrics={"live_snapshot": True})
        self._log_event("live_published", checkpoint_id=entry["checkpoint_id"],
                        update=self.learner.updates)
        return self._publish_live(entry)

    def _resume(self):
        accepted = read_accepted(self.run_dir) or read_accepted(self.resume_from)
        if accepted is None:
            raise CoordinatorError("cannot resume: no accepted.json found")
        explicit = self._explicit_checkpoint(self.resume_from)
        if explicit is not None:
            source = explicit
            self._log_event("resume_explicit", checkpoint=str(source))
        else:
            live_path = self.run_dir / "live.json"
            if live_path.is_file():
                live = json.loads(live_path.read_text(encoding="utf-8"))
                source = Path(live["dir"])
                self.live = live
            else:
                source = Path(accepted["path"])
            self._log_event("resume_run_dir", checkpoint=str(source))
        payload = load_checkpoint(source)
        self.net = build_network(payload["model"]["arch"]).to(self.device)
        self.net.load_state_dict(payload["model"]["state_dict"])
        self.learner = Learner(self.net, self.cfg["learner"], device=self.device)
        state = payload.get("state") or {}
        if state.get("learner"):
            self.learner.load_state_dict(state["learner"])
        if state.get("rng"):
            restore_rng_state(state["rng"])
        extra = state.get("extra") or {}
        self._update_credit = float(extra.get('update_credit', 0.))
        if extra.get("generator"):
            self.rng.bit_generator.state = extra["generator"]
        if extra.get("next_eval_update"):
            self.next_eval_update = int(extra["next_eval_update"])
        if extra.get("consecutive_rollbacks") is not None:
            self.state_machine.consecutive_rollbacks = int(extra["consecutive_rollbacks"])
        if extra.get("anchor_baseline") is not None:
            self._anchor_baseline = float(extra["anchor_baseline"])
            self.cfg["evaluation"]["_anchor_baseline"] = self._anchor_baseline
            self._anchor_baseline_accepted = extra.get("anchor_baseline_accepted")
        for entry in state.get("replay_index", []):
            self._restore_shard(entry)
        manifest = extra.get("pool") or state.get("opponent_manifest") or {}
        self.pool = OpponentPool(self.cfg["opponents"])
        for raw in manifest.get("entries", []):
            self.pool.history.append(HistoryEntry(
                raw["checkpoint_id"], raw["path"], raw["sha256"],
                raw["n"], raw["k"], raw["created_update"]))
        self.audit.update({k: max(int(state.get("audit", {}).get(k, 0)), v)
                           for k, v in self.audit.items()})
        self.accepted = accepted
        self._last_checkpoint = {"checkpoint_id": payload["meta"].get("checkpoint_id"),
                                 "update": self.learner.updates,
                                 "model_sha256": payload["meta"].get("model_sha256"),
                                 "dir": str(source),
                                 "path": str(Path(source) / "model.pt")
                                 if source.is_dir() else str(source)}
        if self.live is None:
            self._publish_live(self._last_checkpoint)
        self._log_event("resumed", checkpoint_id=self._last_checkpoint["checkpoint_id"],
                        updates=self.learner.updates)

    @staticmethod
    def _explicit_checkpoint(path):
        if path is None:
            return None
        p = Path(path)
        if p.is_dir() and (p / "meta.json").is_file():
            return p
        if p.is_file() and p.suffix == ".pt":
            return p
        return None

    def _restore_shard(self, entry):
        for base in (self.shards_dir, self.quarantine_dir):
            path = base / entry["file"]
            if path.is_file():
                self.replay.add_shard(path, {"file": entry["file"],
                                             "sha256": entry["sha256"],
                                             "count": entry.get("count", 0)},
                                      checkpoint_id=entry.get("checkpoint_id"))
                return

    # ---------------------------------------------------------------- 运行
    def _elapsed(self):
        return time.perf_counter() - self._started_at if self._started_at else 0.0

    def remaining_budget(self):
        run = self.cfg["run"]
        rems = []
        if run["max_seconds"]:
            rems.append(run["max_seconds"] - self._elapsed())
        if run["max_wall_seconds"]:
            rems.append(run["max_wall_seconds"] - self._elapsed())
        if not rems:
            return None
        return max(0.0, min(rems))

    def budget_exhausted(self):
        run = self.cfg["run"]
        if run["max_updates"] and self.learner.updates >= run["max_updates"]:
            return True
        remaining = self.remaining_budget()
        return remaining is not None and remaining <= 0.0

    def run(self):
        if self._started_at is None:
            self.setup()
        try:
            self.start_workers()
            while not self.budget_exhausted():
                self._iteration()
            self._finalize()
        except BaseException:
            self._log_event("aborted", updates=self.learner.updates)
            raise
        finally:
            self.shutdown()
        return self.summary()

    def _remaining_deadline(self):
        remaining = self.remaining_budget()
        return None if remaining is None else time.perf_counter() + remaining

    def _iteration(self):
        warmstart = self.learner.updates < int(self.cfg["learner"]["warmstart_steps"])
        if warmstart:
            self._teacher_iteration()
        else:
            self._selfplay_iteration()
        remaining = self.remaining_budget()
        if (self.learner.updates >= self.next_eval_update
                and (remaining is None or remaining > 0)):
            self._evaluate_and_apply()
            remaining = self.remaining_budget()
            # Keep a cancelled evaluation due after resume.
            if remaining is None or remaining > 0:
                interval = int(self.cfg["evaluation"]["interval_updates"])
                self.next_eval_update = (self.learner.updates // interval + 1) * interval

    def _selfplay_iteration(self):
        self._ensure_live_snapshot()
        games = int(self.cfg["run"]["games_per_iteration"])
        specs = [self._make_game_spec(i) for i in range(games)]
        entries, outcomes, completed = self._collect(specs)
        for entry in entries:
            self.replay.add_shard(self.shards_dir / entry["file"], entry,
                                  checkpoint_id=self.live["checkpoint_id"])
        faults = [o for o in outcomes if o.get("fault")]
        truncated = [o for o in faults if o.get("truncated")]
        self.audit["total_games"] += len(outcomes)
        self.audit["truncated_games"] += len(truncated)
        self.audit["total_simulations"] += sum(
            int(o.get("simulations", 0)) for o in outcomes)
        self._append_games(outcomes)
        self._log_event("samples", shards=len(entries), games=len(outcomes),
                        completed=completed, requested=len(specs),
                        faults=len(faults), truncated=len(truncated),
                        positions=self.replay.total_positions)
        if not self._replay_ready():
            return
        positions = sum(e["count"] for e in entries)
        ratio = self.cfg['learner'].get('replay_ratio')
        if ratio is None:
            updates = max(1, positions // int(self.cfg['learner']['batch_size']))
        else:
            # Carry fractional batches instead of silently rounding every small
            # actor batch down. This credit is checkpointed and rollback-safe.
            self._update_credit += positions * ratio / int(self.cfg['learner']['batch_size'])
            updates = int(self._update_credit)
        for _ in range(updates):
            if self.budget_exhausted():
                break
            batch = self.replay.sample_batch(
                self.cfg["learner"]["batch_size"], self.rng,
                source_weights=self.cfg["replay"].get("source_weights"))
            metrics = self.learner.train_step(batch)
            if ratio is not None:self._update_credit -= 1.
            self.audit["total_updates"] += 1
            self.audit["total_positions"] += int(batch["states"].shape[0])
            if self.learner.updates % int(self.cfg["run"]["prints_every"]) == 0:
                self._log_event("update", sources=self._source_mix(batch), **metrics)
            self._enforce_version_lag()
        self._enforce_version_lag()

    def _enforce_version_lag(self):
        if self.live is None:
            return
        lag = self.learner.updates - self.live["update"]
        if lag > self.max_version_lag:
            self._log_event("version_lag_exceeded", lag=lag,
                            live=self.live["checkpoint_id"])
            self._ensure_live_snapshot()

    def _teacher_iteration(self):
        """B1 教师动作策略热身；价值头不参与。"""
        games = int(self.cfg["run"]["games_per_iteration"])
        specs = [self._make_teacher_spec(i) for i in range(games)]
        entries, outcomes, completed = self._collect(specs)
        for entry in entries:
            self.replay.add_shard(self.shards_dir / entry["file"], entry,
                                  checkpoint_id=self.accepted["checkpoint_id"])
        self._append_games(outcomes)
        teacher_positions = sum(e["count"] for e in entries)
        steps = 0
        batch_limit = max(1, teacher_positions // int(self.cfg["learner"]["batch_size"]))
        while (steps < batch_limit
               and self.learner.updates < int(self.cfg["learner"]["warmstart_steps"])
               and self.replay.source_counts().get("teacher", 0) > 0
               and not self.budget_exhausted()):
            batch = self.replay.sample_batch(
                self.cfg["learner"]["batch_size"], self.rng,
                source_weights={"teacher": 1.0})
            metrics = self.learner.warmstart_step(batch)
            self.audit["total_updates"] += 1
            self.audit["teacher_updates"] += 1
            steps += 1
        self._log_event("warmstart", games=len(outcomes), completed=completed,
                        shards=len(entries), teacher_positions=teacher_positions,
                        updates=steps, value_head_trained=False,
                        last_metrics=metrics if steps else None)
        if steps == 0:
            self._log_event("warmstart_stuck", teacher_positions=teacher_positions)

    def _make_teacher_spec(self, index):
        rule = self._pick_rule()
        n = rule["n"]
        return GameSpec(
            game_id=f"{self.cfg['run']['name']}-teacher-{self.audit['events']}-{index}",
            n=n, k=rule["k"], self_version="B1", self_path=None,
            player_specs={BLACK: {"kind": "b1", "model_id": "B1", "path": None},
                          WHITE: {"kind": "b1", "model_id": "B1", "path": None}},
            record_players=(BLACK, WHITE), opponent_kind="b1",
            opening_family=f"teacher-random-first-{n}",
            opening_move=(int(self.rng.integers(n)), int(self.rng.integers(n))),
            seed=int(self.rng.integers(2 ** 31)), model_lag=0,
            search=dict(self.cfg["search"]), teacher_mode=True)

    def _pick_rule(self):
        weights = np.array([r["weight"] for r in self.rules], dtype=float)
        return self.rules[int(self.rng.choice(len(self.rules), p=weights / weights.sum()))]

    def _replay_ready(self):
        threshold = min(int(self.cfg["replay"]["min_positions"]),
                        int(self.cfg["learner"]["batch_size"]))
        return self.replay.total_positions >= max(1, threshold)

    def _collect(self, specs):
        """通过 actor（进程内或 spawn 进程）执行 specs，返回 (entries, outcomes, completed)。"""
        deadline = self._remaining_deadline()
        job_timeout = float(self.cfg["resources"].get("job_timeout_s", 0.0) or 0.0)
        mode = self.cfg["resources"]["actor_mode"]
        if mode == "process":
            if not self.workers:
                raise CoordinatorError("process actor mode requires workers")
            chunks = [[] for _ in self.workers]
            for i, spec in enumerate(specs):
                chunks[i % len(self.workers)].append(spec)
            entries, outcomes, completed = [], [], 0
            pending = []
            for worker, chunk in zip(self.workers, chunks):
                if not chunk:
                    continue
                budget = None if deadline is None else max(0.0, deadline - time.perf_counter())
                if job_timeout:
                    budget = job_timeout if budget is None else min(budget, job_timeout)
                job = {"job_id": f"job-{self.audit['events']}-{worker.worker_id}",
                       "specs": chunk, "shard_dir": str(self.shards_dir),
                       "checkpoint_id": self.live["checkpoint_id"],
                       "seed": int(self.rng.integers(2 ** 31)),
                       "budget_s": budget}
                worker.send(job)
                pending.append((worker, budget))
            for worker, budget in pending:
                waiter = None if deadline is None else max(0.05, deadline - time.perf_counter())
                if job_timeout:
                    waiter = job_timeout if waiter is None else min(waiter, job_timeout)
                try:
                    resp = worker.recv(timeout_s=(waiter or 0.0) + 1.0 if waiter else None)
                except ActorError as exc:
                    worker.shutdown()
                    if worker in self.workers:
                        self.workers.remove(worker)
                    raise CoordinatorError(f"actor job failed: {exc}") from exc
                if not resp["ok"]:
                    raise CoordinatorError(f"actor job failed: {resp['error']}")
                if resp["entry"]:
                    entries.append(resp["entry"])
                outcomes.extend(resp["outcomes"])
                completed += int(resp.get("completed", 0))
            if self.inference_server is not None:
                self.inference_stats = self.inference_server.snapshot()
                self._log_event("inference", **self.inference_stats)
            return entries, outcomes, completed
        ctx = self._actor_context()
        samples, outcomes, completed = run_job(
            ctx, specs, seed=int(self.rng.integers(2 ** 31)), deadline=deadline)
        entry = None
        if samples:
            entry = write_shard(self.shards_dir, samples,
                                name_hint=f"it-{self.audit['events']}")
        return ([entry] if entry else []), outcomes, completed

    def _actor_context(self):
        registry = ModelRegistry(device=self.actor_device)
        evaluator = Evaluator(registry,
                              max_batch=self.cfg["resources"]["inference_batch"])
        return ActorContext(registry=registry, evaluator=evaluator,
                            b1_class=self.b1_class, run_id=self.cfg["run"]["name"],
                            search=self.cfg["search"],
                            b1_time_limit_s=self.cfg["search"].get("time_limit_s", 0.1)
                            or 0.1, device=self.actor_device,
                            torch_threads=int(self.cfg["learner"].get("torch_threads", 1)))

    def _make_game_spec(self, index):
        self._ensure_live_snapshot()
        rule = self._pick_rule()
        opponent = self.pool.sample(self._py_rng(),
                                    current_checkpoint_id=self.accepted["checkpoint_id"])
        self_version = self.live["checkpoint_id"]
        self_path = self.live["path"]
        if opponent["kind"] == "self":
            players = {BLACK: {"kind": "self", "model_id": self_version, "path": self_path},
                       WHITE: {"kind": "self", "model_id": self_version, "path": self_path}}
            record = (BLACK, WHITE)
        else:
            # 同源教练：学生执白概率可调（0.5 = 旧的严格交替），给较弱的白方更多练习。
            self_side = choose_self_side(self._py_rng(), self.pool.self_white_prob, index)
            opp_side = WHITE if self_side == BLACK else BLACK
            opp = {"kind": opponent["kind"],
                   "model_id": opponent.get("checkpoint_id") or opponent["kind"],
                   "path": opponent.get("path")}
            players = {self_side: {"kind": "self", "model_id": self_version,
                                   "path": self_path},
                       opp_side: opp}
            record = (self_side,)
        n = rule["n"]
        if self.balanced_openings:
            opening_moves, family = draw_balanced_prefix(n, rule["k"], self.rng,
                                                         self.blocked_openings)
        else:
            opening_moves, family = (), f"center{n}"
        return GameSpec(
            game_id=f"{self.cfg['run']['name']}-u{self.learner.updates}-g{self.audit['events']}-{index}",
            n=n, k=rule["k"], self_version=self_version, self_path=self_path,
            player_specs=players, record_players=record,
            opponent_kind=opponent["kind"],
            opening_family=family, opening_move=None,
            opening_moves=opening_moves,
            ply_limit=ply_limit_for(n, self.ply_cap_factor),
            record_opening=self.record_opening_samples,
            seed=int(self.rng.integers(2 ** 31)),
            model_lag=max(0, self.learner.updates - int(self.live["update"])),
            search=dict(self.cfg["search"]))

    def _py_rng(self):
        import random
        return random.Random(int(self.rng.integers(2 ** 31)))

    # ---------------------------------------------------------------- 评估
    def _eval_rules(self):
        names = self.cfg["rules"].get("eval_names")
        if names:
            out = []
            for key in names:
                n_s, k_s = key.lower().split("x")
                out.append({"n": int(n_s), "k": int(k_s),
                            "weight": float(self.cfg["rules"]["mix"].get(key, 1.0))})
            return out
        return [{"n": r["n"], "k": r["k"], "weight": r.get("weight", 1.0)} for r in self.rules]

    def _eval_search_cfg(self):
        cfg = dict(self.cfg["search"])
        cfg["simulations"] = int(cfg.get("eval_simulations", cfg["simulations"]))
        time_limit = float(self.cfg["evaluation"].get("eval_time_limit_s", 0.0))
        remaining = self.remaining_budget()
        if remaining is not None:
            time_limit = min(time_limit or remaining, remaining)
        cfg["time_limit_s"] = time_limit
        return cfg

    def _eval_context(self):
        return ActorContext(registry=self.eval_registry, evaluator=self.eval_evaluator,
                            b1_class=self.b1_class, run_id=self.cfg["run"]["name"],
                            search=self._eval_search_cfg(),
                            b1_time_limit_s=self.cfg["search"].get("time_limit_s", 0.1) or 0.1,
                            device=self.device)

    # ---------------------------------------------------------------- 并行评估
    def _eval_runner(self):
        """评估单局派发器；需要已启动 worker 与共享推理服务，否则返回 None（顺序回退）。"""
        if not self.workers or self.inference_server is None:
            return None

        def run(games, deadline):
            return self._run_eval_games(games, deadline)

        return run

    def _run_eval_games(self, games, deadline):
        """动态派发评估单局到空闲 worker；返回与 games 同序的 (winner, fault)。

        同一局内模型/种子与顺序评估一致；并行只改变执行时序。超期后不再派发新局，
        在途对局因自身 deadline 检查快速返回 exhausted；响应队列必须全部清空，
        否则残留响应会污染后续 self-play 作业。
        """
        results = [None] * len(games)
        pending = list(range(len(games)))
        inflight = {}

        def send_next(worker):
            if not pending:
                return False
            if deadline is not None and time.perf_counter() >= deadline:
                return False
            idx = pending.pop(0)
            remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
            worker.send({"kind": "eval_game", "game": games[idx],
                         "job_id": f"eval-{worker.worker_id}-{idx}",
                         "budget_s": remaining})
            inflight[worker] = idx
            return True

        hard_end = None if deadline is None else deadline + 30.0
        for worker in self.workers:
            send_next(worker)
        while inflight:
            progressed = False
            for worker in list(inflight):
                try:
                    msg = worker.poll()
                except ActorError as exc:
                    worker.shutdown()
                    if worker in self.workers:
                        self.workers.remove(worker)
                    raise CoordinatorError(f"eval worker failed: {exc}") from exc
                if msg is None:
                    continue
                idx = inflight.pop(worker)
                if not msg.get("ok"):
                    raise CoordinatorError(f"eval game failed: {msg.get('error')}")
                results[idx] = (msg["eval"]["winner"], msg["eval"]["fault"])
                progressed = True
                send_next(worker)
            if not progressed:
                if hard_end is not None and time.perf_counter() >= hard_end:
                    raise CoordinatorError("eval workers did not return after deadline")
                time.sleep(0.002)
        for i, r in enumerate(results):
            if r is None:
                results[i] = (None, {"side": BLACK, "error": "eval_budget_exhausted"})
        if self.inference_server is not None:
            self.inference_stats = self.inference_server.snapshot()
        return results

    def _register_candidate(self):
        snapshot = copy.deepcopy(self.net).to(self.device).eval()
        model_id = f"candidate-u{self.learner.updates}"
        self.eval_registry.register(model_id, snapshot)
        return {"kind": "net", "model_id": model_id, "path": None}

    def evaluate(self, screen=True):
        deadline = self._remaining_deadline()
        ev = self.cfg["evaluation"]
        openings = ev["screen_openings"] if screen else ev["confirm_openings"]
        seed = int(self.rng.integers(2 ** 31))
        runner = self._eval_runner()
        if runner is None:
            # 无 worker：保持主进程顺序评估（测试/smoke/非共享推理）。
            ctx = self._eval_context()
            candidate = self._register_candidate()
            accepted = {"kind": "net", "model_id": f"accepted-{self.accepted['checkpoint_id']}",
                        "path": self.accepted["path"]}
            self.eval_registry.load(self.accepted["path"], model_id=accepted["model_id"])
        else:
            # 并行：candidate 落一个检查点文件供 worker 按路径加载。
            ctx = None
            entry = self._checkpoint(accept=False, metrics={"eval_candidate": True})
            candidate = {"kind": "net", "model_id": entry["checkpoint_id"],
                         "path": entry["path"]}
            accepted = {"kind": "net", "model_id": self.accepted["checkpoint_id"],
                        "path": self.accepted["path"]}
        anchor = {"kind": "b1", "model_id": "B1", "path": None}
        candidate_result = run_pair_eval(
            ctx, rules=self._eval_rules(), candidate=candidate, opponent=accepted,
            openings_per_rule=openings, search_cfg=self._eval_search_cfg(),
            seed=seed, deadline=deadline, runner=runner)
        anchor_result = run_pair_eval(
            ctx, rules=self._eval_rules(), candidate=candidate, opponent=anchor,
            openings_per_rule=max(1, openings // 2),
            search_cfg=self._eval_search_cfg(), seed=seed, deadline=deadline, runner=runner)
        # Recompute accepted on exactly the same seed/openings as this anchor batch.
        accepted_vs_anchor = run_pair_eval(
            ctx, rules=self._eval_rules(), candidate=accepted, opponent=anchor,
            openings_per_rule=max(1, openings // 2),
            search_cfg=self._eval_search_cfg(), seed=seed, deadline=deadline, runner=runner)
        self._anchor_baseline = accepted_vs_anchor.score
        self._anchor_baseline_accepted = self.accepted["checkpoint_id"]
        ev["_anchor_baseline"] = self._anchor_baseline
        self.audit["total_eval_games"] += (candidate_result.games + anchor_result.games
                                          + accepted_vs_anchor.games)
        def evidence(result):
            return {"score":result.score,"games":result.games,
                    "wins":result.wins,"losses":result.losses,
                    "draws":result.draws,"faults":result.faults,
                    "fault_details":result.fault_details,"truncated":result.truncated,
                    "elapsed_s":result.elapsed_s,"pair_scores":result.pair_scores,
                    "per_rule":{str(k):v for k,v in result.per_rule.items()},
                    "rule_weights":{str(k):v for k,v in result.rule_weights.items()},
                    "color_detail":result.color_detail,"intervals":result_intervals(result,ev)}
        self._log_event("evaluation_evidence", phase="screen" if screen else "confirm",
                        seed=seed, update=self.learner.updates,
                        candidate=candidate, accepted=accepted, search=self._eval_search_cfg(),
                        candidate_result=evidence(candidate_result),
                        anchor_result=evidence(anchor_result),
                        accepted_anchor=evidence(accepted_vs_anchor))
        # The baseline is part of the same health gate as candidate vs B1.
        anchor_result.faults += accepted_vs_anchor.faults
        anchor_result.fault_details.extend(accepted_vs_anchor.fault_details)
        anchor_result.truncated |= accepted_vs_anchor.truncated
        return candidate_result, anchor_result

    def _evaluate_and_apply(self):
        accepted_id = self.accepted["checkpoint_id"]
        candidate_result, anchor_result = self.evaluate(screen=True)
        self._log_event("screening", score=candidate_result.score,
                        anchor=anchor_result.score, faults=candidate_result.faults,
                        truncated=candidate_result.truncated,
                        pair_scores=candidate_result.pair_scores,
                        accepted=accepted_id)
        decision, reason = self.state_machine.on_screen(candidate_result, anchor_result)
        self._log_event("screening_decision", decision=decision, reason=reason)
        if decision == HEALTH_ALERT:
            raise CoordinatorError(
                f"evaluation health alert (implementation fault): {candidate_result.fault_details}")
        if decision != "confirm":
            return
        if self.accepted["checkpoint_id"] != accepted_id:
            self._log_event("stale_eval_dropped", accepted=self.accepted["checkpoint_id"])
            return
        confirm_result, confirm_anchor = self.evaluate(screen=False)
        self._log_event("confirming", score=confirm_result.score,
                        anchor=confirm_anchor.score, faults=confirm_result.faults,
                        truncated=confirm_result.truncated,
                        rule_scores=confirm_result.rule_scores(),
                        accepted=self.accepted["checkpoint_id"])
        if self.accepted["checkpoint_id"] != accepted_id:
            self._log_event("stale_eval_dropped", accepted=self.accepted["checkpoint_id"])
            return
        decision, reason = self.state_machine.on_confirm(confirm_result, confirm_anchor)
        self._log_event("confirm_decision", decision=decision, reason=reason)
        if decision == PROMOTE:
            self._promote(confirm_result)
        elif decision == ROLLBACK:
            self._rollback(confirm_result)
        elif decision == HEALTH_ALERT:
            raise CoordinatorError(
                f"confirmation health alert: {confirm_result.fault_details}")

    def _promote(self, result):
        self.audit["promotions"] += 1
        entry = self._checkpoint(accept=True, metrics={
            "candidate_score": result.score, "games": result.games})
        self._publish_live(entry)
        rule = self._eval_rules()[0]
        self.pool.add_history(
            HistoryEntry(entry["checkpoint_id"], entry["path"], entry["model_sha256"],
                         rule["n"], rule["k"], self.learner.updates),
            update_step=self.learner.updates)
        self._log_event("promoted", checkpoint_id=entry["checkpoint_id"],
                        score=result.score)

    def _rollback(self, result):
        self.audit["rollbacks"] += 1
        self._log_event("rollback", score=result.score,
                        accepted=self.accepted["checkpoint_id"])
        payload = load_checkpoint(self.accepted["path"])
        self.net.load_state_dict(payload["model"]["state_dict"])
        state = payload.get("state") or {}
        if state.get("learner"):
            self.learner.load_state_dict(state["learner"])
        if state.get("rng"):
            restore_rng_state(state["rng"])
        extra = state.get("extra") or {}
        self._update_credit = float(extra.get('update_credit', 0.))
        if extra.get("generator"):
            self.rng.bit_generator.state = extra["generator"]
        # 先按 accepted 索引重建 replay（keep 为空也清空），再隔离被移除分片
        keep = {e["sha256"] for e in (state.get("replay_index") or [])}
        dropped = self.replay.retain_only(keep)
        self.replay.quarantine_files(dropped, self.quarantine_dir)
        # Capacity eviction may have removed accepted shards from memory.
        # Restore the complete checkpoint index, not only its surviving subset.
        for entry in state.get("replay_index", []):
            self._restore_shard(entry)
        self.eval_evaluator.clear_cache()
        self.live = None
        self._log_event("rollback_done", dropped=len(dropped),
                        positions=self.replay.total_positions,
                        accepted=self.accepted["checkpoint_id"])
        if (self.state_machine.consecutive_rollbacks
                >= self.cfg["evaluation"]["max_consecutive_rollbacks"]):
            raise CoordinatorError(
                "consecutive rollback limit reached; stopping for diagnosis")

    # ---------------------------------------------------------------- 收尾
    def _checkpoint(self, *, accept, metrics=None):
        entry = save_checkpoint(
            self.run_dir, update=self.learner.updates, model=self.net,
            learner=self.learner, cfg=self.cfg,
            replay_index=self.replay.snapshot_index(),
            opponent_manifest=self.pool.manifest(),
            evidence=metrics, parent=(self.accepted or {}).get("checkpoint_id"),
            audit=dict(self.audit), metrics=metrics or {},
            extra=self._extra_state())
        if accept:
            write_accepted(self.run_dir, entry)
            self.accepted = read_accepted(self.run_dir)
        self._last_checkpoint = entry
        return entry

    def _finalize(self):
        entry = self._checkpoint(accept=False, metrics={"final": True})
        self._publish_live(entry)
        self._log_event("finalized", checkpoint_id=entry["checkpoint_id"],
                        updates=self.learner.updates,
                        positions=self.replay.total_positions)

    def start_workers(self):
        if self.workers:
            return
        mode = self.cfg["resources"]["actor_mode"]
        if mode != "process":
            return
        # 子进程数值库默认按全部逻辑核建线程池；actor 只做小数组运算，单线程可
        # 显著降低每进程提交内存（Windows 页面文件受限时的启动失败来源）并减少
        # 上下文切换。只影响随后 spawn 的子进程；主进程已加载的库不受影响。
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(key, "1")
        resources = self.cfg["resources"]
        if resources.get("inference_mode", "local") == "shared":
            from .inference_server import InferenceServer
            self.inference_server = InferenceServer(
                int(resources["max_actors"]), device=self.actor_device,
                batch=int(resources["inference_batch"]),
                cuda_graphs=resources.get("inference_cuda_graphs", False),
                wait_ms=float(resources.get("inference_wait_ms", 0.)),
                queue_size=int(resources["bounded_queue"]),
                timeout_s=float(resources.get("inference_timeout_s", 15.)),
                init_timeout_s=float(resources["actor_init_timeout_s"]))
        base = {
            "run_id": self.cfg["run"]["name"],
            "b1_path": self.cfg["opponents"]["b1_path"],
            "search": self.cfg["search"],
            "inference_batch": self.cfg["resources"]["inference_batch"],
            "bounded_queue": self.cfg["resources"]["bounded_queue"],
            "b1_time_limit_s": self.cfg["search"].get("time_limit_s", 0.1) or 0.1,
            "actor_device": self.actor_device,
            "actor_torch_threads": int(self.cfg["resources"].get("actor_torch_threads", 1)),
        }
        for wid in range(int(self.cfg["resources"]["max_actors"])):
            worker_cfg = dict(base)
            if self.inference_server is not None:
                worker_cfg["inference_endpoint"] = self.inference_server.endpoint(wid)
                worker_cfg["actor_device"] = "cpu"
            self.workers.append(ActorWorker(
                wid, worker_cfg, init_timeout_s=self.cfg["resources"]["actor_init_timeout_s"]))
        self._log_event("actors_started", count=len(self.workers),
                        device=self.actor_device)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        for worker in self.workers:
            try:
                worker.shutdown()
            except Exception:  # noqa: BLE001
                pass
        self.workers = []
        if self.inference_server is not None:
            self.inference_server.shutdown()
            self.inference_server = None

    def summary(self):
        return {
            "run_dir": str(self.run_dir),
            "device": self.device,
            "actor_device": self.actor_device,
            "inference": dict(self.inference_stats),
            "updates": self.learner.updates if self.learner else 0,
            "positions": self.replay.total_positions,
            "accepted": self.accepted,
            "live": self.live,
            "audit": dict(self.audit),
            "last_checkpoint": self._last_checkpoint,
            "elapsed_s": self._elapsed(),
        }

    # ---------------------------------------------------------------- 事件
    def _append_games(self, outcomes):
        if not outcomes:
            return
        with open(self.run_dir / "games.jsonl", "a", encoding="utf-8") as fh:
            for outcome in outcomes:
                fh.write(json.dumps(_jsonable(outcome), ensure_ascii=False) + "\n")

    def _source_mix(self, batch):
        counts = {}
        for meta in batch.get("meta", []):
            src = meta.get("source", "?")
            counts[src] = counts.get(src, 0) + 1
        return counts

    def _log_event(self, kind, **fields):
        self.audit["events"] += 1
        record = {"seq": self.audit["events"],
                  "at": datetime.now(timezone.utc).isoformat(), "kind": kind,
                  **{k: _jsonable(v) for k, v in fields.items()}}
        with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- 双循环接口
    def cleanup_history_pool(self):
        """后台双循环清理接口：本阶段默认关闭，不实现复杂联赛。"""
        if not self.cfg["league"]["enabled"]:
            raise CoordinatorError("league cleanup is disabled by config")
        raise NotImplementedError("league cleanup is a later extension")


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)
