# -*- coding: utf-8 -*-
"""训练命令行入口：doctor / smoke / benchmark / train。

从仓库根目录运行，例如：

    python -m assignment1.training.cli doctor --config assignment1/configs/training/smoke.json
    python -m assignment1.training.cli smoke  --config assignment1/configs/training/smoke.json
    python -m assignment1.training.cli benchmark --config assignment1/configs/training/mixed.json --max-seconds 120
    python -m assignment1.training.cli train  --config assignment1/configs/training/mixed.json --dry-run
    python -m assignment1.training.cli train  --config assignment1/configs/training/mixed.json --max-updates 50 --max-seconds 600
    python -m assignment1.training.cli train  --resume <checkpoint-or-run-dir> --max-updates 10 --max-seconds 120
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p):
    p = Path(p)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def _load_torch():
    try:
        import torch  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _device_report(requested="auto"):
    import torch
    cuda = torch.cuda.is_available()
    device = requested
    if device == "auto":
        device = "cuda" if cuda else "cpu"
    info = {"torch": torch.__version__, "cuda_available": bool(cuda),
            "device_selected": device, "cuda_device_count": torch.cuda.device_count()}
    if cuda:
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return info


# ---------------------------------------------------------------- doctor

def cmd_doctor(args):
    from .config import load_config, ConfigError
    report = {
        "command": "doctor",
        "status": "unknown",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "torch_available": _load_torch(),
    }
    slim = os.environ.get("CUDA_VISIBLE_DEVICES")
    if slim:
        report["CUDA_VISIBLE_DEVICES"] = slim
    disk = shutil.disk_usage(str(REPO_ROOT))
    report["disk_free_bytes"] = disk.free
    report["disk_total_bytes"] = disk.total
    blockers, warnings = [], []
    if report["torch_available"]:
        report["device"] = _device_report("auto")
        if not report["device"]["cuda_available"]:
            warnings.append("GPU 不可用：仅完成 CPU 正确性/联调验收，GPU 启动性能未验收")
        try:
            import torch
            x = torch.randn(2, 5, 15, 15)
            report["tensor_test"] = _tensor_fwd_bwd(x)
        except Exception as exc:  # noqa: BLE001
            blockers.append(f"tensor forward/backward failed: {exc!r}")
    else:
        blockers.append("PyTorch 未安装：无法运行网络/PUCT 训练（见 requirements-training.txt）")
    if args.config:
        try:
            cfg = load_config(args.config)
            report["config"] = {"source": cfg.get("_source"),
                                "rules": cfg["rules"]["mix"],
                                "run": cfg["run"]["name"]}
            b1 = resolve_path(cfg["opponents"]["b1_path"])
            report["b1_path"] = str(b1)
            if not b1.is_file():
                blockers.append(f"B1 AI path not found: {b1}")
        except ConfigError as exc:
            blockers.append(f"config invalid: {exc}")
    report["blockers"] = blockers
    report["warnings"] = warnings
    report["status"] = "ok" if not blockers else "blocked"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not blockers else 2


def _tensor_fwd_bwd(x):
    import torch
    from .network import build_network
    model = build_network({"channels": 16, "blocks": 1, "groups": 4, "value_hidden": 32})
    model.train()
    logits, value = model(x)
    loss = logits.sum() * 0.0 + value.sum() * 0.0
    loss.backward()
    grads = [p.grad is not None for p in model.parameters()]
    return {"forward_shapes": [list(logits.shape), list(value.shape)],
            "params": int(sum(p.numel() for p in model.parameters())),
            "all_params_have_grad": bool(all(grads))}


# ---------------------------------------------------------------- dry-run

def dry_run(cfg, *, run_dir=None):
    """只校验配置、设备、路径、磁盘与任务覆盖，不采样/不更新。"""
    from .config import load_config, ConfigError
    from .evaluator import Evaluator, ModelRegistry
    from .network import build_network
    from .opponents import load_b1_class
    import torch

    checks = {"config": cfg.get("_source"), "task_coverage": {},
              "paths": {}, "device": _device_report(cfg["learner"].get("device", "auto")),
              "blockers": []}
    # 任务覆盖：训练混合中的每个 NxK 都有合法评估覆盖
    eval_names = cfg["rules"].get("eval_names") or []
    mix_keys = list(cfg["rules"]["mix"])
    checks["task_coverage"] = {"train": mix_keys, "eval": eval_names,
                               "eval_covers_train": all(k in eval_names for k in mix_keys)}
    for key, path in {"b1_path": cfg["opponents"]["b1_path"]}.items():
        p = resolve_path(path)
        checks["paths"][key] = str(p)
        if not p.is_file():
            checks["blockers"].append(f"{key} not found: {p}")
    rd = Path(run_dir or (Path(cfg["run"]["runs_dir"]) / cfg["run"]["name"]))
    checks["run_dir"] = str(rd)
    checks["disk_free_bytes"] = shutil.disk_usage(str(REPO_ROOT)).free
    try:
        model = build_network(cfg["network"])
        device = checks["device"]["device_selected"]
        model.to(device)
        x = torch.randn(1, 5, 15, 15, device=device)
        logits, value = model(x)
        checks["model_forward_ok"] = True
        checks["model_params"] = int(sum(p.numel() for p in model.parameters()))
        checks["device_ok"] = True
    except Exception as exc:  # noqa: BLE001
        checks["model_forward_ok"] = False
        checks["blockers"].append(f"model forward failed: {exc!r}")
    checks["ok"] = not checks["blockers"] and checks.get("model_forward_ok", False)
    return checks


def _find_run_dir(path):
    p = Path(path)
    candidates = [p] + list(p.parents)[:4]
    for base in candidates:
        if (base / "config.json").is_file() or (base / "accepted.json").is_file():
            return base
    return p if p.is_dir() else p.parent


def cmd_train(args):
    from .config import load_config
    from .coordinator import Coordinator
    run_dir = Path(args.run_dir) if args.run_dir else None
    if args.config:
        cfg = load_config(args.config)
    elif args.resume:
        run_dir = run_dir or _find_run_dir(args.resume)
        cfg_path = run_dir / "config.json"
        if not cfg_path.is_file():
            raise SystemExit(f"no config.json in run dir {run_dir}; pass --config explicitly")
        cfg = load_config(cfg_path)
    else:
        raise SystemExit("--config is required unless --resume points at a run with config.json")
    if args.resume:
        run_dir = run_dir or _find_run_dir(args.resume)
    if run_dir is None:
        run_dir = Path(cfg['run']['runs_dir'])/cfg['run']['name']
    if (run_dir / 'B1_STAGE.json').exists():
        raise SystemExit('guarded B1 stage must resume with b1-stage, not train')
    if args.resume and (run_dir / "teacher-dataset" / "manifest.json").exists():
        report_path = run_dir / "TEACHER_REPORT.json"
        report = json.loads(report_path.read_text(encoding="utf8")) if report_path.exists() else {}
        if report.get("status") != "ready_for_selfplay":
            raise SystemExit("behavior cloning incomplete; resume with the teacher command first")
    if args.max_updates is not None:
        cfg["run"]["max_updates"] = args.max_updates
    if args.max_seconds is not None:
        cfg["run"]["max_seconds"] = args.max_seconds
        cfg["run"]["max_wall_seconds"] = 0.0
    if args.dry_run:
        report = dry_run(cfg, run_dir=run_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 2
    coord = Coordinator(cfg, run_dir=run_dir, resume_from=args.resume)
    summary = coord.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


# ---------------------------------------------------------- behavior cloning

def cmd_teacher(args):
    from .config import load_config
    from .coordinator import Coordinator
    from .behavior_cloning import run_teacher
    if args.resume:
        run_dir = Path(args.run_dir) if args.run_dir else _find_run_dir(args.resume)
        cfg = load_config(args.config or run_dir / "config.json")
    else:
        if not args.config:
            raise SystemExit("teacher requires --config or --resume")
        cfg = load_config(args.config)
        run_dir = Path(args.run_dir) if args.run_dir else Path(cfg["run"]["runs_dir"])/cfg["run"]["name"]
        if (run_dir / "live.json").exists():
            raise SystemExit("teacher run already exists; use --resume")
    if (run_dir / 'B1_STAGE.json').exists():
        raise SystemExit('guarded B1 stage must resume with b1-stage, not teacher')
    if args.max_seconds is not None:cfg["run"]["max_seconds"] = args.max_seconds
    if args.max_updates is not None:cfg["run"]["max_updates"] = args.max_updates
    coord = Coordinator(cfg,run_dir=run_dir,resume_from=args.resume).setup()
    try:
        report = run_teacher(coord,games_per_rule=args.teacher_games)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0 if report["status"] == "ready_for_selfplay" else 3
    finally:coord.shutdown()


def cmd_b1_stage(args):
    from .config import load_config
    from .b1_stage import B1Stage
    if args.resume:
        if args.seed_checkpoint:
            raise SystemExit('--seed-checkpoint is weight-only initialization for a new run, incompatible with --resume')
        run_dir = Path(args.run_dir) if args.run_dir else _find_run_dir(args.resume)
        cfg = load_config(args.config or run_dir/'config.json')
        provenance = json.loads((run_dir/'B1_STAGE.json').read_text(encoding='utf8'))
        teacher_run = args.teacher_run or provenance['teacher_run']
    else:
        if not args.config or not args.teacher_run:
            raise SystemExit('b1-stage requires --config and --teacher-run, or --resume')
        cfg = load_config(args.config)
        run_dir = Path(args.run_dir) if args.run_dir else Path(cfg['run']['runs_dir'])/cfg['run']['name']
        if (run_dir/'live.json').exists() or (run_dir/'B1_STAGE.json').exists():
            raise SystemExit('B1 stage already exists; use --resume')
        teacher_run = args.teacher_run
    if args.max_seconds is not None:
        cfg['run']['max_seconds'] = args.max_seconds
        cfg['run']['max_wall_seconds'] = 0.0
    if args.max_updates is not None:cfg['run']['max_updates'] = args.max_updates
    coord = B1Stage(cfg,teacher_run=teacher_run,run_dir=run_dir,resume_from=args.resume,
                    seed_checkpoint=args.seed_checkpoint)
    if args.dry_run:
        report = dry_run(cfg,run_dir=run_dir)
        print(json.dumps(report,ensure_ascii=False,indent=2))
        return 0 if report['ok'] else 2
    print(json.dumps(coord.run(),ensure_ascii=False,indent=2,default=str))
    return 0


# ---------------------------------------------------------------- benchmark

def cmd_benchmark(args):
    from .config import load_config
    from .evaluator import Evaluator, ModelRegistry, SearchAdapter
    from .network import build_network
    from .puct import search
    import torch

    cfg = load_config(args.config)
    device = _device_report(cfg["learner"].get("device", "auto"))["device_selected"]
    torch.set_num_threads(int(cfg["learner"].get("torch_threads", 1)))
    model = build_network(cfg["network"]).to(device)
    result = {"command": "benchmark", "device": device,
              "params": int(sum(p.numel() for p in model.parameters())),
              "torch": torch.__version__, "max_seconds": args.max_seconds}
    start = time.perf_counter()
    deadline = start + (args.max_seconds or 30)
    train_deadline = start + 0.5 * (deadline - start)
    inference_deadline = start + 0.75 * (deadline - start)
    # 前后向吞吐
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = 32
    model.train()
    steps, t0 = 0, time.perf_counter()
    while time.perf_counter() < train_deadline:
        x = torch.randn(batch, 5, 15, 15, device=device)
        logits, value = model(x)
        loss = logits.float().pow(2).mean() + value.float().pow(2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        steps += batch
    dt = time.perf_counter() - t0
    result["train"] = {"batch": batch, "steps": steps, "seconds": dt,
                       "positions_per_s": steps / dt if dt else 0.0}
    result["train_grad_mem_bytes"] = _grad_mem(model)
    # 推理批延迟
    registry = ModelRegistry(device=device)
    model.eval()
    handle = registry.register("bench", model)
    evaluator = Evaluator(registry, max_batch=max(1, args.batch))
    enc = np.random.randn(1, 5, 15, 15).astype(np.float32)
    for b in (1, 8, 32):
        if time.perf_counter() > inference_deadline:
            break
        enc = np.random.randn(b, 5, 15, 15).astype(np.float32)
        reps = 0
        t0 = time.perf_counter()
        while reps < 5 and time.perf_counter() < inference_deadline:
            evaluator.evaluate_encoded(enc, "bench")
            reps += 1
        dt = (time.perf_counter() - t0) / max(1, reps)
        result.setdefault("inference", {})[f"batch_{b}"] = {
            "seconds_per_batch": dt, "states_per_s": b / dt if dt else 0.0,
            "reps": reps}
    # PUCT 吞吐：冷缓存 vs 热重复，按真实完成模拟数报告
    adapter = SearchAdapter(evaluator, "bench")
    from ..gomoku_ai import BLACK
    sims = min(64, cfg["search"]["simulations"])
    result["puct"] = {}
    for (n, k) in ((5, 3), (15, 5)):
        if time.perf_counter() >= deadline:
            break
        board = np.zeros((n, n), dtype=np.int8)
        for mode in ("cold", "warm-repeat"):
            before = dict(evaluator.stats)
            times, actual = [], []
            reps = 0
            while reps < 3 and time.perf_counter() < deadline:
                if mode == "cold":
                    evaluator.clear_cache()
                t0 = time.perf_counter()
                res = search(board, BLACK, n, k, adapter, simulations=sims,
                             rng=np.random.default_rng(42))
                times.append(time.perf_counter() - t0)
                actual.append(res.simulations_done)
                reps += 1
            total_time = sum(times) or 1e-9
            result["puct"][f"{n}x{k}_{mode}"] = {
                "mode": mode, "simulations": actual, "reps": reps,
                "median_ms": float(np.median(times) * 1000) if times else None,
                "simulations_per_s": sum(actual) / total_time,
                "new_network_states": evaluator.stats["states"] - before["states"],
                "cache_hits": evaluator.stats["cache_hits"] - before["cache_hits"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    out = Path(args.out) if args.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _grad_mem(model):
    import torch
    return int(sum(p.grad.numel() * p.grad.element_size()
                   for p in model.parameters() if p.grad is not None))


# ---------------------------------------------------------------- smoke

def cmd_smoke(args):
    """有上限的端到端联调：覆盖 self/history/B1、训练、评估、保存与恢复。"""
    from .config import load_config
    from .coordinator import Coordinator
    from .actors import run_job
    from .checkpoints import load_checkpoint, restore_rng_state, read_accepted
    from .encoding import action_to_rc
    from .evaluator import SearchAdapter
    from .evaluation import EvaluationStateMachine, PairResult, PROMOTE, ROLLBACK
    from .puct import search
    from ..gomoku_ai import BLACK, WHITE

    cfg = load_config(args.config)
    if args.max_seconds is not None:
        cfg["run"]["max_seconds"] = args.max_seconds
    if args.max_updates is not None:
        cfg["run"]["max_updates"] = args.max_updates
    run_dir = Path(args.run_dir) if args.run_dir else (
        Path(cfg["run"]["runs_dir"]) / cfg["run"]["name"])
    evidence = {"command": "smoke", "run_dir": str(run_dir),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "checks": {}, "blockers": []}
    coord = Coordinator(cfg, run_dir=run_dir).setup()
    coord._log_event("smoke_start")

    # 1) 三条对手路径都真实走通
    ctx = coord._actor_context()
    coverage = {}
    for kind in ("self", "history", "b1"):
        spec = coord._make_game_spec(0)
        if kind == "self":
            spec.opponent_kind = "self"
            spec.player_specs = {BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                                 WHITE: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path}}
            spec.record_players = (BLACK, WHITE)
        elif kind == "b1":
            spec.opponent_kind = "b1"
            spec.player_specs = {
                BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                WHITE: {"kind": "b1", "model_id": "B1", "path": None}}
            spec.record_players = (BLACK,)
        else:
            spec.opponent_kind = "history"
            spec.player_specs = {
                BLACK: {"kind": "self", "model_id": spec.self_version, "path": spec.self_path},
                WHITE: {"kind": "history", "model_id": spec.self_version, "path": spec.self_path}}
            spec.record_players = (BLACK,)
        spec.search = dict(cfg["search"])
        spec.n, spec.k = 5, 3
        samples, outcomes, _completed = run_job(ctx, [spec], seed=1234)
        coverage[kind] = {"games": len(outcomes), "faults": sum(1 for o in outcomes if o.get("fault")),
                          "samples": len(samples)}
        if samples:
            coord.replay.save_and_add(coord.shards_dir, samples,
                                      checkpoint_id=coord.accepted["checkpoint_id"],
                                      name_hint=f"smoke-{kind}")
    evidence["checks"]["opponent_coverage"] = coverage
    if any(v["games"] == 0 or v["faults"] for v in coverage.values()):
        evidence["blockers"].append(f"opponent coverage incomplete: {coverage}")

    # 2) 训练若干步
    trained = 0
    while coord.replay.total_positions > 0 and trained < cfg["learner"].get("warmstart_steps", 2) + 2:
        batch = coord.replay.sample_batch(cfg["learner"]["batch_size"], coord.rng)
        metrics = coord.learner.train_step(batch)
        trained += 1
        coord.audit["total_updates"] += 1
    evidence["checks"]["train"] = {"updates": trained,
                                   "last_metrics": metrics if trained else None}
    if trained == 0:
        evidence["blockers"].append("no training update executed")

    # 3) checkpoint 保存 + 恢复 + 落子复现
    entry = coord._checkpoint(accept=True, metrics={"smoke": True})
    _, _, _, _ = None, None, None, None
    before = _deterministic_move(coord, cfg, seed=7)
    payload = load_checkpoint(entry["path"])
    if payload.get("state", {}).get("rng"):
        restore_rng_state(payload["state"]["rng"])
    coord.net.load_state_dict(payload["model"]["state_dict"])
    after = _deterministic_move(coord, cfg, seed=7)
    evidence["checks"]["checkpoint_restore"] = {
        "checkpoint_id": entry["checkpoint_id"], "move_before": before,
        "move_after": after, "reproduced": before == after}
    if before != after:
        evidence["blockers"].append("deterministic move not reproduced after restore")

    # 4) 状态机：合成结果验证回滚/晋级触发
    ev = cfg["evaluation"]
    sm = EvaluationStateMachine(ev)
    strong = PairResult(wins=40, losses=8, draws=0, pair_scores=[0.85] * 24)
    weak = PairResult(wins=4, losses=40, draws=0, pair_scores=[0.0] * 20 + [1.0] * 4)
    neutral = PairResult(wins=20, losses=20, draws=8, pair_scores=[0.5] * 24)
    d_promote, _ = sm.on_confirm(strong, PairResult())
    sm2 = EvaluationStateMachine(ev)
    d_rollback, _ = sm2.on_confirm(weak, PairResult())
    sm3 = EvaluationStateMachine(ev)
    d_continue, _ = sm3.on_confirm(neutral, PairResult())
    evidence["checks"]["state_machine"] = {
        "promote": d_promote, "rollback": d_rollback, "continue": d_continue}
    if d_promote != PROMOTE or d_rollback != ROLLBACK:
        evidence["blockers"].append("state machine did not reach expected decisions")

    # 5) 有限运行后停止再恢复（重新构造 coordinator 读取 accepted）
    coord.shutdown()
    coord2 = Coordinator(cfg, run_dir=run_dir, resume_from=run_dir).setup()
    evidence["checks"]["resume"] = {
        "updates_restored": coord2.learner.updates,
        "accepted": (coord2.accepted or {}).get("checkpoint_id")}
    coord2.shutdown()
    evidence["status"] = "ok" if not evidence["blockers"] else "incomplete"
    evidence["finished_at"] = datetime.now(timezone.utc).isoformat()
    report_path = run_dir / "SMOKE_REPORT.json"
    report_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, default=str),
                           encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2, default=str))
    return 0 if not evidence["blockers"] else 2


def _deterministic_move(coord, cfg, *, seed):
    from .evaluator import SearchAdapter
    from .puct import search
    from .encoding import action_to_rc
    from ..gomoku_ai import BLACK
    model_id = f"smoke-verify-{seed}"
    coord.eval_registry.register(model_id, deepcopy(coord.net).eval())
    adapter = SearchAdapter(coord.eval_evaluator, model_id)
    board = np.zeros((cfg["rules"]["resolved"][0]["n"],
                      cfg["rules"]["resolved"][0]["n"]), dtype=np.int8)
    n = cfg["rules"]["resolved"][0]["n"]
    k = cfg["rules"]["resolved"][0]["k"]
    result = search(board, BLACK, n, k, adapter, simulations=cfg["search"]["simulations"],
                    rng=np.random.default_rng(seed))
    return list(action_to_rc(result.action))


# ---------------------------------------------------------------- main

def build_parser():
    p = argparse.ArgumentParser(prog="assignment1.training.cli")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("doctor", "smoke", "benchmark", "train", "teacher", "b1-stage"):
        sp = sub.add_parser(name)
        sp.add_argument("--config", default=None)
        sp.add_argument("--run-dir", default=None)
        sp.add_argument("--resume", default=None)
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--max-updates", type=int, default=None)
        sp.add_argument("--max-seconds", type=float, default=None)
        sp.add_argument("--batch", type=int, default=8)
        sp.add_argument("--out", default=None)
        sp.add_argument("--teacher-games", type=int, default=30)
        sp.add_argument("--teacher-run", default=None)
        sp.add_argument("--seed-checkpoint", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    handlers = {"doctor": cmd_doctor, "smoke": cmd_smoke,
                "benchmark": cmd_benchmark, "train": cmd_train, "teacher": cmd_teacher,
                "b1-stage": cmd_b1_stage}
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
