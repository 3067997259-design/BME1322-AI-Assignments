# -*- coding: utf-8 -*-
"""采样/训练迭代吞吐调参（真实进程 + 共享推理）。

- 顶层不导入 torch：Windows spawn 会重跑主模块，共享推理 actor 因此无需加载
  torch（配合 actors/inference_server 的惰性导入）。
- 每个 case 用真实 Coordinator._selfplay_iteration 跑 rounds 轮，分别计时
  _collect / _checkpoint，输出每轮与汇总吞吐；不覆盖历史证据目录。
- 只报告实际完成的游戏/局面/模拟与故障计数，不把代理数据当结论。

用法（仓库根目录）:
    python -m assignment1.experiments.tune_training_speed --out <新目录> --label actors8 \
        --base assignment1/configs/training/rtx3060-pilot.json \
        --actors 8 --rounds 2 --simulations 32 --batch 8 --wait-ms 0 --publish-interval 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="新的证据目录（必须不存在）")
    p.add_argument("--label", required=True, help="case 名称/运行目录名")
    p.add_argument("--base", default="assignment1/configs/training/rtx3060-pilot.json")
    p.add_argument("--actors", type=int, required=True)
    p.add_argument("--games", type=int, default=0, help="0 表示等于 actors")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--simulations", type=int, default=0, help="0 表示沿用 base")
    p.add_argument("--batch", type=int, default=0, help="0 表示沿用 base")
    p.add_argument("--wait-ms", type=float, default=None)
    p.add_argument("--publish-interval", type=int, default=0, help="0 表示沿用 base")
    p.add_argument("--batch-eval", action="store_true", help="启用单树批量叶评估")
    p.add_argument("--batch-leaves", type=int, default=0, help="0 表示沿用 base/默认")
    p.add_argument("--seed", type=int, default=20260930)
    return p.parse_args()


def main():
    import torch  # 仅在主进程导入，spawn 子进程不会执行到这里
    from assignment1.training.config import validate_config
    from assignment1.training.coordinator import Coordinator

    args = parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing output: {out}")
    out.mkdir(parents=True)
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    cfg = json.loads(json.dumps(base))
    cfg["rules"] = {"mix": {"15x5": 1.0}, "eval_names": ["15x5"]}
    cfg["opponents"].update({"self": 1.0, "history": 0.0, "b1": 0.0})
    games = args.games or args.actors
    cfg["run"].update({
        "name": args.label, "runs_dir": str(out), "seed": args.seed,
        "max_updates": 10 ** 9, "max_seconds": 0.0, "max_wall_seconds": 0.0,
        "games_per_iteration": games, "prints_every": 1000,
    })
    if args.publish_interval:
        cfg["run"]["publish_interval"] = args.publish_interval
    if args.simulations:
        cfg["search"]["simulations"] = args.simulations
    if args.batch:
        cfg["resources"]["inference_batch"] = args.batch
    if args.wait_ms is not None:
        cfg["resources"]["inference_wait_ms"] = args.wait_ms
    if args.batch_eval:
        cfg["search"]["batch_eval"] = True
    if args.batch_leaves:
        cfg["search"]["batch_eval_leaves"] = args.batch_leaves
    cfg["resources"].update({
        "actor_mode": "process", "actor_device": "cuda",
        "inference_mode": "shared", "inference_cuda_graphs": True,
        "actor_torch_threads": 1, "max_actors": args.actors,
    })
    validate_config(cfg)
    (out / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    env = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(),
    }

    torch.manual_seed(args.seed)
    coord = Coordinator(cfg, run_dir=out / "run")
    timings = {"collect_s": 0.0, "checkpoint_s": 0.0}
    original_collect, original_checkpoint = coord._collect, coord._checkpoint

    def timed_collect(specs):
        t0 = time.perf_counter()
        result = original_collect(specs)
        timings["collect_s"] += time.perf_counter() - t0
        return result

    def timed_checkpoint(*a, **kw):
        t0 = time.perf_counter()
        result = original_checkpoint(*a, **kw)
        timings["checkpoint_s"] += time.perf_counter() - t0
        return result

    coord._collect, coord._checkpoint = timed_collect, timed_checkpoint

    started = time.perf_counter()
    setup_started = time.perf_counter()
    coord.setup()
    setup_s = time.perf_counter() - setup_started
    workers_started = time.perf_counter()
    coord.start_workers()
    workers_s = time.perf_counter() - workers_started
    startup_s = time.perf_counter() - started

    rounds = []
    inf_keys = ("requests", "batches", "states", "max_batch", "errors", "expired",
                "forward_s", "graph_captures")
    prev = {"games": 0, "sims": 0, "positions": 0, "collect": 0.0,
            "checkpoint": 0.0, "truncated": 0, "inf": {k: 0 for k in inf_keys}}
    try:
        for r in range(args.rounds):
            t0 = time.perf_counter()
            coord._selfplay_iteration()
            elapsed = time.perf_counter() - t0
            cum = dict(coord.inference_stats)
            inf = {k: cum.get(k, 0) - prev["inf"].get(k, 0) for k in inf_keys}
            inf["mean_batch"] = inf["states"] / max(1, inf["batches"])
            row = {
                "round": r, "elapsed_s": elapsed,
                "games": coord.audit["total_games"] - prev["games"],
                "simulations": coord.audit["total_simulations"] - prev["sims"],
                "positions": coord.replay.total_positions - prev["positions"],
                "truncated_games": coord.audit["truncated_games"] - prev["truncated"],
                "collect_s": timings["collect_s"] - prev["collect"],
                "checkpoint_s": timings["checkpoint_s"] - prev["checkpoint"],
                "updates_total": coord.learner.updates,
                "inference": inf,
            }
            row["positions_per_collect_s"] = (
                row["positions"] / row["collect_s"] if row["collect_s"] else None)
            row["positions_per_wall_s"] = (
                row["positions"] / elapsed if elapsed else None)
            row["simulations_per_s"] = (
                row["simulations"] / row["collect_s"] if row["collect_s"] else None)
            rounds.append(row)
            prev = {"games": coord.audit["total_games"],
                    "sims": coord.audit["total_simulations"],
                    "positions": coord.replay.total_positions,
                    "collect": timings["collect_s"],
                    "checkpoint": timings["checkpoint_s"],
                    "truncated": coord.audit["truncated_games"], "inf": cum}
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        coord.shutdown()

    summary = {
        "label": args.label, "config": str(out / "config.json"), "env": env,
        "startup_s": startup_s, "setup_s": setup_s, "workers_s": workers_s,
        "rounds": rounds, "audit": dict(coord.audit),
        "source_hashes": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in sorted(Path("assignment1/training").glob("*.py"))},
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
