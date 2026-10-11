"""两个训练检查点的直接对打（只读，不训练、不写 runs/）。

用法：
    python -m assignment1.experiments.match_checkpoints \
        --a assignment1/runs/rtx3060-pilot-05/live.json \
        --b assignment1/runs/rtx3060-pilot-06/live.json \
        --openings-per-rule 16 --simulations 32 --seed 20261010

- `--a/--b` 可传 run 目录、live.json、accepted.json 或 model.pt 路径。
- 每个开局交换黑白各打一局（`run_pair_eval` 的配对语义），所以 A 与 B 的搜索预算、
  开局、种子完全一致，只有权重不同。
- 报告以 **开局对** 为单位给 bootstrap 区间，只作描述，不作为独立样本显著性检验。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from assignment1.training.actors import ActorContext
from assignment1.training.evaluation import run_pair_eval
from assignment1.training.evaluator import Evaluator, ModelRegistry

OUT = Path("assignment1/experiments/results/checkpoint-match")


def weighted_ci(result, *, resamples=2000, confidence=0.95, rng=None):
    """与 PairResult.score 同口径（按规则权重）的 bootstrap 区间。

    规则间开局数不等（5×3 只有 6 个对称族、15×5 有 36 个），直接对扁平的
    pair_scores 取均值会把权重偏向小棋盘，和 score 的口径不一致。
    """
    rng = rng or np.random.default_rng(0)
    weights = dict(result.rule_weights) or {k: 1.0 for k in result.per_rule}
    total = sum(weights.values()) or 1.0
    rules = [(k, np.asarray(result.per_rule[k]["pair_scores"], dtype=float))
             for k in result.per_rule]
    rules = [(k, arr) for k, arr in rules if arr.size]
    if not rules:
        return None, None
    draws = np.empty(int(resamples), dtype=float)
    for i in range(int(resamples)):
        acc = 0.0
        for k, arr in rules:
            idx = rng.integers(0, arr.size, arr.size)
            acc += weights.get(k, 1.0) / total * float(arr[idx].mean())
        draws[i] = acc
    lo, hi = np.percentile(draws, [100 * (1 - confidence) / 2,
                                   100 * (1 + confidence) / 2])
    return float(lo), float(hi)


def resolve_model(path: str) -> dict:
    """把 run 目录 / live.json / accepted.json / 检查点目录 / model.pt 解析成
    {path, update, run}。"""
    p = Path(path)
    if p.is_dir():
        for name in ("live.json", "accepted.json"):
            if (p / name).is_file():
                p = p / name
                break
        else:
            model_pt = p / "model.pt"
            if model_pt.is_file():
                match = re.match(r"ckpt-(\d+)-", p.name)
                return {"path": str(model_pt),
                        "update": int(match.group(1)) if match else None,
                        "run": p.parent.parent.name}
    update = run_name = None
    if p.suffix == ".json":
        payload = json.loads(p.read_text(encoding="utf-8"))
        update = payload.get("update")
        model_path = Path(payload["path"])
        run_name = p.parent.name
        if not model_path.is_absolute():
            model_path = Path(model_path)
    else:
        model_path = p
        match = re.match(r"ckpt-(\d+)-", p.parent.name)
        if match:
            update = int(match.group(1))
            run_name = p.parent.parent.name
    if not model_path.is_file():
        raise SystemExit(f"model.pt not found: {model_path}")
    return {"path": str(model_path), "update": update, "run": run_name}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="match_checkpoints")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--openings-per-rule", type=int, default=16)
    ap.add_argument("--simulations", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--deadline-s", type=float, default=1800.0)
    ap.add_argument("--time-limit-s", type=float, default=0.0,
                    help="每步墙钟上限（秒）；>0 时双方按等时限对局，而不是等模拟数")
    ap.add_argument("--rules", default="5x3,9x4,15x5")
    ap.add_argument("--b1-path", default="assignment1/gomoku_ai.py")
    ap.add_argument("--b1-time-limit", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    rules = []
    for token in args.rules.split(","):
        n_s, k_s = token.lower().split("x")
        rules.append({"n": int(n_s), "k": int(k_s), "weight": 1.0 / len(args.rules.split(","))})

    a = resolve_model(args.a)
    a["model_id"] = "A"
    if args.b.strip().lower() == "b1":
        # B 侧用冻结的课程 Alpha-Beta（gomoku_ai.py），用于"模型 vs 固定强对手"的标尺。
        b = {"path": None, "update": None, "run": "b1", "model_id": "B1"}
        b_spec = {"kind": "b1", "model_id": "B1", "path": None}
    else:
        b = resolve_model(args.b)
        b["model_id"] = "B"
        b_spec = {"kind": "net", "model_id": "B", "path": b["path"]}

    search_cfg = {
        "simulations": int(args.simulations),
        "c_puct": 1.5,
        "max_nodes": 20000,
        "batch_eval": True,
        "batch_eval_leaves": 8,
        "tactical_checks": True,
        "time_limit_s": float(args.time_limit_s),
    }

    registry = ModelRegistry(device=args.device)
    registry.load(a["path"], model_id="A")
    b1_class = None
    if b_spec["kind"] == "net":
        registry.load(b["path"], model_id="B")
    else:
        from assignment1.training.opponents import load_b1_class
        b1_class = load_b1_class(args.b1_path)
    ctx = ActorContext(registry=registry, evaluator=Evaluator(registry), b1_class=b1_class,
                       run_id="checkpoint-match", search=search_cfg, device=args.device,
                       b1_time_limit_s=float(args.b1_time_limit))

    deadline = time.perf_counter() + float(args.deadline_s)
    started = time.perf_counter()
    result = run_pair_eval(
        ctx, rules=rules,
        candidate={"kind": "net", "model_id": "A", "path": a["path"]},
        opponent=b_spec,
        openings_per_rule=int(args.openings_per_rule), search_cfg=search_cfg,
        seed=int(args.seed), deadline=deadline)
    elapsed = time.perf_counter() - started

    pairs = list(result.pair_scores)
    ci = weighted_ci(result, resamples=2000, confidence=0.95,
                     rng=np.random.default_rng(args.seed)) if len(pairs) > 1 else (None, None)

    by_color = {}
    for entry in result.color_detail:
        key = "A_black" if entry["candidate_color"] == 1 else "A_white"
        slot = by_color.setdefault(key, {"games": 0, "wins": 0, "losses": 0, "draws": 0})
        slot["games"] += 1
        if entry["winner"] == 0:
            slot["draws"] += 1
        elif entry["winner"] == entry["candidate_color"]:
            slot["wins"] += 1
        else:
            slot["losses"] += 1

    report = {
        "schema": "checkpoint-match/v1",
        "a": a, "b": b,
        "settings": {"openings_per_rule": args.openings_per_rule, "rules": args.rules,
                     "simulations": args.simulations, "seed": args.seed,
                     "device": args.device, "temperature": 0.0, "add_noise": False,
                     "multi_prefix": False, "b_path": args.b1_path,
                     "b1_time_limit_s": args.b1_time_limit,
                     "time_limit_s": args.time_limit_s},
        "elapsed_s": round(elapsed, 1),
        "a_score": result.score,
        "a_score_unweighted": round(float(np.mean(pairs)), 4) if pairs else None,
        "a_score_ci95": [None if ci[0] is None else round(ci[0], 4),
                         None if ci[1] is None else round(ci[1], 4)],
        "games": result.wins + result.losses + result.draws,
        "a_wins": result.wins, "a_losses": result.losses, "draws": result.draws,
        "faults": result.faults, "fault_details": result.fault_details,
        "truncated": result.truncated,
        "per_rule": {str(k): {"games": v["games"], "score": round(v["score"], 4)}
                     for k, v in result.per_rule.items()},
        "by_color": by_color,
        "pair_scores": [round(x, 4) for x in pairs],
        "pairs": len(pairs),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else OUT / f"match-{a['run']}-vs-{b['run']}-{args.seed}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"A = {a['run']} (update {a['update']})  vs  B = {b['run']} (update {b['update']})")
    print(f"对局 {report['games']} 局 / {report['pairs']} 个开局对，用时 {report['elapsed_s']}s，"
          f"截断={report['truncated']}，故障={report['faults']}")
    print(f"A 得分（规则加权，同 PairResult.score） {report['a_score']:.4f}  "
          f"95% bootstrap 区间 [{report['a_score_ci95'][0]}, {report['a_score_ci95'][1]}]  "
          f"(0.5 = 平手；未加权均值 {report['a_score_unweighted']})")
    print(f"A 胜/负/和 = {result.wins}/{result.losses}/{result.draws}")
    for key, slot in report["per_rule"].items():
        print(f"  规则 {key}: {slot['games']} 局，A 得分 {slot['score']:.4f}")
    for key, slot in by_color.items():
        print(f"  {key}: {slot['games']} 局 胜{slot['wins']}/负{slot['losses']}/和{slot['draws']}")
    print(f"报告: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
