# -*- coding: utf-8 -*-
"""评估并行基准：真实 worker + 共享推理上跑一次 screen 与 confirm 批次。

用法（仓库根目录）:
    python -m assignment1.experiments.benchmark_eval --out <新目录> --label eval-parallel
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
    p.add_argument("--out", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--base", default="assignment1/configs/training/rtx3060-pilot-03.json")
    p.add_argument("--skip-confirm", action="store_true", help="只跑 screen 批次")
    return p.parse_args()


def main():
    import torch
    from assignment1.training.config import validate_config
    from assignment1.training.coordinator import Coordinator

    args = parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse to overwrite existing output: {out}")
    out.mkdir(parents=True)
    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    cfg = json.loads(json.dumps(base))
    cfg["run"].update({"name": args.label, "runs_dir": str(out),
                       "max_updates": 10 ** 9, "max_seconds": 0.0,
                       "max_wall_seconds": 0.0})
    validate_config(cfg)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2),
                                     encoding="utf-8")
    torch.manual_seed(int(cfg["run"]["seed"]))

    coord = Coordinator(cfg, run_dir=out / "run")
    started = time.perf_counter()
    coord.setup()
    coord.start_workers()
    startup_s = time.perf_counter() - started

    timings = {}
    try:
        t0 = time.perf_counter()
        screen_candidate, screen_anchor = coord.evaluate(screen=True)
        timings["screen_s"] = time.perf_counter() - t0
        timings["screen"] = {
            "score": screen_candidate.score, "games": screen_candidate.games,
            "faults": screen_candidate.faults, "truncated": screen_candidate.truncated,
            "elapsed_s": screen_candidate.elapsed_s, "anchor": screen_anchor.score}
        if not args.skip_confirm:
            t0 = time.perf_counter()
            confirm_candidate, confirm_anchor = coord.evaluate(screen=False)
            timings["confirm_s"] = time.perf_counter() - t0
            timings["confirm"] = {
                "score": confirm_candidate.score, "games": confirm_candidate.games,
                "faults": confirm_candidate.faults,
                "truncated": confirm_candidate.truncated,
                "elapsed_s": confirm_candidate.elapsed_s,
                "anchor": confirm_anchor.score}
    finally:
        coord.shutdown()

    summary = {
        "label": args.label, "env": {
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu_count": os.cpu_count()},
        "startup_s": startup_s, "timings": timings,
        "inference": dict(coord.inference_stats),
        "source_hashes": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in sorted(Path("assignment1/training").glob("*.py"))},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
