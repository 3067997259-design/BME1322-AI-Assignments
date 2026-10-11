#!/usr/bin/env python3
"""对比两次训练的 events.jsonl，按运行时长归一化。

用法：
    python assignment1/compare_runs.py assignment1/runs/a10-pilot-01 assignment1/runs/a10-pilot-02

为什么需要归一化：两次运行时长不同（如中途查看进度时），直接比计数会误导。
本脚本按每个 run 自身的墙上时长换算成"每分钟"与"每次更新"口径。
"""

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

KEYS = ("update", "live_published", "version_lag_exceeded", "inference",
        "samples", "evaluation_evidence", "screening", "confirm_decision", "promoted")


def parse_at(text):
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def load(run_dir):
    path = Path(run_dir) / "events.jsonl"
    if not path.is_file():
        raise SystemExit(f"缺少 {path}")
    counts = Counter()
    first_at = last_at = None
    last_kind = None
    inf = None
    n = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            kind = d.get("kind") or d.get("event")
            counts[kind] += 1
            last_kind = d
            at = parse_at(d.get("at"))
            if at is not None:
                if first_at is None:
                    first_at = at
                last_at = at
            if kind == "inference":
                inf = d
    span = (last_at - first_at).total_seconds() if first_at and last_at else None
    return {"dir": str(run_dir), "lines": n, "counts": counts, "span_s": span,
            "last": last_kind, "inference": inf}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    runs = [load(p) for p in sys.argv[1:3]]
    a, b = runs

    def rate(r, key):
        if not r["span_s"]:
            return None
        return r["counts"][key] / (r["span_s"] / 60.0)

    print(f"{'指标':<24}{'01':>14}{'02':>14}{'比值':>10}")
    print("-" * 62)
    for r, tag in zip(runs, ("01", "02")):
        mins = (r["span_s"] or 0) / 60.0
        print(f"[{tag}] {r['dir']}  时长 {mins:.1f} 分钟  事件 {r['lines']} 行")
    print("-" * 62)
    for key in KEYS:
        va, vb = rate(a, key), rate(b, key)
        if va is None or vb is None:
            continue
        ratio = f"{vb / va:.2f}x" if va else "n/a"
        print(f"{key + '/分钟':<24}{va:>14.2f}{vb:>14.2f}{ratio:>10}")

    print("-" * 62)
    for key in ("update", "live_published", "version_lag_exceeded"):
        ca, cb = a["counts"][key], b["counts"][key]
        print(f"{key + ' 绝对数':<24}{ca:>14}{cb:>14}")

    print("-" * 62)
    for r, tag in zip(runs, ("01", "02")):
        inf = r["inference"]
        if not inf:
            print(f"[{tag}] 无 inference 事件")
            continue
        req = inf.get("requests") or 0
        caps = inf.get("graph_captures") or 0
        fwd = inf.get("forward_s") or 0.0
        span = r["span_s"] or 0.0
        print(f"[{tag}] requests={req} batches={inf.get('batches')} states={inf.get('states')} "
              f"mean_batch={inf.get('mean_batch'):.2f}")
        print(f"      graph_captures={caps} ({caps / req:.2f}/请求)  "
              f"forward_s={fwd:.1f} (占墙钟 {100 * fwd / span:.1f}%)  "
              f"peak_mib={inf.get('peak_allocated_mib'):.0f}")
    print("-" * 62)
    print(f"[02] 最后一次事件: {json.dumps(a['last'] if False else b['last'], ensure_ascii=False)[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
