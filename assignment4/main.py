"""Reproduce Assignment 4 from instructor data; Python 3.13, versions in requirements.txt.

Run: python main.py [--data-dir ../assignment4-data]
Generated tables, figures and narrative are rebuilt from fresh experiment results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(key, "1")
import numpy as np
import pandas as pd
import sklearn
import matplotlib
from threadpoolctl import threadpool_limits
import classify
import regress
import ablations
from common import ROOT, load_data, dump


def official_baseline(data_dir, output):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, "baselines.py", "--json"], cwd=data_dir,
                          capture_output=True, text=True, encoding="utf-8", env=env, check=True)
    (output / "official_baseline.txt").write_text("\n".join(line.rstrip() for line in proc.stdout.splitlines()) + "\n", encoding="utf-8")
    # The instructor --json also prints a human-readable preamble.
    start = proc.stdout.rfind("\n{\n")
    if start < 0:
        raise ValueError("No final JSON object in instructor baseline output")
    return json.loads(proc.stdout[start:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "assignment4-data")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    started = time.perf_counter()
    df, X, y, cv, hashes = load_data(data_dir)
    print("1/5 Official baseline and data integrity", flush=True)
    official = official_baseline(data_dir, output)
    dump(output / "baseline.json", official)
    with threadpool_limits(limits=1):
        print("2/5 Classification scans", flush=True)
        cls = classify.run(X, y, cv)
        dump(output / "classification.json", cls)
        print("3/5 Regression scans and fold-local pruning paths", flush=True)
        reg = regress.run(X, y, cv)
        dump(output / "regression.json", reg)
        print("4/5 Four ablations and interpretation checks", flush=True)
        abl = ablations.run(X, y, cv, list(df.columns[:-1]), cls, reg)
        dump(output / "ablations.json", abl)
    mine = {}
    mappings = [("cls/SVM (linear)", cls["baseline"]["linear"], ["accuracy", "precision", "recall", "f1", "auc"]),
                ("cls/SVM (RBF)", cls["baseline"]["rbf"], ["accuracy", "precision", "recall", "f1", "auc"]),
                ("reg/Ridge (alpha=1)", reg["baseline"]["ridge"], ["r2", "mae", "rmse"]),
                ("reg/Regression Tree (d=3)", reg["baseline"]["tree"], ["r2", "mae", "rmse"]),
                ("reg/Lasso (alpha=0.01)", reg["lasso"][1], ["r2", "mae", "rmse"])]
    checks = []
    for name, r, metrics in mappings:
        key = "cleveland/" + name
        mine[key] = {m: round(r["mean"][m], 6) for m in metrics}
        for m in metrics:
            checks.append({"model": name, "metric": m, "official": official[key][m],
                           "mine": mine[key][m], "delta": mine[key][m] - official[key][m]})
    assert len(checks) == 19 and max(abs(c["delta"]) for c in checks) <= 0.01
    dump(output / "mine.json", mine)
    dump(output / "baseline_checks.json", checks)
    verify = subprocess.run([sys.executable, "baselines.py", "--verify", str(output / "mine.json")],
                            cwd=data_dir, capture_output=True, text=True, encoding="utf-8",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"), check=True)
    (output / "baseline_verify.txt").write_text("\n".join(line.rstrip() for line in verify.stdout.splitlines()) + "\n", encoding="utf-8")
    meta = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__, "seed": 42,
            "single_split_seeds": list(range(10)), "data_sha256": hashes,
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))},
            "fold_sizes": [len(te) for _, te in cv], "elapsed_seconds": time.perf_counter() - started,
            "selection_rule": "maximum unweighted fold-mean AUC / R2; ties use first grid entry",
            "evaluation_boundary": "fixed-fold exploratory model selection, not an independent test estimate"}
    dump(output / "metadata.json", meta)
    print("5/5 Regenerating figures, tables, report and analysis", flush=True)
    from reporting import generate
    generate(df, X, y, cv, cls, reg, abl, checks, meta)
    print(json.dumps({"selected_classifiers": {k: v["config"] for k, v in cls["selected"].items()},
                      "selected_regressors": {k: v["config"] for k, v in reg["selected"].items()},
                      "max_baseline_difference": max(abs(c["delta"]) for c in checks),
                      "elapsed_seconds": round(time.perf_counter() - started, 2)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
