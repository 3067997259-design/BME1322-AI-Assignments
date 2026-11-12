"""Task B: depth, training-only pruning paths, and regularization."""
import numpy as np
from common import evaluate, best, make_pipeline

DEPTHS = list(range(1, 11)) + [None]
ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000]
PRUNE_Q = [0, 0.25, 0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]


def run(X, y, cv):
    depth = [evaluate(X, y, cv, {"kind": "tree", "max_depth": d}, "reg") for d in DEPTHS]
    prune = [evaluate(X, y, cv, {"kind": "pruned", "q": q}, "reg") for q in PRUNE_Q]
    ridge = [evaluate(X, y, cv, {"kind": "ridge", "alpha": a}, "reg") for a in ALPHAS]
    # Auxiliary checks of the two explicit claims in section 4.3, not an extra model contest.
    lasso = [evaluate(X, y, cv, {"kind": "lasso", "alpha": a}, "reg") for a in [0.001, 0.01, 0.1, 1, 10]]
    coefficients = {}
    for family, results in [("ridge", ridge), ("lasso", lasso)]:
        coefficients[family] = []
        for r in results:
            full = make_pipeline(r["config"]).fit(X, y)
            fold_coefs = [make_pipeline(r["config"]).fit(X[tr], y[tr]).named_steps["model"].coef_.tolist()
                          for tr, _ in cv]
            coefficients[family].append({"alpha": r["config"]["alpha"],
                "full_coef": full.named_steps["model"].coef_.tolist(), "fold_coef": fold_coefs,
                "zero_count": int(np.sum(full.named_steps["model"].coef_ == 0))})
    return {"depth": depth, "prune": prune, "ridge": ridge, "lasso": lasso,
            "coefficients": coefficients,
            "baseline": {"tree": depth[2], "ridge": ridge[2]},
            "selected": {"tree": best(depth, "r2"), "pruned": best(prune, "r2"), "ridge": best(ridge, "r2")},
            "dummy": evaluate(X, y, cv, {"kind": "dummy_reg"}, "reg")}
