"""Task A: fixed-fold SVM comparisons and hyperparameter scans."""
from common import evaluate, best

LINEAR_C = [0.001, 0.01, 0.1, 1, 10, 100]
RBF_C = [0.1, 1, 10, 100]
GAMMA = ["scale", 0.01, 0.1, 1, 10]


def run(X, num, cv):
    y = (num > 0).astype(int)
    linear = [evaluate(X, y, cv, {"kind": "linear", "C": c}, "cls") for c in LINEAR_C]
    rbf = [evaluate(X, y, cv, {"kind": "rbf", "C": c, "gamma": g}, "cls")
           for c in RBF_C for g in GAMMA]
    baseline = {"linear": next(r for r in linear if r["config"]["C"] == 1),
                "rbf": next(r for r in rbf if r["config"]["C"] == 1 and r["config"]["gamma"] == "scale")}
    selected = {"linear": best(linear, "auc"), "rbf": best(rbf, "auc")}
    return {"linear": linear, "rbf": rbf, "baseline": baseline, "selected": selected,
            "dummy": evaluate(X, y, cv, {"kind": "dummy_cls"}, "cls")}
