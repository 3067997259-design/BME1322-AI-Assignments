"""Four required controls and regression-to-classification comparisons."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from common import evaluate, best, make_pipeline, cls_metrics
from classify import RBF_C


def run(X, y, cv, features, cls, reg):
    keep = [i for i, name in enumerate(features) if name not in {"ca", "thal"}]
    reduced = X[:, keep]
    feature = {}
    # Freeze hyperparameters across paired ablations to isolate the removed columns.
    for name, task, group in [("linear", "cls", cls), ("rbf", "cls", cls),
                              ("tree", "reg", reg), ("ridge", "reg", reg)]:
        target = (y > 0).astype(int) if task == "cls" else y
        feature[name] = {stage: evaluate(reduced, target, cv, group[stage][name]["config"], task)
                         for stage in ["baseline", "selected"]}
    # Same C grid in each pair. Raw linear SVC becomes very expensive at large C;
    # the declared shared grid is 0.001..1, and no untested optimum is claimed.
    scaling = {}
    for kind, cs in [("linear", [0.001, 0.01, 0.1, 1]), ("rbf", RBF_C)]:
        scaling[kind] = {}
        for scale in [True, False]:
            arr = []
            for c in cs:
                config = {"kind": kind, "C": c, "scale": scale}
                if kind == "rbf":
                    config["gamma"] = "scale"
                arr.append(evaluate(X, (y > 0).astype(int), cv, config, "cls"))
            scaling[kind]["scaled" if scale else "raw"] = arr
    split_results = []
    for seed in range(10):
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=seed, stratify=(y > 0))
        p = make_pipeline({"kind": "tree", "max_depth": 3}).fit(X[tr], y[tr]).predict(X[te])
        split_results.append({"seed": seed, "r2": float(r2_score(y[te], p)), "test_indices": te.tolist()})
    polynomial = [evaluate(X, y, cv, {"kind": "ridge", "alpha": a, "poly": True}, "reg")
                  for a in [1, 10, 100, 1000, 10000]]
    conversions = []
    for name in ["ridge", "tree"]:
        score = np.asarray(reg["selected"][name]["prediction"])
        for threshold in [0.3, 0.5, 0.7, 1.0]:
            folds = [cls_metrics((y[te] > 0).astype(int), (score[te] > threshold).astype(int), score[te])
                     for _, te in cv]
            conversions.append({"model": name, "threshold": threshold,
                                **{m: float(np.mean([f[m] for f in folds])) for m in folds[0]}})
    tails = []
    for d in [3, 4, 5]:
        r = next(r for r in reg["depth"] if r["config"]["max_depth"] == d)
        pred = np.asarray(r["prediction"])
        error = abs(y - pred)
        large = error > 1
        worst = int(np.argmax(error))
        tails.append({"depth": d, "large_count": int(large.sum()),
            "large_sse_fraction": float(np.sum(error[large] ** 2) / np.sum(error ** 2)),
            "large_sae_fraction": float(np.sum(error[large]) / np.sum(error)),
            "worst_row_zero_based": worst, "worst_true": float(y[worst]),
            "worst_pred": float(pred[worst]), "worst_error": float(error[worst])})
    return {"feature": feature, "scaling": scaling, "single_splits": split_results,
            "polynomial": polynomial, "conversion": conversions, "error_tails": tails}
