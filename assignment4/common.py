"""Shared, independently implemented fold-local evaluation for Assignment 4."""
from pathlib import Path
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, r2_score, mean_absolute_error,
                             mean_squared_error, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

SEED = 42
ROOT = Path(__file__).resolve().parent


def load_data(data_dir):
    data_dir = Path(data_dir)
    df = pd.read_csv(data_dir / "heart_cleveland.csv")
    spec = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    n = len(df)
    tests = [np.asarray(f, dtype=int) for f in spec["folds"]]
    assert n == spec["n"] == 303 and len(tests) == 5
    assert sorted(np.concatenate(tests).tolist()) == list(range(n))
    assert [len(t) for t in tests] == [61, 61, 61, 60, 60]
    features = [c for c in df if c != "num"]
    assert len(features) == 13 and df.num.notna().all()
    assert set(df.num.unique()) == {0, 1, 2, 3, 4}
    X = df[features].to_numpy(dtype=float)
    y = df.num.to_numpy(dtype=float)
    assert int(np.isnan(X).sum()) == 6
    cv = [(np.setdiff1d(np.arange(n), t), t) for t in tests]
    for tr, te in cv:
        assert not np.intersect1d(tr, te).size
    hashes = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
              for name in ["heart_cleveland.csv", "splits.json", "baselines.py"]}
    return df, X, y, cv, hashes


class PathPrunedTree(RegressorMixin, BaseEstimator):
    """Pick a path location using training data only, never held-out targets.

    q indexes unique effective ccp_alphas (0 includes the unpruned tree).
    Different folds have different numeric alphas; q is the scanned policy.
    """
    def __init__(self, q=0.9, random_state=SEED):
        self.q = q
        self.random_state = random_state

    def fit(self, X, y):
        base = DecisionTreeRegressor(random_state=self.random_state)
        self.alphas_ = np.unique(np.r_[0., base.cost_complexity_pruning_path(X, y).ccp_alphas])
        index = int(np.floor(self.q * (len(self.alphas_) - 1)))
        self.alpha_ = float(self.alphas_[index])
        self.estimator_ = DecisionTreeRegressor(ccp_alpha=self.alpha_, random_state=self.random_state).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def make_pipeline(config):
    c = dict(config)
    kind = c.pop("kind")
    scale = c.pop("scale", kind not in {"tree", "pruned", "dummy_cls", "dummy_reg"})
    poly = c.pop("poly", False)
    if kind in {"linear", "rbf"}:
        model = SVC(kernel=kind, cache_size=256, random_state=SEED, **c)
    elif kind == "ridge":
        model = Ridge(**c)
    elif kind == "lasso":
        model = Lasso(max_iter=100000, tol=1e-8, **c)
    elif kind == "tree":
        model = DecisionTreeRegressor(random_state=SEED, **c)
    elif kind == "pruned":
        model = PathPrunedTree(**c)
    elif kind == "dummy_cls":
        model = DummyClassifier(strategy="most_frequent")
    elif kind == "dummy_reg":
        model = DummyRegressor(strategy="mean")
    else:
        raise ValueError(kind)
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    if poly:
        steps.extend([("poly", PolynomialFeatures(2, include_bias=False)),
                      ("poly_scale", StandardScaler())])
    return Pipeline(steps + [("model", model)])


def cls_metrics(y, pred, score):
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "auc": float(roc_auc_score(y, score))}


def reg_metrics(y, pred):
    return {"r2": float(r2_score(y, pred)),
            "mae": float(mean_absolute_error(y, pred)),
            "mse": float(mean_squared_error(y, pred))}


def continuous_score(pipe, X):
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(X)
    return pipe.predict_proba(X)[:, 1]


def tree_info(pipe):
    model = pipe.named_steps["model"]
    if isinstance(model, PathPrunedTree):
        tree, alpha = model.estimator_, model.alpha_
    else:
        tree, alpha = model, model.ccp_alpha
    counts = tree.tree_.n_node_samples[tree.tree_.children_left == -1]
    return {"leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth()),
            "leaf_samples_min": int(counts.min()), "leaf_samples_median": float(np.median(counts)),
            "small_leaf_fraction": float(np.mean(counts <= 3)), "ccp_alpha": float(alpha)}


def evaluate(X, y, cv, config, task):
    pred = np.full(len(y), np.nan)
    score = np.full(len(y), np.nan)
    folds = []
    for fold, (tr, te) in enumerate(cv):
        pipe = make_pipeline(config)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipe.fit(X[tr], y[tr])
        p = pipe.predict(X[te])
        pred[te] = p
        if task == "cls":
            s = continuous_score(pipe, X[te])
            score[te] = s
            met = cls_metrics(y[te], p, s)
            met["hard_auc"] = float(roc_auc_score(y[te], p))
            met["train_auc"] = float(roc_auc_score(y[tr], continuous_score(pipe, X[tr])))
            met["train_accuracy"] = float(accuracy_score(y[tr], pipe.predict(X[tr])))
            # Margin violations directly test the meaning of C on identical scaled data.
            if config["kind"] != "dummy_cls":
                margin = (2 * y[tr] - 1) * continuous_score(pipe, X[tr])
                met["train_hinge"] = float(np.maximum(0, 1 - margin).mean())
        else:
            met = reg_metrics(y[te], p)
            met["train_r2"] = float(r2_score(y[tr], pipe.predict(X[tr])))
        if config["kind"] in {"tree", "pruned"}:
            met.update(tree_info(pipe))
        folds.append({"fold": fold, "n_train": len(tr), "n_test": len(te), **met})
    assert np.isfinite(pred).all()
    keys = [k for k in folds[0] if k not in {"fold", "n_train", "n_test"}]
    mean = {k: float(np.mean([f[k] for f in folds])) for k in keys}
    std = {k: float(np.std([f[k] for f in folds], ddof=0)) for k in keys}
    if task == "reg":
        # Exactly the reference convention: sqrt(mean(fold MSE)), not mean(fold RMSE).
        mean["rmse"] = float(np.sqrt(mean["mse"]))
    out = {"config": config, "mean": mean, "std": std, "folds": folds, "prediction": pred.tolist()}
    if task == "cls":
        assert np.isfinite(score).all()
        out["score"] = score.tolist()
        out["confusion"] = confusion_matrix(y, pred, labels=[0, 1]).tolist()
        out["per_class"] = {str(label): cls_metrics((y == label).astype(int), (pred == label).astype(int),
                                                   score if label == 1 else -score) for label in [0, 1]}
        out["per_class_foldmean"] = {}
        for label in [0, 1]:
            rows = [cls_metrics((y[te] == label).astype(int), (pred[te] == label).astype(int),
                                score[te] if label == 1 else -score[te]) for _, te in cv]
            out["per_class_foldmean"][str(label)] = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
    return out


def best(results, metric):
    return max(results, key=lambda r: r["mean"][metric])


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
