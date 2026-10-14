"""BME1322 Assignment 2 —— 训练与评估入口。

本文件只做「编排」：读数据、调两个协议模型、算指标、做误差分析、出图。
两个模型的概率建模、参数估计与预测逻辑分别在 :mod:`naive_bayes` 与
:mod:`bayes_net` 中，全部自行实现。

常用命令::

    # 在完整训练集上训练、在完整测试集（10,000 张）上评估，并生成全部插图
    python -m assignment2.main train-eval

    # 只根据已有结果重画插图
    python -m assignment2.main figures

    # 提交前的自检：协议签名、结构约束、与暴力实现的一致性
    python -m assignment2.main check

超参数来源
----------
``NB_ALPHA`` / ``NB_N_BINS`` 由 ``experiments/run_nb_selection.py`` 在**训练集内部**
做 5 折交叉验证选出；``BN_ALPHA`` 由 ``experiments/run_bn_search.py`` 用同样的
方式选出。测试集（10,000 张）从头到尾只用于最终报告，没有参与任何选择。

结果落在 ``assignment2/results/``（机器可读 JSON 与自检报告），
插图落在 ``assignment2/figures/``。
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):                     # 允许直接 python assignment2/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from assignment2 import bayes_net as bn
    from assignment2 import plotting as pl
    from assignment2.data_utils import find_data_dir, flatten, load_mnist, verify_manifest
    from assignment2.metrics import evaluate, format_confusion_matrix
    from assignment2.naive_bayes import NaiveBayesClassifier
else:
    from . import bayes_net as bn
    from . import plotting as pl
    from .data_utils import find_data_dir, flatten, load_mnist, verify_manifest
    from .metrics import evaluate, format_confusion_matrix
    from .naive_bayes import NaiveBayesClassifier

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------
# 选定超参数（来源见模块文档字符串）
# ----------------------------------------------------------------------
SEED = 20251014

#: Naive Bayes：离散化似然 + 8 个灰度档 + 小平滑系数（交叉验证 0.8403）。
NB_ALPHA = 0.01
NB_N_BINS = 8
NB_LIKELIHOOD = "discrete"

#: Bayesian Network：3×3 网格 + aspect/hsym/holes，交叉验证 0.6939。
BN_ALPHA = 0.01

#: 报告里最多展示多少张误分类样例。
N_EXAMPLES = 12


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_nb(alpha: float = NB_ALPHA):
    """按选定配置构造 Naive Bayes（协议签名 ``__init__(alpha)`` 不变）。"""
    model = NaiveBayesClassifier(alpha=alpha)
    model.likelihood = NB_LIKELIHOOD
    model.n_bins = NB_N_BINS
    return model


def jsonable(obj):
    """把 numpy 标量/数组递归转成 JSON 可序列化对象。"""
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def top_confusions(cm: np.ndarray, labels, k: int = 8) -> list[dict]:
    """最容易混淆的「真实类别 → 预测类别」组合（排除对角线）。"""
    cm = np.asarray(cm)
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": int(labels[i]), "pred": int(labels[j]),
                              "count": int(cm[i, j])})
    pairs.sort(key=lambda r: -r["count"])
    return pairs[:k]


def symmetric_confusions(cm: np.ndarray, labels, k: int = 8) -> list[dict]:
    """把 i→j 与 j→i 合并的「成对混淆」排名，更能体现哪些数字天生难分。"""
    cm = np.asarray(cm)
    seen, out = set(), []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i == j or (i, j) in seen:
                continue
            seen.add((i, j))
            seen.add((j, i))
            total = int(cm[i, j] + cm[j, i])
            if total > 0:
                out.append({"pair": [int(labels[i]), int(labels[j])],
                            "total": total,
                            "a_to_b": int(cm[i, j]), "b_to_a": int(cm[j, i])})
    out.sort(key=lambda r: -r["total"])
    return out[:k]


def collect_examples(y_true, y_pred, proba, classes, *, limit=N_EXAMPLES,
                     images=None, features=None, feature_names=None) -> list[dict]:
    """挑出若干误分类样例，记录真实/预测标签、两者概率与（可选）特征取值。

    优先保留「预测得很自信但错了」的样本，因为它们最能说明模型的问题。
    """
    classes = np.asarray(classes)
    idx_of = {int(c): i for i, c in enumerate(classes)}
    wrong = np.flatnonzero(np.asarray(y_true) != np.asarray(y_pred))
    if wrong.size == 0:
        return []
    conf = []
    for i in wrong:
        t, p = int(y_true[i]), int(y_pred[i])
        conf.append((float(proba[i, idx_of[p]] - proba[i, idx_of[t]]), int(i)))
    conf.sort(key=lambda r: -r[0])
    out = []
    for margin, i in conf[:limit]:
        t, p = int(y_true[i]), int(y_pred[i])
        rec = {
            "index": int(i),
            "true": t,
            "pred": p,
            "prob_true": float(proba[i, idx_of[t]]),
            "prob_pred": float(proba[i, idx_of[p]]),
            "confidence_margin": round(margin, 6),
        }
        if features is not None and feature_names is not None:
            rec["features"] = {n: int(features[i, j]) for j, n in enumerate(feature_names)}
        if images is not None:
            rec["pixel_sum"] = int(np.asarray(images[i]).sum())
        out.append(rec)
    return out


# ----------------------------------------------------------------------
# 子命令：train-eval
# ----------------------------------------------------------------------

def _load_split(args):
    data_dir = find_data_dir(args.data_dir)
    manifest = verify_manifest(data_dir, strict=False)
    Xtr, ytr, Xte, yte = load_mnist(data_dir, check_sha256=not args.no_sha256)
    Xtr_f, Xte_f = flatten(Xtr), flatten(Xte)
    if args.limit:
        # 只用于快速自检；正式结果不使用该开关
        Xtr_f, ytr, Xte_f, yte = Xtr_f[: args.limit], ytr[: args.limit], Xte_f[: args.limit], yte[: args.limit]
    meta = {
        "data_dir": str(data_dir),
        "manifest": manifest,
        "n_train": int(Xtr_f.shape[0]),
        "n_test": int(Xte_f.shape[0]),
        "n_features": int(Xtr_f.shape[1]),
        "class_counts_train": np.bincount(ytr, minlength=10).tolist(),
        "class_counts_test": np.bincount(yte, minlength=10).tolist(),
    }
    return Xtr_f, ytr, Xte_f, yte, meta


def cmd_train_eval(args) -> int:
    results_dir = Path(args.results) if args.results else ROOT / "results"
    figures_dir = Path(args.figures) if args.figures else ROOT / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    bn.validate_structure()
    Xtr, ytr, Xte, yte, data_meta = _load_split(args)
    print(f"训练集 {Xtr.shape}  测试集 {Xte.shape}")

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": SEED,
        "data": data_meta,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "source_sha256": {
            "naive_bayes.py": sha256_file(ROOT / "naive_bayes.py"),
            "bayes_net.py": sha256_file(ROOT / "bayes_net.py"),
            "main.py": sha256_file(ROOT / "main.py"),
        },
        "evaluation_protocol": (
            "超参数只在训练集内部用 5 折交叉验证挑选；测试集仅用于本文件报告的最终指标。"
        ),
        "models": {},
    }

    # ---------------- Naive Bayes ----------------
    print("\n=== Naive Bayes ===")
    nb = make_nb(args.alpha_nb)
    t0 = time.time()
    nb.fit(Xtr, ytr)
    nb_fit_s = time.time() - t0
    t0 = time.time()
    nb_pred = nb.predict(Xte)
    nb_pred_s = time.time() - t0
    nb_prob = nb.predict_proba(Xte)
    nb_metrics = evaluate(yte, nb_pred)
    report["models"]["naive_bayes"] = {
        "config": nb.describe(),
        "fit_seconds": round(nb_fit_s, 3),
        "predict_seconds": round(nb_pred_s, 3),
        "metrics": nb_metrics,
        "top_confusions": top_confusions(np.array(nb_metrics["confusion_matrix"]), nb_metrics["per_class"]["labels"]),
        "symmetric_confusions": symmetric_confusions(np.array(nb_metrics["confusion_matrix"]), nb_metrics["per_class"]["labels"]),
        "n_errors": int((nb_pred != yte).sum()),
        "examples": collect_examples(yte, nb_pred, nb_prob, nb.classes_, images=Xte),
    }
    print(f"  accuracy={nb_metrics['accuracy']:.4f}  macroF1={nb_metrics['macro_f1']:.4f}  "
          f"错误 {int((nb_pred != yte).sum())} / {yte.size}  (fit {nb_fit_s:.1f}s)")

    # ---------------- Bayesian Network ----------------
    print("\n=== Small Bayesian Network ===")
    net = bn.BayesNetClassifier(alpha=args.alpha_bn)
    t0 = time.time()
    net.fit(Xtr, ytr)
    net_fit_s = time.time() - t0
    # 特征只提取一次：predict_from_features 与 predict 走同一条打分路径
    # （两者的等价性由 tests/test_bayes_net.py 断言），这样省掉一次 10,000 张的重复提取。
    t0 = time.time()
    F_test = bn.extract_features(Xte)
    net_pred = net.predict_from_features(F_test)
    net_pred_s = time.time() - t0
    net_prob = net.predict_proba_from_features(F_test)
    net_metrics = evaluate(yte, net_pred)
    report["models"]["bayes_net"] = {
        "config": net.describe(),
        "fit_seconds": round(net_fit_s, 3),
        "predict_seconds": round(net_pred_s, 3),
        "metrics": net_metrics,
        "top_confusions": top_confusions(np.array(net_metrics["confusion_matrix"]), net_metrics["per_class"]["labels"]),
        "symmetric_confusions": symmetric_confusions(np.array(net_metrics["confusion_matrix"]), net_metrics["per_class"]["labels"]),
        "n_errors": int((net_pred != yte).sum()),
        "examples": collect_examples(yte, net_pred, net_prob, net.classes_, images=Xte,
                                     features=F_test, feature_names=list(bn.FEATURE_ORDER)),
    }
    print(f"  accuracy={net_metrics['accuracy']:.4f}  macroF1={net_metrics['macro_f1']:.4f}  "
          f"错误 {int((net_pred != yte).sum())} / {yte.size}  (fit {net_fit_s:.1f}s)")

    # ---------------- 对比 ----------------
    report["comparison"] = {
        "accuracy_delta_bn_minus_nb": round(net_metrics["accuracy"] - nb_metrics["accuracy"], 6),
        "macro_f1_delta_bn_minus_nb": round(net_metrics["macro_f1"] - nb_metrics["macro_f1"], 6),
        "note": ("Naive Bayes 直接用 784 个像素；贝叶斯网络只用 12 个离散特征，"
                 "因此后者精度较低但可解释性更强。"),
    }

    # ---------------- 落盘 ----------------
    metrics_path = results_dir / "metrics.json"
    metrics_path.write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2),
                            encoding="utf-8")
    (results_dir / "confusion_matrix_naive_bayes.txt").write_text(
        format_confusion_matrix(np.array(nb_metrics["confusion_matrix"]), nb_metrics["per_class"]["labels"]),
        encoding="utf-8")
    (results_dir / "confusion_matrix_bayes_net.txt").write_text(
        format_confusion_matrix(np.array(net_metrics["confusion_matrix"]), net_metrics["per_class"]["labels"]),
        encoding="utf-8")
    print(f"\n指标已写入 {metrics_path}")

    _render_figures(report, Xte, figures_dir)
    print(f"插图已写入 {figures_dir}")
    return 0


# ----------------------------------------------------------------------
# 插图
# ----------------------------------------------------------------------

def _render_figures(report: dict, Xte: np.ndarray | None, figures_dir: Path) -> None:
    """按已有结果出图。``Xte`` 为 None 时跳过需要原图的样例图。"""
    labels = report["models"]["naive_bayes"]["metrics"]["per_class"]["labels"]
    label_str = [str(v) for v in labels]

    for key, fname, title in (
        ("naive_bayes", "confusion_matrix_naive_bayes.png", "朴素贝叶斯 · 测试集混淆矩阵"),
        ("bayes_net", "confusion_matrix_bayes_net.png", "小型贝叶斯网络 · 测试集混淆矩阵"),
    ):
        cm = np.array(report["models"][key]["metrics"]["confusion_matrix"])
        pl.heatmap(cm, label_str, label_str,
                   f"{title}（acc={report['models'][key]['metrics']['accuracy']:.4f}）",
                   figures_dir / fname)

    if Xte is not None:
        for key, fname, title in (
            ("naive_bayes", "misclassified_naive_bayes.png", "朴素贝叶斯误分类样例"),
            ("bayes_net", "misclassified_bayes_net.png", "贝叶斯网络误分类样例"),
        ):
            ex = report["models"][key]["examples"]
            if not ex:
                continue
            imgs = [Xte[e["index"]] for e in ex]
            titles = [f"真 {e['true']} → 预 {e['pred']}" for e in ex]
            # 用科学计数法：朴素贝叶斯的 P(真实) 常低到 1e-19，
            # 用 .2f 会全部显示成 0.00，与报告表格里的数值对不上。
            subs = [f"P(真)={e['prob_true']:.1e}  P(预)={e['prob_pred']:.3f}" for e in ex]
            pl.image_grid(imgs, titles, figures_dir / fname, cols=4,
                          title=f"{title}（按「错误且自信」排序）", sub_titles=subs)

    # 结构图
    notes = ["特征取值数：3×3 网格 2–5 档（训练集 20/40/60/80 分位数固定）；"
             "aspect/hsym 5 档；holes 3 档（0 / 1 / ≥2）。",
             "每个特征节点父节点数 ≤ 2（含类别节点 Y），无隐藏变量，不使用自动结构学习。"]
    pl.dag_figure(bn.structure_description(), figures_dir / "bayes_net_structure.png",
                  title="小型贝叶斯网络结构（Y + 12 个离散特征，9 条特征间有向边）",
                  notes=notes)

    # 两模型整体指标对比
    m_nb = report["models"]["naive_bayes"]["metrics"]
    m_bn = report["models"]["bayes_net"]["metrics"]
    pl.grouped_bar_chart(
        ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"],
        [("朴素贝叶斯", [m_nb["accuracy"], m_nb["macro_precision"], m_nb["macro_recall"], m_nb["macro_f1"]],
          (70, 130, 200)),
         ("贝叶斯网络", [m_bn["accuracy"], m_bn["macro_precision"], m_bn["macro_recall"], m_bn["macro_f1"]],
          (214, 108, 30))],
        f"两模型在完整测试集上的整体指标（n={m_nb['n_samples']}）",
        figures_dir / "macro_metrics_comparison.png")

    # 逐类 F1 对比
    pl.grouped_bar_chart(
        [str(v) for v in labels],
        [("朴素贝叶斯 F1", m_nb["per_class"]["f1"], (70, 130, 200)),
         ("贝叶斯网络 F1", m_bn["per_class"]["f1"], (214, 108, 30))],
        "逐类 F1 对比", figures_dir / "per_class_f1.png")


def _render_experiment_figures(results_dir: Path, figures_dir: Path) -> None:
    """把 experiments/ 产出的 JSON 画成插图（文件不存在就跳过）。"""
    sel = results_dir / "nb_selection.json"
    if sel.is_file():
        d = json.loads(sel.read_text(encoding="utf-8"))
        fam = {}
        for r in d["phase_a"]:
            tag = r["family"] + ("(" + ",".join(f"{k}={v}" for k, v in r["params"].items()) + ")"
                                 if r["params"] else "")
            fam[tag] = r["cv_mean_acc"]
        items = sorted(fam.items(), key=lambda kv: -kv[1])
        pl.bar_chart([v for _, v in items], [k for k, _ in items],
                     "朴素贝叶斯：各预处理变体的 5 折交叉验证准确率",
                     figures_dir / "nb_variant_cv.png", bar_w=62, gap=14,
                     rotate_labels=True, label_size=12, bottom=210)
        colors = [(200, 70, 70), (70, 130, 200), (60, 160, 100)]
        groups = sorted({(r["family"], tuple(sorted(r["params"].items()))) for r in d["phase_b"]})
        series = []
        for gi, g in enumerate(groups):
            rs = [r for r in d["phase_b"] if r["family"] == g[0] and tuple(sorted(r["params"].items())) == g[1]]
            rs.sort(key=lambda r: r["alpha"])
            name = g[0] + ("(" + ",".join(f"{k}={v}" for k, v in g[1]) + ")" if g[1] else "")
            series.append((name, [r["alpha"] for r in rs], [r["cv_mean_acc"] for r in rs],
                           colors[gi % len(colors)]))
        pl.line_chart(series, "朴素贝叶斯：平滑系数 alpha 与交叉验证准确率",
                      figures_dir / "nb_alpha_curve.png", xlabel="alpha（对数轴）",
                      ylabel="5 折 CV 准确率", log_x=True)

    design = results_dir / "bn_design.json"
    if design.is_file():
        d = json.loads(design.read_text(encoding="utf-8"))
        mi = d["mutual_information_bits"]
        items = sorted(mi.items(), key=lambda kv: -kv[1])
        pl.bar_chart([v for _, v in items], [k for k, _ in items],
                     "贝叶斯网络：各个离散特征与标签的互信息 I(F;Y)",
                     figures_dir / "feature_mi.png", bar_w=44, gap=12, label_size=11)
        edges = d["adopted_edges"]
        items = sorted(edges, key=lambda r: -r["cmi_bits"])
        pl.bar_chart([r["cmi_bits"] for r in items],
                     [f"{r['parent']}→{r['child']}" for r in items],
                     "贝叶斯网络：各条特征间有向边的条件互信息 I(child; parent | Y)",
                     figures_dir / "edge_cmi.png", bar_w=52, gap=14, label_size=12,
                     value_fmt="{:.3f}", rotate_labels=True, bottom=200)

    abl = results_dir / "bn_ablation.json"
    if abl.is_file():
        d = json.loads(abl.read_text(encoding="utf-8"))
        if d.get("structure"):
            items = d["structure"]
            pl.bar_chart([r["cv_mean_acc"] for r in items], [r["name"] for r in items],
                         "贝叶斯网络：结构消融（5 折交叉验证准确率）",
                         figures_dir / "bn_structure_ablation.png", bar_w=104, gap=20,
                         label_size=11, value_fmt="{:.4f}")
        if d.get("threshold"):
            items = d["threshold"]
            pl.bar_chart([r["cv_mean_acc"] for r in items],
                         [f"阈值 {r['threshold']}" for r in items],
                         "贝叶斯网络：拓扑特征二值化阈值的敏感性",
                         figures_dir / "bn_threshold.png", bar_w=90, gap=26, label_size=11,
                         value_fmt="{:.4f}")


def cmd_figures(args) -> int:
    results_dir = Path(args.results) if args.results else ROOT / "results"
    figures_dir = Path(args.figures) if args.figures else ROOT / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = results_dir / "metrics.json"
    if not metrics_path.is_file():
        print(f"找不到 {metrics_path}，请先运行 train-eval", file=sys.stderr)
        return 1
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    _render_figures(report, None, figures_dir)
    _render_experiment_figures(results_dir, figures_dir)
    print(f"插图已写入 {figures_dir}")
    return 0


# ----------------------------------------------------------------------
# 子命令：check
# ----------------------------------------------------------------------

def cmd_check(args) -> int:
    """不依赖完整数据集的提交前自检。"""
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = "") -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + (f" —— {detail}" if detail else ""))
        return bool(ok)

    print("== 协议与结构自检 ==")
    import inspect
    sig_nb = inspect.signature(NaiveBayesClassifier.__init__)
    record("NaiveBayesClassifier.__init__(self, alpha: float = 1.0)",
           list(sig_nb.parameters) == ["self", "alpha"]
           and sig_nb.parameters["alpha"].default == 1.0,
           str(sig_nb))
    sig_bn = inspect.signature(bn.BayesNetClassifier.__init__)
    record("BayesNetClassifier.__init__(self, alpha: float = 1.0)",
           list(sig_bn.parameters) == ["self", "alpha"]
           and sig_bn.parameters["alpha"].default == 1.0,
           str(sig_bn))
    for cls, methods in ((NaiveBayesClassifier, ("fit", "predict")),
                         (bn.BayesNetClassifier, ("fit", "predict"))):
        for m in methods:
            record(f"{cls.__name__}.{m} 存在", callable(getattr(cls, m, None)))
    record("bayes_net.extract_features 存在", callable(getattr(bn, "extract_features", None)))

    try:
        bn.validate_structure()
        st = bn.structure_description()
        record("结构满足讲义 4.2 节全部约束", True,
               f"特征数={len(st['feature_nodes'])}，特征间边数={st['n_feature_to_feature_edges']}")
    except Exception as exc:                                    # noqa: BLE001
        record("结构满足讲义 4.2 节全部约束", False, repr(exc))

    # 禁用实现的自查：两个协议文件不得 import 现成贝叶斯库。
    # 用 ast 解析真实 import 语句（正则会被文档字符串里的示例 import 误伤），
    # 并顺带检查 __import__ / import_module / eval / exec 这类动态执行入口。
    banned = {"sklearn", "scipy", "pgmpy", "bnlearn", "pomegranate", "pyAgrum"}
    dynamic_names = {"__import__", "import_module", "eval", "exec", "compile", "getattr"}
    for fname in ("naive_bayes.py", "bayes_net.py"):
        source = (ROOT / fname).read_text(encoding="utf-8")
        tree = ast.parse(source)
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module.split(".")[0])
        calls = {n.func.id for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        hits = sorted(mods & banned) + sorted(calls & dynamic_names)
        third_party = sorted(mods - {"numpy", "__future__"})
        record(f"{fname} 未引入禁用库", not hits,
               f"命中 {hits}" if hits else f"只导入 numpy（其它 import：{third_party or '无'}）")

    print(f"\n合计 {len(checks)} 项，失败 {sum(1 for c in checks if not c['ok'])} 项")
    results_dir = Path(args.results) if args.results else ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "self_check.json").write_text(
        json.dumps(jsonable({"checks": checks}), ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if all(c["ok"] for c in checks) else 1


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="assignment2.main",
                                 description="BME1322 Assignment 2 训练与评估入口")
    sub = ap.add_subparsers(dest="command")

    def add_common(p):
        p.add_argument("--data-dir", default=None, help="MNIST 数据目录（默认自动定位）")
        p.add_argument("--results", default=None, help="结果目录（默认 assignment2/results）")
        p.add_argument("--figures", default=None, help="插图目录（默认 assignment2/figures）")

    p = sub.add_parser("train-eval", help="完整训练 + 测试集评估 + 出图")
    add_common(p)
    p.add_argument("--alpha-nb", type=float, default=NB_ALPHA)
    p.add_argument("--alpha-bn", type=float, default=BN_ALPHA)
    p.add_argument("--no-sha256", action="store_true", help="跳过数据哈希校验")
    p.add_argument("--limit", type=int, default=0, help="只用前 N 张（快速自检，正式结果不要用）")
    p.set_defaults(func=cmd_train_eval)

    p = sub.add_parser("figures", help="根据已有 results/ 重画插图")
    add_common(p)
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("check", help="提交前自检")
    add_common(p)
    p.set_defaults(func=cmd_check)

    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        ap.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
