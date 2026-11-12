"""Build every report table and figure from current, unrounded experimental output."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
from common import ROOT, best, make_pipeline, dump

NAMES = {"linear": "SVM 线性核", "rbf": "SVM RBF 核", "tree": "回归树（预剪枝）",
         "pruned": "回归树（后剪枝）", "ridge": "岭回归"}


def f(x, digits=4):
    return f"{float(x):.{digits}f}"


def table(headers, rows, insight):
    text = "| " + " | ".join(headers) + " |\n"
    text += "| " + " | ".join("---" for _ in headers) + " |\n"
    text += "\n".join("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |" for row in rows)
    return text + "\n\n**我从这张表里读出了什么：** " + insight + "\n\n"


def metrics(result, task):
    keys = ["accuracy", "precision", "recall", "f1", "auc"] if task == "cls" else ["r2", "mae", "rmse"]
    return " / ".join(f(result["mean"][k]) for k in keys)


def savefig(name):
    plt.tight_layout()
    plt.savefig(ROOT / "figures" / name, dpi=160, bbox_inches="tight", metadata={"Software": "Assignment 4 / matplotlib"})
    plt.close()


def generate(df, X, y, cv, cls, reg, abl, checks, meta):
    (ROOT / "figures").mkdir(exist_ok=True)
    features = [c for c in df if c != "num"]
    cl, cr = cls["selected"]["linear"], cls["selected"]["rbf"]
    rr, rt, rp = [reg["selected"][k] for k in ["ridge", "tree", "pruned"]]
    bc, br = cls["baseline"], reg["baseline"]
    dc, dr = cls["dummy"], reg["dummy"]
    polynomial = best(abl["polynomial"], "r2")
    depth3, depth4, depth5 = reg["depth"][2:5]
    unlimited = reg["depth"][-1]
    split_r2 = np.array([s["r2"] for s in abl["single_splits"]])
    gamma1 = next(r for r in cls["rbf"] if r["config"]["C"] == 1 and r["config"]["gamma"] == 1)
    gamma10 = next(r for r in cls["rbf"] if r["config"]["C"] == 1 and r["config"]["gamma"] == 10)
    ridge_coeff = next(v for v in reg["coefficients"]["ridge"] if v["alpha"] == rr["config"]["alpha"])
    near_ols = reg["coefficients"]["ridge"][0]
    lin_full = make_pipeline(cl["config"]).fit(X, (y > 0).astype(int))
    lin_coef = lin_full.named_steps["model"].coef_[0]
    ridge_coef = np.array(ridge_coeff["full_coef"])
    class_top = [features[i] for i in np.argsort(-abs(lin_coef))[:5]]
    reg_top = [features[i] for i in np.argsort(-abs(ridge_coef))[:5]]
    overlap = sorted(set(class_top) & set(reg_top))
    corr = df[features].corr()  # Descriptive only; not used to select features or fit models.
    pairs = sorted([(abs(corr.iloc[i, j]), features[i], features[j], corr.iloc[i, j])
                    for i in range(len(features)) for j in range(i)], reverse=True)
    pruned_pipe = make_pipeline(rp["config"]).fit(X, y)
    prune_model = pruned_pipe.named_steps["model"]
    tree = prune_model.estimator_
    nodes = [0, int(tree.tree_.children_left[0]), int(tree.tree_.children_right[0])]
    top_nodes = [{"node": i, "feature": features[tree.tree_.feature[i]],
                  "threshold": float(tree.tree_.threshold[i]), "n": int(tree.tree_.n_node_samples[i])}
                 for i in nodes if tree.tree_.feature[i] >= 0]
    dump(ROOT / "results" / "interpretation.json", {"linear_top5": class_top, "ridge_top5": reg_top,
        "top5_overlap": overlap, "illustrative_tree_alpha": prune_model.alpha_, "tree_top_nodes": top_nodes,
        "linear_full_coef": lin_coef.tolist(), "correlation_top5": pairs[:5]})

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6, 3.8))
    counts = df.num.value_counts().sort_index()
    ax.bar(counts.index.astype(int), counts.values, color="#267d92")
    for x, n in zip(counts.index, counts.values):
        ax.text(x, n + 2, str(n), ha="center")
    ax.set(xlabel="num (ordinal grade)", ylabel="Patients", ylim=(0, 185), title="Label distribution (n=303)")
    savefig("label_distribution.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([df.loc[df.num == k, "oldpeak"].values for k in range(5)], tick_labels=range(5))
    ax.set(xlabel="num", ylabel="oldpeak", title="ST-depression feature versus grade")
    savefig("oldpeak_by_grade.png")
    cs = sorted(set(r["config"]["C"] for r in cls["rbf"]))
    gs = ["scale", 0.01, 0.1, 1, 10]
    values = np.array([[next(r["mean"]["auc"] for r in cls["rbf"] if r["config"]["C"] == c and r["config"]["gamma"] == g)
                        for g in gs] for c in cs])
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    im = ax.imshow(values, cmap="YlGnBu", vmin=0.65, vmax=0.93)
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f(v, 3), ha="center", va="center", color="white" if v > 0.86 else "black")
    ax.set(xticks=range(len(gs)), xticklabels=[str(g) for g in gs], yticks=range(len(cs)), yticklabels=cs,
           xlabel="gamma", ylabel="C", title="RBF SVM: fixed-fold mean AUC")
    fig.colorbar(im, ax=ax, label="AUC")
    savefig("rbf_grid.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    gamma_rows = [next(r for r in cls["rbf"] if r["config"]["C"] == 1 and r["config"]["gamma"] == g) for g in gs]
    axes[0].plot(range(len(gs)), [r["mean"]["train_auc"] for r in gamma_rows], "o-", label="Training")
    axes[0].plot(range(len(gs)), [r["mean"]["auc"] for r in gamma_rows], "o-", label="Fixed-fold validation")
    axes[0].set(xticks=range(len(gs)), xticklabels=[str(g) for g in gs], xlabel="gamma (categorical order)", ylabel="AUC", title="C=1: overfitting as gamma grows")
    axes[0].legend()
    for family in ["linear", "rbf"]:
        for scale, style in [("scaled", "-"), ("raw", "--")]:
            rows = abl["scaling"][family][scale]
            axes[1].semilogx([r["config"]["C"] for r in rows], [r["mean"]["auc"] for r in rows], style, marker="o", label=family + " / " + scale)
    axes[1].set(xlabel="C", ylabel="AUC", title="Scaling control (RBF gamma='scale')")
    axes[1].legend(fontsize=8)
    savefig("svm_diagnostics.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = range(len(reg["depth"]))
    axes[0].plot(x, [r["mean"]["r2"] for r in reg["depth"]], "o-", label="Validation")
    axes[0].plot(x, [r["mean"]["train_r2"] for r in reg["depth"]], "o-", label="Training")
    axes[0].axhline(rr["mean"]["r2"], ls="--", color="#597757", label="Selected ridge")
    axes[0].axhline(dr["mean"]["r2"], ls=":", color="gray", label="Training-mean dummy")
    axes[0].set(xticks=list(x), xticklabels=[str(r["config"]["max_depth"]) for r in reg["depth"]], xlabel="max_depth", ylabel="R2", title="Pre-pruning")
    axes[0].legend(fontsize=8)
    axes[1].plot([r["config"]["q"] for r in reg["prune"]], [r["mean"]["r2"] for r in reg["prune"]], "o-")
    axes[1].axhline(rt["mean"]["r2"], ls="--", color="#597757", label="Selected depth limit")
    axes[1].set(xlabel="q: location on each training-only pruning path", ylabel="R2", title="Post-pruning")
    axes[1].legend(fontsize=8)
    savefig("tree_complexity.png")
    fig, ax = plt.subplots(figsize=(19, 9))
    plot_tree(tree, feature_names=features, filled=True, rounded=True, precision=2, fontsize=8, ax=ax)
    ax.set_title(f"Illustrative pruned tree, fitted on all rows; q={rp['config']['q']}, alpha={prune_model.alpha_:.5f}\nFull-data diagram only; reported performance uses held-out fold predictions")
    savefig("pruned_tree.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for family in ["ridge", "lasso"]:
        rows = reg[family]
        axes[0].semilogx([r["config"]["alpha"] for r in rows], [r["mean"]["r2"] for r in rows], "o-", label=family)
    axes[0].axhline(dr["mean"]["r2"], ls=":", color="gray", label="Training-mean dummy")
    axes[0].set(xlabel="alpha", ylabel="R2", title="Regularization (Lasso is diagnostic)")
    axes[0].legend()
    yy = np.arange(len(features))
    axes[1].barh(yy - .18, near_ols["full_coef"], height=.36, label="Ridge alpha=0.01")
    axes[1].barh(yy + .18, ridge_coef, height=.36, label=f"Ridge alpha={rr['config']['alpha']}")
    axes[1].set(yticks=yy, yticklabels=features, xlabel="Coefficient per training SD", title="Full-data descriptive coefficients")
    axes[1].legend(fontsize=8)
    savefig("regularization.png")
    chosen = max(cls["selected"].values(), key=lambda r: r["mean"]["auc"])
    cm = np.array(chosen["confusion"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=17, color="white" if v > cm.max() * .6 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="True class", title="Selected linear SVM: pooled OOF confusion")
    savefig("confusion.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(range(10), split_r2, "o-")
    axes[0].axhline(br["tree"]["mean"]["r2"], ls="--", label="Fixed five-fold mean")
    axes[0].set(xlabel="80/20 split seed", ylabel="R2", title="Same depth-3 tree, different splits")
    axes[0].legend()
    axes[1].semilogx([r["config"]["alpha"] for r in abl["polynomial"]], [r["mean"]["r2"] for r in abl["polynomial"]], "o-", label="Degree 2 (104 columns)")
    axes[1].axhline(rr["mean"]["r2"], ls="--", label="Selected linear ridge")
    axes[1].set(xlabel="alpha", ylabel="R2", title="Capacity control")
    axes[1].legend()
    savefig("ablations.png")

    report = ["# Assignment 4：医学数据的分类与回归\n\n"
              "BME1322 · 杨西北（2025591030） · 2026-11-12\n\n"
              "本报告的代码、实验与文字由 AI 辅助完成，实际运行与核验方式见末尾声明。"
              "没有将辅助生成的分析表述为已经独立掌握的学习成果。\n\n"]
    report += [f"## 1. 设计、复现与结论边界\n\n"
        f"在课程固定五折上，线性 SVM 的扫描最优 AUC 为 **{f(cl['mean']['auc'])}**，RBF 为 **{f(cr['mean']['auc'])}**；"
        f"岭回归最优 R² 为 **{f(rr['mean']['r2'])}**，深度限制树为 **{f(rt['mean']['r2'])}**。"
        "这说明在本次特征编码和参数网格内，简单模型已经有竞争力；小差异不等于显著优势。\n\n"
        "分类标签为 `num > 0`，回归标签为 `num`，特征矩阵完全相同且排除标签列。"
        "回归把有序等级当作等距数值，这是课程任务规定的建模假设，不是病情每级差异相等的临床结论。"
        "若改作五分类，目标将变为每档判别且最高档仅有少量样本；若作有序分类，则可保留等级顺序但不强行假设等距。"
        "`ca` 和 `num` 不可互换，也不把分类 accuracy 与回归 R² 直接比较。\n\n"
        "```bash\npython -m pip install -r requirements.txt\npython main.py --data-dir ../assignment4-data\npython -m unittest discover -s . -p 'test_*.py' -v\n```\n\n"
        "从仓库根目录亦可运行 `python assignment4/main.py`；默认数据位置按脚本位置定位，不依赖当前工作目录。"
        "将教师原始数据包解压为仓库根目录的 `assignment4-data/`；CSV、splits.json 和基线脚本均不入提交仓库。"
        "`main.py` 会重新运行实验，生成本报告、`analysis.md`、全部图与 `results/` 证据；不是读取缓存指标填表。\n\n"
        "代码分工：`common.py` 管理数据检查、Pipeline、连续分数与评估；`classify.py` 管理双核扫描；"
        "`regress.py` 管理树、剪枝路径与正则化；`ablations.py` 管理四项消融及阈值实验；`reporting.py` 仅从实际结果生成图表和分析。\n\n"
        f"运行环境：Python {meta['python']}、NumPy {meta['numpy']}、pandas {meta['pandas']}、"
        f"scikit-learn {meta['scikit_learn']}、matplotlib {meta['matplotlib']}。模型随机种子为 42，单次划分种子固定为 0–9。"
        "数据、划分、官方脚本及提交源码的 SHA-256 记录在 `results/metadata.json`。\n\n"
        "评估规则：严格复用 `splits.json` 的 61/61/61/60/60 行，断言每行恰好作为一次验证样本。"
        "中位数填补、StandardScaler、多项式展开后的缩放均在训练折内拟合；树只填补、不缩放。"
        "为精确对齐基线，离散列保留课程整数编码，没有偷偷改用 one-hot；这对无序类别隐含了距离/线性间隔假设，是本实验的限制。"
        "未来可在相同固定折内增加 one-hot 敏感性实验，本报告不声称已经完成。\n\n"
        "分类指标取五折等权均值，正例为 1；AUC 使用 `decision_function` 的连续分数。"
        "R² 和 MAE 亦取等权折均值，RMSE 为 `sqrt(mean(五折 MSE))`，与官方脚本完全一致。"
        "折间标准差使用 ddof=0，仅作离散程度描述；混淆矩阵才拼接所有 OOF 预测。"
        "不同折的分数标尺未必相同，因此不以跨折拼接 AUC 替代规定的折均 AUC。\n\n"
        "选参前固定网格与准则：分类最大折均 AUC，回归最大折均 R²，相同分数保留网格中先出现的值。"
        "网格覆盖值见下表；所有比较共享固定折。按作业约束未另划隐藏测试集，扫描后最优仍是同一五折上的探索性选参分数，"
        "有选择乐观偏差，不是独立测试性能，更不是临床外部验证。下文“最优”均仅指当前网格内。\n\n"]
    report += ["## 2. 数据探索\n\n"]
    rows = [[k, int((y == k).sum()), f(np.mean(y == k))] for k in range(5)]
    report.append(table(["num", "人数", "比例"], rows, "0 级最多，4 级最少；二分类压缩了阳性内部的严重程度差异。"))
    units = {"age": "岁", "trestbps": "mm Hg", "chol": "mg/dl", "thalach": "bpm", "oldpeak": "题面 ST 压低数值"}
    rows = [[name, units.get(name, "离散编码"), f(df[name].min(), 2), f(df[name].max(), 2), int(df[name].isna().sum())] for name in features]
    report.append(table(["特征", "单位/类型", "最小值", "最大值", "缺失"], rows,
        "不同量纲相差很大；ca 缺失 4 项、thal 缺失 2 项，以训练折中位数填补，避免丢弃本已很小的数据集。该填补也延续官方基线口径。"))
    report += ["![标签分布](figures/label_distribution.png)\n\n![oldpeak 与标签](figures/oldpeak_by_grade.png)\n\n"
               "oldpeak 随等级总体呈上升倾向，但各组明显重叠；单个特征不能确定等级，也不能由相关图推出因果关系。\n\n"]
    report += ["## 3. 基线复现与口径审计\n\n"
               "独立实现训练/预测/指标聚合，官方 `baselines.py` 原样保留在数据目录，仅通过独立子进程运行作参考。"
               "没有将其改名或直接把它的输出当成自己的实验。完整复核日志见 `results/baseline_verify.txt`；"
               "官方额外模型不属于主实验，核对工具跳过的项目不是必做模型缺失。\n\n"]
    report.append(table(["方法", "指标", "官方基线", "我的固定超参", "差值"],
        [[c["model"], c["metric"], f(c["official"], 6), f(c["mine"], 6), f(c["delta"], 6)] for c in checks],
        f"四个主模型 16 项与 Lasso 辅助诊断 3 项均通过核对；19 项最大绝对差值 {f(max(abs(c['delta']) for c in checks), 6)}，小于 0.01。Lasso 辅助诊断使用更严的求解容差 1e-8，因此允许微小数值差异。"))
    report += [f"题面中的一些示例数值与随附数据和脚本在本环境的输出不同，例如题面线性核 AUC 约 0.905，"
        f"这里官方和自实现均为 {f(bc['linear']['mean']['auc'], 6)}；题面深度 5 树 R² 约 0.271，实测为 {f(depth5['mean']['r2'])}。"
        "本报告以当前数据、固定折及官方脚本的实跑输出为准，不修改实验来贴合示例数字。"
        "差异的历史来源未查明，可能涉及环境或示例版本，但没有证据将原因归于其中某一种。\n\n"
        f"另一个可直接审计的问题：官方显示的“训练均值参考线”使用全表均值/标准差并打印 R²=0，"
        f"并非逐训练折拟合的 DummyRegressor；真正折内训练均值参考线为 R²={f(dr['mean']['r2'])}、"
        f"MAE={f(dr['mean']['mae'])}、RMSE={f(dr['mean']['rmse'])}。R²=0 对应在被评分标签自身均值处预测；"
        "训练均值与测试均值不同，因此测试 R² 可略为负数。本报告保留官方模型核对值，另以正确折内 dummy 作为统一参照。\n\n"]
    report += ["## 4. 分类实验\n\n### 4.1 总表与双核选择\n\n"
               "单元格五项依次是 **accuracy / precision / recall / F1 / AUC**，均为正例 1 的折均指标。\n\n"]
    report.append(table(["方法", "基线（固定 C=1）", "我的最优（扫描后）", "最优参数", "AUC 提升"],
        [[NAMES[k], metrics(bc[k], "cls"), metrics(cls["selected"][k], "cls"), str(cls["selected"][k]["config"]),
          f(cls["selected"][k]["mean"]["auc"] - bc[k]["mean"]["auc"])] for k in ["linear", "rbf"]] +
        [["朴素参考：训练多数类", metrics(dc, "cls"), metrics(dc, "cls"), "无调参", "0"]],
        "按预定 AUC 准则选线性核；RBF 的 accuracy/F1 稍高，排序依赖评价指标，不能声称线性核每项都更好。"))
    report.append(table(["模型", "最优 AUC 折均值", "折间标准差", "相对多数类 AUC 提升"],
        [[NAMES[k], f(v["mean"]["auc"]), f(v["std"]["auc"]), f(v["mean"]["auc"] - .5)] for k, v in cls["selected"].items()],
        "折间变动存在，两个核的小差距没有经过独立测试或显著性检验，不能扩大为普遍结论。"))
    report += ["### 4.2 超参数扫描\n\n"]
    report.append(table(["线性 C", "验证 AUC", "训练 AUC", "训练 hinge 均值", "基线 AUC", "多数类 AUC"],
        [[r["config"]["C"], f(r["mean"]["auc"]), f(r["mean"]["train_auc"]), f(r["mean"]["train_hinge"]), f(bc["linear"]["mean"]["auc"]), "0.5000"] for r in cls["linear"]],
        "C 跨多个数量级，AUC 变化仍很小，较大的 C 已接近平台；训练损失下降不保证验证 AUC 单调提升。"))
    report += ["SVM 的目标可写为 `0.5*||w||² + C*Σξᵢ`，且对偶约束为 `0≤αᵢ≤C`。"
               "C 增大会提高违约代价、减弱正则化，而不是更能容忍违约。题面“C 越小越不能容忍越界”的措辞不能按字面沿用。"
               "若“为个别样本让步”指弯曲边界去拟合个别样本，可作直观解释；若指容忍 slack，则方向相反。"
               "上表同一标准化下 hinge 随 C 增大总体下降，直接支持这一校正；大 C 的微小非单调量来自数值求解容差。"
               "依据见文末 scikit-learn 官方 SVC 文档。\n\n"]
    report.append(table(["RBF C", "gamma", "训练 AUC", "验证 AUC", "差距", "固定基线 AUC", "多数类 AUC"],
        [[r["config"]["C"], r["config"]["gamma"], f(r["mean"]["train_auc"]), f(r["mean"]["auc"]),
          f(r["mean"]["train_auc"] - r["mean"]["auc"]), f(bc["rbf"]["mean"]["auc"]), "0.5000"] for r in cls["rbf"]],
        "选 C=1、gamma=0.01；gamma=1 或 10 时训练 AUC 达到 1，但验证排序恶化，直接揭示过拟合。"))
    report += ["![RBF 网格](figures/rbf_grid.png)\n\n![SVM 诊断](figures/svm_diagnostics.png)\n\n"
               "RBF 核 `exp(-gamma*||x-x'||²)` 的 gamma 越大，相似性越局部，训练点之间的共享信息越少。"
               "这支持“训练点形成孤岛”的解释，但极端 RBF SVM 不严格等同于 k=1 最近邻；远离所有支持向量时偏置项也会主导。"
               "因此这里只验证局部化与过拟合，没有把一个直观类比当作模型恒等式。\n\n"]
    rbf_scale_rows = [r for r in cls["rbf"] if r["config"]["gamma"] == "scale"]
    report += [f"线性 C 扫描验证 AUC 极差 {f(np.ptp([r['mean']['auc'] for r in cls['linear']]))}；"
               f"RBF 固定 gamma='scale' 的 C 扫描极差 {f(np.ptp([r['mean']['auc'] for r in rbf_scale_rows]))}。"
               "网格范围不同，不能把极差当作核族普遍敏感性的度量；在当前扫描中，RBF 的训练/验证差距更容易随容量扩大而增大。\n\n"]
    report += ["### 4.3 逐类指标、混淆矩阵与 AUC 自检\n\n"]
    rows = []
    for k in ["linear", "rbf"]:
        for stage in ["baseline", "selected"]:
            for label in [0, 1]:
                m = cls[stage][k]["per_class_foldmean"][str(label)]
                rows.append([NAMES[k], "基线" if stage == "baseline" else "扫描最优", label] + [f(m[t]) for t in ["accuracy", "precision", "recall", "f1", "auc"]])
    for label in [0, 1]:
        m = dc["per_class_foldmean"][str(label)]
        rows.append(["多数类参考", "固定", label] + [f(m[t]) for t in ["accuracy", "precision", "recall", "f1", "auc"]])
    report.append(table(["模型", "设置", "视作正例的类别", "accuracy", "precision", "recall", "F1", "AUC"], rows,
        "负类以 -decision_function 为分数；二分类 one-vs-rest accuracy 和 AUC 对两类相同，逐类 precision/recall/F1 则不同。负类 recall 即 specificity，正类 recall 即 sensitivity。"))
    tn, fp, fn, tp = cm.ravel()
    report += ["![OOF 混淆矩阵](figures/confusion.png)\n\n"
        f"按 AUC 选择的线性 SVM 的 303 行 OOF 混淆矩阵为 `[[{tn}, {fp}], [{fn}, {tp}]]`（行=真实、列=预测，类别顺序 0/1）。"
        f"汇总敏感性为 {tp}/({tp}+{fn})={f(tp/(tp+fn))}，特异性为 {tn}/({tn}+{fp})={f(tn/(tn+fp))}；"
        f"精确率为 {tp}/({tp}+{fp})={f(tp/(tp+fp))}，分母是预测阳性，与 recall 的真实阳性分母不同。"
        "汇总比率与上表折均比率可能略有差异，不能混用。筛查若更重视避免漏诊，需要预先定义代价并在独立验证中选阈值，"
        "不能只依据 AUC 或默认 SVM 阈值宣称已适合临床使用。\n\n"]
    report.append(table(["C=1 模型", "错误口径：硬标签 AUC", "正确口径：连续分数 AUC", "差值"],
        [[NAMES[k], f(v["mean"]["hard_auc"]), f(v["mean"]["auc"]), f(v["mean"]["auc"] - v["mean"]["hard_auc"])] for k, v in bc.items()],
        "硬标签会让 RBF 看起来略优，而连续分数使线性核更优；没有报错不代表指标口径正确。此表故意保留错误口径作反例，不用于主结论。"))

    report += ["## 5. 回归实验\n\n### 5.1 总表\n\n单元格依次为 **R² / MAE / RMSE**。\n\n"]
    report.append(table(["方法", "基线（固定超参）", "我的最优（扫描后）", "最优参数", "相对 dummy 的 R² 提升"],
        [[NAMES[k], metrics(br["tree" if k == "pruned" else k], "reg"), metrics(reg["selected"][k], "reg"),
          str(reg["selected"][k]["config"]), f(reg["selected"][k]["mean"]["r2"] - dr["mean"]["r2"])] for k in ["tree", "pruned", "ridge"]] +
        [["训练均值参考", metrics(dr, "reg"), metrics(dr, "reg"), "每折仅拟合训练均值", "0"]],
        "岭回归优于本次树模型，调 alpha 的增益有限；树的固定深度 3 已是该深度网格最优。后剪枝一行以同一官方深度 3 树作课程基线，未把它误称为未剪枝树。"))
    report += ["### 5.2 深度、叶子样本数和后剪枝\n\n"]
    report.append(table(["max_depth", "R²", "MAE", "RMSE", "训练 R²", "平均叶数", "实际深度均值", "叶样本中位数均值", "≤3样本叶比例", "基线 R²", "dummy R²"],
        [[str(r["config"]["max_depth"])] + [f(r["mean"][k]) for k in ["r2", "mae", "rmse", "train_r2", "leaves", "depth", "leaf_samples_median", "small_leaf_fraction"]] +
         [f(br["tree"]["mean"]["r2"]), f(dr["mean"]["r2"])] for r in reg["depth"]],
        "深度超过 3 后没有获得更好 R²；完整树的叶子过小，局部均值受少数个体甚至单例支配，方差增大。"))
    report += [f"深度 3 的平均叶数 {f(depth3['mean']['leaves'], 1)}，完整树增到 {f(unlimited['mean']['leaves'], 1)}；"
               f"完整树训练 R²={f(unlimited['mean']['train_r2'])}，验证 R²={f(unlimited['mean']['r2'])}，"
               f"≤3 样本的叶子占 {f(unlimited['mean']['small_leaf_fraction']*100, 1)}%。"
               "这把“过拟合”落实为少量样本估计叶均值的噪声问题，而不是只贴标签。\n\n"
               "后剪枝候选必须由训练数据产生：每折先在填补后的训练子集运行 `cost_complexity_pruning_path`，"
               "对去重后的 alpha 序列取 `floor(q*(L-1))` 对应的真实候选，随后以该 ccp_alpha 训练。"
               "统一扫描路径位置 q，避免先在全表生成候选、让验证标签进入剪枝方案。q 是候选索引比例，不是节点删去比例。"
               "这也意味着各折 alpha 不同；下表同时给出 q、alpha 范围和结构，`results/regression.json` 保存每折的确切值。\n\n"]
    report.append(table(["q", "ccp_alpha 范围", "R²", "平均叶数", "平均深度", "未剪枝 R²", "课程基线 R²", "dummy R²"],
        [[r["config"]["q"], f(min(t["ccp_alpha"] for t in r["folds"]), 6) + ".." + f(max(t["ccp_alpha"] for t in r["folds"]), 6),
          f(r["mean"]["r2"]), f(r["mean"]["leaves"], 1), f(r["mean"]["depth"], 1), f(unlimited["mean"]["r2"]), f(depth3["mean"]["r2"]), f(dr["mean"]["r2"])] for r in reg["prune"]],
        "后剪枝改善完整树，但本次 q 网格下仍不如预剪枝深度 3；不能宣称后剪枝总优，也不能由此反驳“预剪枝有时可能剪早”。"))
    report.append(table(["折", "选中 q", "实际 ccp_alpha", "叶数", "深度", "R²"],
        [[r["fold"] + 1, rp["config"]["q"], f(r["ccp_alpha"], 6), r["leaves"], r["depth"], f(r["r2"])] for r in rp["folds"]],
        "相同路径位置并不产生相同数值 alpha，折间结构也有差异；这揭示小样本树的稳定性限制。"))
    report += ["预剪枝在生长过程中限制深度，后剪枝先允许完整分裂再以 `叶内误差 + alpha*叶数` 权衡裁剪。"
               "后者有机会保留必须先经过中间分裂才能获得的收益，但搜索方式、样本量与候选网格都会影响结果；"
               "本次未观察到其超过预剪枝的证据。\n\n"
               "![树复杂度](figures/tree_complexity.png)\n\n![剪枝后的完整树](figures/pruned_tree.png)\n\n"
               f"结构图仅用于解释：在全部 303 行上按选中 q={rp['config']['q']} 重新拟合，实际 alpha={f(prune_model.alpha_,6)}；"
               "不把此图的全表训练结果用于验证指标。根节点按 thal≤4.5 分开正常编码 3 与异常编码 6/7；"
               "左支按 ca≤0.5 区分 0 与至少 1 支，右支按 oldpeak≤0.7 区分较低和较高的 ST 压低。"
               "这些关联与检查信息一致，但是依赖昂贵/造影信息的描述，不能作为未检查人群的可部署筛查规则，也不是因果诊断。\n\n"]
    report += ["### 5.3 岭回归、系数和稀疏性检查\n\n"]
    report.append(table(["alpha", "R²", "MAE", "RMSE", "系数恰为零个数", "固定 alpha=1 R²", "dummy R²"],
        [[r["config"]["alpha"], f(r["mean"]["r2"]), f(r["mean"]["mae"]), f(r["mean"]["rmse"]), co["zero_count"], f(br["ridge"]["mean"]["r2"]), f(dr["mean"]["r2"])]
         for r, co in zip(reg["ridge"], reg["coefficients"]["ridge"])],
        "alpha=10 最好，但比 alpha=1 提升很小；极强正则化导致欠拟合。代码 alpha 对应讲义 λ，与 SVM 对偶乘子 αᵢ 无关。"))
    lasso_diag = next(r for r in reg["coefficients"]["lasso"] if r["alpha"] == .1)
    active_rate = np.mean(np.abs(np.array(lasso_diag["fold_coef"])) > 0, axis=0)
    report.append(table(["特征", "Ridge alpha→0（0.01）", "最优 Ridge alpha=10", "线性 SVM 系数", "Lasso alpha=0.1 非零折比例"],
        [[name, f(near_ols["full_coef"][i]), f(ridge_coef[i]), f(lin_coef[i]), f(active_rate[i], 1)] for i, name in enumerate(features)],
        "系数按每个标准差解释，来自全表重拟合、只作描述；岭的收缩总体较弱。分类与回归任务不能直接比较系数绝对单位。离散编码的正负不等于类别存在真实顺序。"))
    report += [f"两组岭系数的最大绝对改变量为 {f(max(abs(ridge_coef - np.array(near_ols['full_coef']))))}。"
               f"线性分类绝对系数前五为 {', '.join(class_top)}，岭回归前五为 {', '.join(reg_top)}，重合为 {', '.join(overlap)}。"
               "这提供共同信息来源的旁证，但系数受尺度、编码与共线性影响；重要性不重合也不必然意味着程序错误。\n\n"]
    report.append(table(["Lasso alpha（辅助诊断）", "R²", "MAE", "RMSE", "零系数数", "Lasso固定0.01 R²", "Lasso扫描最优 R²", "dummy R²"],
        [[r["config"]["alpha"], f(r["mean"]["r2"]), f(r["mean"]["mae"]), f(r["mean"]["rmse"]), co["zero_count"], f(reg["lasso"][1]["mean"]["r2"]), f(best(reg["lasso"], "r2")["mean"]["r2"]), f(dr["mean"]["r2"])]
         for r, co in zip(reg["lasso"], reg["coefficients"]["lasso"])],
        "Lasso 会产生精确零，alpha=1 起全部 13 个系数为零并退化到折内均值；此处只验证题目要求的稀疏性论断，不事后替换预定主模型来追逐分数。"))
    report += ["本次所有扫描的岭系数均非零，符合 L2 通常不产生稀疏解的性质，但“岭系数永远不能为零”并非数学定理："
               "特征与残差正交等特殊数据可使某项恰好为零。Lasso 的全零解 R² 为负数源于训练/验证均值不一致，不是程序错误。\n\n"]
    report.append(table(["特征对", "Pearson r"], [[a + " / " + b, f(r)] for _, a, b, r in pairs[:5]],
        "存在中等相关结构，但不能直接称为全部特征高度共线；离散编码的 Pearson 相关也依赖编码方式。"))
    report += ["在相关特征上，Lasso 可有多个近似替代的稀疏解释，表中非零折比例可检查选择是否稳定；"
               "本实验只有五个重叠训练集，不能据此证明“选择近乎随机”，更不能把一个被置零的特征认定为临床无用。"
               "岭回归在相关方向上平滑收缩，符合共享信息时的常见用途，但本数据并未证明高度相关是它胜过树的唯一原因。\n\n"
               "![正则化与系数](figures/regularization.png)\n\n"]
    report += ["### 5.4 R² 与 MAE 的真实逆序\n\n"]
    by_r2 = sorted(reg["depth"], key=lambda r: r["mean"]["r2"], reverse=True)
    by_mae = sorted(reg["depth"], key=lambda r: r["mean"]["mae"])
    rank_mae = {str(r["config"]["max_depth"]): i + 1 for i, r in enumerate(by_mae)}
    report.append(table(["深度", "R² 排名", "MAE 排名", "R²", "MAE", "基线 d=3 R²/MAE", "dummy R²/MAE"],
        [[str(r["config"]["max_depth"]), i + 1, rank_mae[str(r["config"]["max_depth"] )], f(r["mean"]["r2"]), f(r["mean"]["mae"]),
          f(depth3["mean"]["r2"]) + "/" + f(depth3["mean"]["mae"]), f(dr["mean"]["r2"]) + "/" + f(dr["mean"]["mae"])] for i, r in enumerate(by_r2)],
        "按 R² 树选 d=3，按 MAE 树会改选 d=4。所有主模型候选合起来，最优仍是岭 alpha=10，不能为了讨论而捏造整体赢家变更。"))
    report.append(table(["深度", "绝对误差>1的人数", "这些人的平方误差占比", "绝对误差占比", "最大误差", "真实→预测"],
        [[t["depth"], t["large_count"], f(t["large_sse_fraction"]), f(t["large_sae_fraction"]), f(t["worst_error"]),
          f(t["worst_true"], 1) + "→" + f(t["worst_pred"])] for t in abl["error_tails"]],
        "少量大误差贡献大部分平方误差，因此降低典型绝对误差不保证改善 R²；这里保留 d=5 数值，明确它不是本次发生逆序的配对。"))
    report += ["主准则采用 R²，以关注解释能力并更重罚大等级误差；同时完整报告 MAE，避免只展示有利指标。"
               "从计算上，R² 对每折 SSE 按该折 SST 归一化，再等权平均，故总体 SSE 占比只是机制旁证，不能精确替代折均 R²。\n\n"]

    report += ["## 6. 四项消融与对照\n\n### 6.1 移除 ca、thal\n\n"
               "为隔离特征影响，移除后冻结原基线及最优模型的超参数；没有对删列方案再次调参。分类列为 AUC，回归列为 R²。\n\n"]
    rows = []
    for name, entries in abl["feature"].items():
        group, key = (cls, "auc") if name in ["linear", "rbf"] else (reg, "r2")
        rows.append([NAMES[name], key, f(group["baseline"][name]["mean"][key]), f(entries["baseline"]["mean"][key]),
                     f(group["selected"][name]["mean"][key]), f(entries["selected"]["mean"][key]),
                     f(entries["selected"]["mean"][key] - group["selected"][name]["mean"][key]), "0.5000" if key == "auc" else f(dr["mean"]["r2"])])
    report.append(table(["模型", "指标", "基线全列", "基线删列", "最优全列", "最优删列", "最优变化", "dummy"], rows,
        "SVM 与岭回归下降，回归树 R² 反而提高，方向并不一致；删掉相关信息可能同时减少小样本树的结构方差。"))
    report += ["ca 来自造影，thal 来自灌注显像，后者并不逻辑上意味着已完成造影；共同问题是它们在廉价常规初筛时通常不可用。"
               "随机分折并不能消除这种部署时点的信息不可得性。用于造影前低成本初筛时应优先报告删列结果；"
               "如果任务明确为这些检查之后的风险描述，允许使用须写明条件。树的改善只支持方差解释的可能性，"
               "不是“这两项检查没有价值”的证据，也没有证明删列方案已达临床标准。\n\n"]
    report += ["### 6.2 标准化与 C 漂移\n\n"]
    rows = []
    for name, stages in abl["scaling"].items():
        for stage, results in stages.items():
            selected = best(results, "auc")
            baseline = next(r for r in results if r["config"]["C"] == 1)
            rows.append([NAMES[name], stage, str([r["config"]["C"] for r in results]),
                         f(baseline["mean"]["auc"]), selected["config"]["C"], f(selected["mean"]["auc"]), "0.5000"])
    report.append(table(["核", "预处理", "共同 C 网格", "基线 C=1 AUC", "最优 C", "最优 AUC", "dummy"], rows,
        "线性最优 C 从 0.01 漂移到原始尺度网格上边界 1；RBF gamma='scale' 时从 0.1 漂移到 100。边界最优仅代表已扫描值，不证明更大的 C 无益。"))
    report.append(table(["核", "预处理", "C", "AUC", "训练 AUC", "基线 C=1 AUC", "dummy"],
        [[NAMES[name], stage, r["config"]["C"], f(r["mean"]["auc"]), f(r["mean"]["train_auc"]),
          f(next(t for t in rows_ if t["config"]["C"] == 1)["mean"]["auc"]), "0.5000"]
         for name, stages in abl["scaling"].items() for stage, rows_ in stages.items() for r in rows_],
        "两个尺度分别重扫 C，区分了尺度作用和固定超参数失配；原始线性核大 C 计算成本较高，因此该项预先限定为四点共同网格。"))
    report += ["SVM 的内积、欧氏距离与正则化惩罚受特征单位影响；尺度改变有效几何，也改变 C 的合适范围。"
               "RBF 的 gamma='scale' 会随总体方差自动变动，所以这一对照比较完整预处理策略，不能把全部差异归给某一列或单独的 C。"
               "树按某列的排序和阈值分区，正的线性缩放通常保留候选分区，故无须标准化；有限精度与相等候选时的实现差异仍可能存在。\n\n"]
    report += ["### 6.3 十个 80/20 划分\n\n固定深度 3，按二分类标签分层，每次仅训练集拟合填补器，种子固定为 0–9。\n\n"]
    report.append(table(["seed", "单次 R²", "固定五折基线/最优 d=3 R²", "训练均值五折参考 R²"],
        [[s["seed"], f(s["r2"]), f(rt["mean"]["r2"]), f(dr["mean"]["r2"])] for s in abl["single_splits"]],
        f"单次最小 {f(split_r2.min())}、最大 {f(split_r2.max())}、标准差 {f(split_r2.std(ddof=0))}（ddof=0）；种子选择足以改变评价。"))
    report += ["十个划分互相重叠，不是十个独立数据集，也不是置信区间。它们与课程固定折均值不同不构成实现错误；"
               "五折也不能消除小样本与人群来源偏差，但比挑选单个有利划分更能暴露不稳定性。\n\n"]
    report += ["### 6.4 二次多项式容量对照\n\n先在训练折标准化原始列，再 `PolynomialFeatures(2, include_bias=False)`，"
               "再在训练折标准化展开后的 104 列，最后 Ridge。保留同一折，扫描更强的正则化。\n\n"]
    report.append(table(["二次 alpha", "二次 R²", "二次 MAE", "二次 RMSE", "一次基线 alpha=1 R²", "一次最优 R²", "dummy R²"],
        [[r["config"]["alpha"], f(r["mean"]["r2"]), f(r["mean"]["mae"]), f(r["mean"]["rmse"]), f(br["ridge"]["mean"]["r2"]), f(rr["mean"]["r2"]), f(dr["mean"]["r2"])] for r in abl["polynomial"]],
        f"即使二次模型选 alpha={polynomial['config']['alpha']}，R²={f(polynomial['mean']['r2'])} 仍低于一次岭回归；增加容量在当前数据和网格内无益。"))
    report += ["与深树相似，更多自由度可能拟合噪声；强正则化缓解但没有逆转劣势。"
               "这不等于证明真实关系完全线性：有限样本、离散编码、网格和交互展开方式都可能限制非线性收益。\n\n"
               "![划分和容量消融](figures/ablations.png)\n\n"]

    conversion_rows = abl["conversion"]
    report += ["## 7. 回归转分类与讨论题证据\n\n用 OOF 回归预测作为连续分数算折均 AUC，再以 `prediction > threshold` 输出类别。"
               "这些阈值是预列的敏感性对照，不能把在相同五折上看过结果的阈值当作独立验证后的部署阈值。\n\n"]
    report.append(table(["模型", "阈值", "accuracy", "precision", "recall", "F1", "连续分数 AUC", "SVM基线 AUC", "SVM最优 AUC"],
        [[NAMES[r["model"]], r["threshold"]] + [f(r[k]) for k in ["accuracy", "precision", "recall", "f1", "auc"]] + [f(bc["linear"]["mean"]["auc"]), f(cl["mean"]["auc"])] for r in conversion_rows] +
        [["SVM 线性核基线", "decision>0"] + [f(bc["linear"]["mean"][k]) for k in ["accuracy", "precision", "recall", "f1", "auc"]] + [f(bc["linear"]["mean"]["auc"]), f(cl["mean"]["auc"])],
         ["SVM 线性核最优", "decision>0"] + [f(cl["mean"][k]) for k in ["accuracy", "precision", "recall", "f1", "auc"]] + [f(bc["linear"]["mean"]["auc"]), f(cl["mean"]["auc"])],
         ["SVM RBF 最优", "decision>0"] + [f(cr["mean"][k]) for k in ["accuracy", "precision", "recall", "f1", "auc"]] + [f(bc["linear"]["mean"]["auc"]), f(cl["mean"]["auc"])],
         ["多数类参考", "总输出0"] + [f(dc["mean"][k]) for k in ["accuracy", "precision", "recall", "f1", "auc"]] + [f(bc["linear"]["mean"]["auc"]), f(cl["mean"]["auc"])]],
        "岭回归排序接近 SVM，阈值改变 accuracy/F1/recall 而不改变连续 AUC；默认 0.5 与 1.0 能给出不同的优劣叙述。"))
    ridge05 = next(r for r in conversion_rows if r["model"] == "ridge" and r["threshold"] == .5)
    ridge10 = next(r for r in conversion_rows if r["model"] == "ridge" and r["threshold"] == 1)
    analysis = f'''# Assignment 4：三题讨论

以下数字全部来自 `main.py` 生成的固定五折实验；“最优”仅指所声明网格内，仍存在选参乐观偏差。

## 1. 线性核与 RBF 核，哪个更好？

按预先选定的 AUC 标准，线性核 C={cl['config']['C']} 得到 {f(cl['mean']['auc'])}，略高于 RBF C={cr['config']['C']}、gamma={cr['config']['gamma']} 的 {f(cr['mean']['auc'])}，所以本次选择线性核。
不过 RBF 的 accuracy={f(cr['mean']['accuracy'])}、F1={f(cr['mean']['f1'])} 略高于线性核的 {f(cl['mean']['accuracy'])}、{f(cl['mean']['f1'])}，说明“更好”必须先说明指标。
非线性核在本次 AUC 比较中没有带来收益，这与当前编码下主要可辨别信息近似可线性排序相容，但不证明真实关系完全线性。
当 C=1、gamma=1 时训练 AUC={f(gamma1['mean']['train_auc'])} 而验证 AUC={f(gamma1['mean']['auc'])}，gamma=10 时验证进一步降到 {f(gamma10['mean']['auc'])}。
在 `exp(-gamma*||x-x'||²)` 中，gamma 增大使不同点的相似度快速趋零，模型围绕训练点局部拟合，从而出现很大的训练与验证差距。
在固定 C=1 基线上从线性换成 RBF，AUC 从 {f(bc['linear']['mean']['auc'])} 降到 {f(bc['rbf']['mean']['auc'])}；而将 RBF 的 gamma 调到 0.01，可提高到 {f(cr['mean']['auc'])}，所以此处正确调整超参数比换成更复杂的核更有收益。
最优双核差距只有 {f(cl['mean']['auc']-cr['mean']['auc'])}，没有独立测试支持显著性，结论限于本数据、预处理和扫描范围。

## 2. 两条任务线的结论是否一致？

分类线上线性核 AUC={f(cl['mean']['auc'])} 略优于 RBF 的 {f(cr['mean']['auc'])}，回归线上岭回归 R²={f(rr['mean']['r2'])} 明显高于预剪枝树的 {f(rt['mean']['r2'])}，两者共同支持简单模型在本次设置下已足够有竞争力。
不能将 AUC 或 accuracy 与 R² 的数值直接比较来断言哪项任务更容易，因为它们的目标和参考线不同。
绝对标准化系数前五的重合项为 {', '.join(overlap)}，为两条任务线利用共同信息提供旁证。
移除 ca、thal 后，最优线性 SVM AUC 从 {f(cl['mean']['auc'])} 降至 {f(abl['feature']['linear']['selected']['mean']['auc'])}，岭回归 R² 从 {f(rr['mean']['r2'])} 降至 {f(abl['feature']['ridge']['selected']['mean']['r2'])}，两者都受到了信息损失影响。
但同样删列使深度 3 树 R² 从 {f(rt['mean']['r2'])} 升至 {f(abl['feature']['tree']['selected']['mean']['r2'])}，说明方差与结构不稳定也会改变结论，不能把某次删列涨分解释为检查没有价值。
二次岭回归最优 R²={f(polynomial['mean']['r2'])} 仍落后于一次模型，结合深树退化，更合理的解释是小样本下复杂度成本超过当前设置可兑现的收益，而非证明没有非线性。
num 的二分类、五分类和数值回归会分别强调有无、各档判别与等级误差，因此任务之间只应相互检查、不能要求模型排序必然一致。

## 3. 回归模型能否用作分类器？

可以把岭回归对 num 的 OOF 预测作为连续分数，其折均 AUC={f(ridge05['auc'])}，接近线性 SVM 的 {f(cl['mean']['auc'])} 并略高于 RBF 的 {f(cr['mean']['auc'])}，但这里“接近”不等于已经做过等效性检验。
若改成阈值 0.5 的类别预测，岭回归 accuracy={f(ridge05['accuracy'])}、F1={f(ridge05['f1'])}，低于线性 SVM 的 {f(cl['mean']['accuracy'])}、{f(cl['mean']['f1'])}，所以在该阈值和指标下“回归模型不如分类器”成立。
将阈值改为 1.0 后，accuracy={f(ridge10['accuracy'])}、F1={f(ridge10['f1'])}，两者都超过本次线性 SVM 的相应值，说明同一回归排序可以因决策阈值而改变离散指标结论。
本实验还报告了 0.3、0.7 的阈值，降低阈值提高敏感性并牺牲精确率，而连续 AUC 不随这些二值化阈值变化。
回归模型没有显式接收 num>0 这个二值标签，但其训练目标 num 已包含该类别信息，不能说它完全没有接触分类相关监督。
拟合条件均值 E[num|X] 可能与 P(num>0|X) 同向变化，却同时受阳性严重程度影响，并不等于经过校准的患病概率，因此等级误差目标与分类边界目标不完全一致。
阈值和模型均已在同一固定折上比较，不能将事后选择的 1.0 宣称为临床最优阈值，真正使用前仍需独立验证与明确的漏诊/误诊代价。
'''
    (ROOT / "analysis.md").write_text(analysis, encoding="utf-8")
    report += ["完整三题回答（每题 7 句）见 [analysis.md](analysis.md)。\n\n"]
    report += ["## 8. 实验日志：预期、反例与验证\n\n"
               "以下是本次实际运行发现的反直觉结果；“预期”指实验方案中的待检验猜想，不冒充独立学习经历。\n\n"]
    report.append(table(["待检验预期", "实际反例", "可检验解释", "已经执行的验证与边界"], [
        ["RBF 更灵活，应更好", f"固定基线 AUC：线性 {f(bc['linear']['mean']['auc'])} > RBF {f(bc['rbf']['mean']['auc'])}", "更高方差掩盖非线性收益，或硬标签 AUC 导致误判", "双核扫描、训练/验证 AUC、连续/硬标签配对；支持过拟合解释但不证明关系完全线性"],
        ["删除有信息的列应让每个模型变差", f"树 R² {f(rt['mean']['r2'])}→{f(abl['feature']['tree']['selected']['mean']['r2'])}，岭 {f(rr['mean']['r2'])}→{f(abl['feature']['ridge']['selected']['mean']['r2'])}", "树的分裂结构可能对小样本噪声敏感", "同折同超参删列，同时记录训练/验证与叶结构；树训练拟合下降而验证提高，支持方差解释，未作因果证明"],
        ["树 d=3/5 会复现题面指标逆序", f"d=5 R²={f(depth5['mean']['r2'])}、MAE={f(depth5['mean']['mae'])} 均劣于 d=3；真实逆序在 d=3/4", "当前数据/软件输出与题面示例不同，平方损失受大误差影响", "独立基线逐项对齐、保留 d=5，重新按两指标排序，并检查 OOF 误差尾部"],
        ["加入二次特征能提高性能", f"最优二次 R²={f(polynomial['mean']['r2'])} < 一次 {f(rr['mean']['r2'])}", "104 列相对 303 行增加估计方差", "同折 Pipeline 内展开并扫描 1..10000 正则化；当前网格无收益，不排除其他编码"],
        ["常数均值参考的 R² 必为0", f"真实折内 dummy R²={f(dr['mean']['r2'])}", "训练均值与测试均值不同", "逐折训练 DummyRegressor，与强 Lasso 全零解比对；不是将验证均值送入模型"]
    ], "每一条都有真实数字、可检验假设和实际检查，未通过编造异常来满足实验日志要求。"))
    report += ["## 9. 反思、限制与 AI 使用声明\n\n"
        "最容易出现的错误是把数据处理放在折外、用硬标签算 AUC、把全表均值冒充训练均值、"
        "将图示全表模型与 OOF 评分混用，以及在同一折上选参后宣称得到独立泛化估计。"
        "本项目通过固定折完整性断言、官方脚本逐项对照、训练子集预处理检查、连续/硬标签反例、"
        "逐折保存预测与剪枝 alpha 来核验这些问题；具体自动检查见 `test_protocol.py`。"
        "实验小且单中心，未做外部人群、时间切分、概率校准或临床效用评价；下一步优先是 one-hot 编码敏感性和独立验证，"
        "不把增加禁用的集成/深度模型作为解决办法。\n\n"
        "**工具与分工。** 使用 OpenAI Codex 辅助读取题面、编写代码、设计验证、运行本地实验、生成图表与分析文字；"
        "使用 Python、NumPy、pandas、scikit-learn 和 matplotlib 完成计算。报告中的解释也经过 AI 辅助，"
        "不声称已经由学生独立推导、独立复核或掌握。没有使用他人的 Cleveland 完整实验报告，也没有使用随机森林、Boosting 或深度学习。\n\n"
        "**具体纠错。** AI 的初始实验方案沿用了题面深度 3 与 5 的逆序例子，实际检查却发现当前输出在这对深度上没有逆序；"
        "随后保留该失败配对，并改用完整扫描中实际发生逆序的深度 3 与 4，同时保存尾部误差证据。"
        "另核查了 C 的惩罚方向、训练均值 R² 和过大 gamma“等于最近邻”的措辞，避免把题面或 AI 文字不经验证直接当结论。"
        "上述纠错和实验核验由本次辅助工作流程执行，没有虚构学生本人完成了额外手工验证。\n\n"
        "**复现与引用。** 数值全部由本次本地脚本实际得出；公开资料只用于核查算法/API 语义。"
        "教师数据说明与基线是复现标准，未复制其训练循环作为自己的代码。未手工绘制报告图；所有表图由 main.py 生成。\n\n"
        "## 10. 资料来源\n\n"
        "- 课程《Medical Data Classification and Regression (Assignment - 4)》2026-11-11 版，第 2、4–8 节；随附 `assignment4-data/README.md`、`splits.json`、`baselines.py`（内容哈希见 metadata.json）。\n"
        "- Detrano 等，UCI Heart Disease 数据集（1988），[UCI 数据集主页](https://archive.ics.uci.edu/dataset/45/heart+disease)；本实验使用课程提供副本，不另换数据。\n"
        "- [scikit-learn SVC 文档](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)：C 与正则化方向、连续 decision_function。\n"
        "- [scikit-learn R² 文档](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)：R² 定义及负值。\n"
        "- [scikit-learn 代价复杂度剪枝示例](https://scikit-learn.org/stable/auto_examples/tree/plot_cost_complexity_pruning.html)：训练子集剪枝路径与 ccp_alpha。\n"
        "- OpenAI Codex，本次 Assignment 4 辅助编程与分析对话，2026-11-12；使用范围与核验方式见上一节。\n"]
    (ROOT / "report.md").write_text("".join(report), encoding="utf-8")
