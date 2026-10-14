"""BME1322 Assignment 2 —— 分类评估指标（自行实现，不依赖 sklearn）。

讲义 4.3 / 6.4 节要求的指标：

* Accuracy
* Macro Precision / Macro Recall / Macro F1
* Confusion Matrix（行 = 真实类别，列 = 预测类别）

约定
----
* 混淆矩阵 ``cm[i, j]`` = 真实类别为 ``labels[i]`` 而被预测为 ``labels[j]`` 的样本数。
* 某一类若在预测中从未出现（分母为 0），其 precision / recall / f1 记为 0.0，
  并在 ``zero_division`` 字段中记录，避免静默产生 ``nan``。
* Macro 指标 = 各类指标的算术平均（不按类样本数加权）。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "confusion_matrix",
    "accuracy",
    "per_class_metrics",
    "macro_metrics",
    "evaluate",
    "format_confusion_matrix",
]


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """返回混淆矩阵，shape ``(len(labels), len(labels))``。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 与 y_pred 长度不一致：{y_true.shape} vs {y_pred.shape}")
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels).ravel()
    index = {int(v): k for k, v in enumerate(labels)}
    cm = np.zeros((labels.size, labels.size), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            cm[index[t], index[p]] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    """整体准确率。"""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.size == 0:
        raise ValueError("y_true 为空")
    return float(np.mean(y_true == y_pred))


def per_class_metrics(cm: np.ndarray, labels=None) -> dict:
    """由混淆矩阵导出每一类的 precision / recall / f1 / support。"""
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.shape[0]
    if cm.shape[0] != cm.shape[1]:
        raise ValueError("混淆矩阵必须是方阵")
    if labels is None:
        labels = np.arange(n)
    labels = np.asarray(labels).ravel()

    tp = np.diag(cm)
    pred_total = cm.sum(axis=0)   # 每一列：被预测为该类的总数（TP + FP）
    true_total = cm.sum(axis=1)   # 每一行：该类真实样本总数（TP + FN）

    zero_div = []
    precision = np.zeros(n, dtype=np.float64)
    recall = np.zeros(n, dtype=np.float64)
    f1 = np.zeros(n, dtype=np.float64)
    for c in range(n):
        if pred_total[c] > 0:
            precision[c] = tp[c] / pred_total[c]
        else:
            zero_div.append({"class": int(labels[c]), "metric": "precision"})
        if true_total[c] > 0:
            recall[c] = tp[c] / true_total[c]
        else:
            zero_div.append({"class": int(labels[c]), "metric": "recall"})
        denom = precision[c] + recall[c]
        f1[c] = (2.0 * precision[c] * recall[c] / denom) if denom > 0 else 0.0

    return {
        "labels": [int(v) for v in labels],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": true_total.astype(np.int64),
        "zero_division": zero_div,
    }


def macro_metrics(cm: np.ndarray, labels=None) -> dict:
    """Macro Precision / Macro Recall / Macro F1。"""
    per = per_class_metrics(cm, labels)
    return {
        "macro_precision": float(np.mean(per["precision"])),
        "macro_recall": float(np.mean(per["recall"])),
        "macro_f1": float(np.mean(per["f1"])),
    }


def evaluate(y_true, y_pred, labels=None) -> dict:
    """一次性算出讲义要求的全部指标，返回可直接 JSON 序列化的字典。"""
    labels = np.unique(np.asarray(y_true).ravel()) if labels is None else np.asarray(labels).ravel()
    cm = confusion_matrix(y_true, y_pred, labels)
    per = per_class_metrics(cm, labels)
    out = {
        "n_samples": int(np.asarray(y_true).size),
        "accuracy": accuracy(y_true, y_pred),
        **macro_metrics(cm, labels),
        "per_class": {
            "labels": per["labels"],
            "precision": [round(float(v), 6) for v in per["precision"]],
            "recall": [round(float(v), 6) for v in per["recall"]],
            "f1": [round(float(v), 6) for v in per["f1"]],
            "support": [int(v) for v in per["support"]],
        },
        "confusion_matrix": cm.tolist(),
    }
    if per["zero_division"]:
        out["zero_division"] = per["zero_division"]
    return out


def format_confusion_matrix(cm: np.ndarray, labels=None, width: int = 6) -> str:
    """把混淆矩阵格式化成等宽文本表（便于写入报告）。"""
    cm = np.asarray(cm)
    if labels is None:
        labels = np.arange(cm.shape[0])
    header = "真\\预".ljust(width) + "".join(str(v).rjust(width) for v in labels) + "合计".rjust(width)
    lines = [header, "-" * len(header)]
    for i, v in enumerate(labels):
        row = str(v).ljust(width) + "".join(str(int(x)).rjust(width) for x in cm[i])
        lines.append(row + str(int(cm[i].sum())).rjust(width))
    lines.append("-" * len(header))
    col_tot = cm.sum(axis=0)
    lines.append("合计".ljust(width) + "".join(str(int(x)).rjust(width) for x in col_tot)
                 + str(int(cm.sum())).rjust(width))
    return "\n".join(lines)
