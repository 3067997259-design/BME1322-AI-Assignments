"""评估指标测试：混淆矩阵、逐类 P/R/F1、Macro 指标、零除处理。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from assignment2.metrics import (                                    # noqa: E402
    accuracy, confusion_matrix, evaluate, format_confusion_matrix, macro_metrics,
    per_class_metrics,
)


class TestConfusionMatrix(unittest.TestCase):

    def test_small_hand_example(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, 0]
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        expected = np.array([[1, 1, 0],
                             [0, 2, 0],
                             [1, 0, 1]])
        np.testing.assert_array_equal(cm, expected)

    def test_rows_sum_to_support(self):
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 10, size=500)
        y_pred = rng.integers(0, 10, size=500)
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(10))
        np.testing.assert_array_equal(cm.sum(axis=1), np.bincount(y_true, minlength=10))
        self.assertEqual(int(cm.sum()), 500)

    def test_length_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            confusion_matrix([0, 1], [0])


class TestMetrics(unittest.TestCase):

    def test_accuracy(self):
        self.assertAlmostEqual(accuracy([0, 1, 2, 2], [0, 1, 2, 0]), 0.75)

    def test_per_class_metrics_hand_computed(self):
        # 2 类，cm = [[3, 1], [2, 4]]
        cm = np.array([[3, 1], [2, 4]])
        per = per_class_metrics(cm, labels=[0, 1])
        # 类 0：precision = 3/5, recall = 3/4, f1 = 2pr/(p+r)
        self.assertAlmostEqual(per["precision"][0], 3 / 5)
        self.assertAlmostEqual(per["recall"][0], 3 / 4)
        self.assertAlmostEqual(per["f1"][0], 2 * (3 / 5) * (3 / 4) / (3 / 5 + 3 / 4))
        # 类 1：precision = 4/5, recall = 4/6
        self.assertAlmostEqual(per["precision"][1], 4 / 5)
        self.assertAlmostEqual(per["recall"][1], 4 / 6)
        np.testing.assert_array_equal(per["support"], [4, 6])

    def test_macro_is_unweighted_mean(self):
        cm = np.array([[8, 2], [1, 9]])
        per = per_class_metrics(cm, labels=[0, 1])
        macro = macro_metrics(cm, labels=[0, 1])
        self.assertAlmostEqual(macro["macro_precision"], float(np.mean(per["precision"])))
        self.assertAlmostEqual(macro["macro_recall"], float(np.mean(per["recall"])))
        self.assertAlmostEqual(macro["macro_f1"], float(np.mean(per["f1"])))

    def test_zero_division_is_reported_not_nan(self):
        # 类 2 从未被预测、也从未出现
        cm = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 0]])
        per = per_class_metrics(cm, labels=[0, 1, 2])
        self.assertTrue(np.isfinite(per["precision"]).all())
        self.assertTrue(np.isfinite(per["recall"]).all())
        self.assertTrue(np.isfinite(per["f1"]).all())
        self.assertEqual(per["precision"][2], 0.0)
        self.assertEqual(per["recall"][2], 0.0)
        self.assertEqual(per["f1"][2], 0.0)
        self.assertTrue(any(z["class"] == 2 for z in per["zero_division"]))

    def test_perfect_prediction(self):
        y = np.arange(10).repeat(3)
        cm = confusion_matrix(y, y, labels=np.arange(10))
        macro = macro_metrics(cm, labels=np.arange(10))
        self.assertAlmostEqual(macro["macro_precision"], 1.0)
        self.assertAlmostEqual(macro["macro_recall"], 1.0)
        self.assertAlmostEqual(macro["macro_f1"], 1.0)

    def test_evaluate_is_json_serialisable(self):
        import json
        y = np.arange(10).repeat(4)
        y_pred = (np.arange(10).repeat(4) + 1) % 10
        res = evaluate(y, y_pred)
        json.dumps(res)                      # 不能抛异常
        self.assertIn("accuracy", res)
        self.assertIn("confusion_matrix", res)
        self.assertIn("per_class", res)
        self.assertEqual(len(res["confusion_matrix"]), 10)

    def test_format_is_readable(self):
        cm = np.array([[1, 2], [3, 4]])
        text = format_confusion_matrix(cm, labels=[0, 1])
        self.assertIn("合计", text)
        # 表头 + 分隔线 + 2 行数据 + 分隔线 + 合计行
        self.assertEqual(len(text.splitlines()), 6)


if __name__ == "__main__":
    unittest.main()
