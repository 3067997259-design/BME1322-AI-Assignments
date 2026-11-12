"""Protocol checks: leakage, scoring convention, data identity and complete artifacts."""
import json
from pathlib import Path
import re
import unittest

import numpy as np
from sklearn.model_selection import cross_val_score
from common import ROOT, load_data, make_pipeline, evaluate


class ProtocolChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.X, cls.y, cls.cv, cls.hashes = load_data(ROOT.parent / "assignment4-data")

    def test_official_fixed_fold_identity(self):
        self.assertEqual(self.hashes["splits.json"], "de439daddfaa833a8badff06f5587d00901fd3dc459527a0c680cee09e7f1537")
        self.assertEqual(self.hashes["heart_cleveland.csv"], "953d45066c221ee00cf8de72cfa4ab2086eb4e231fef6dda8fc3051b17840e61")
        np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in self.cv])), np.arange(303))

    def test_preprocessing_uses_training_statistics(self):
        X = np.array([[1., np.nan], [3., 2.], [5., 4.], [1000., 3000.]])
        y = np.array([0., 1., 2., 4.])
        pipe = make_pipeline({"kind": "ridge", "alpha": 1}).fit(X[:3], y[:3])
        np.testing.assert_allclose(pipe.named_steps["impute"].statistics_, [3., 3.])
        np.testing.assert_allclose(pipe.named_steps["scale"].mean_, [3., 3.])
        before = pipe.named_steps["impute"].statistics_.copy()
        pipe.predict(X[3:])
        np.testing.assert_array_equal(before, pipe.named_steps["impute"].statistics_)

    def test_validation_labels_do_not_change_fold_pruning(self):
        config = {"kind": "pruned", "q": .85}
        original = evaluate(self.X, self.y, self.cv, config, "reg")
        altered = self.y.copy()
        test = self.cv[0][1]
        altered[test] = 100 + np.arange(len(test))
        changed = evaluate(self.X, altered, self.cv, config, "reg")
        np.testing.assert_array_equal(np.asarray(original["prediction"])[test], np.asarray(changed["prediction"])[test])
        self.assertEqual(original["folds"][0]["ccp_alpha"], changed["folds"][0]["ccp_alpha"])

    def test_continuous_auc_and_reference_aggregation(self):
        y = (self.y > 0).astype(int)
        config = {"kind": "linear", "C": 1}
        got = evaluate(self.X, y, self.cv, config, "cls")
        expected = cross_val_score(make_pipeline(config), self.X, y, cv=self.cv, scoring="roc_auc").mean()
        self.assertAlmostEqual(got["mean"]["auc"], expected, places=12)
        self.assertGreater(got["mean"]["auc"] - got["mean"]["hard_auc"], .05)
        config = {"kind": "ridge", "alpha": 1}
        got = evaluate(self.X, self.y, self.cv, config, "reg")
        expected = np.sqrt(-cross_val_score(make_pipeline(config), self.X, self.y, cv=self.cv, scoring="neg_mean_squared_error").mean())
        self.assertAlmostEqual(got["mean"]["rmse"], expected, places=12)

    def test_dummy_and_constant_lasso_agree(self):
        dummy = evaluate(self.X, self.y, self.cv, {"kind": "dummy_reg"}, "reg")
        lasso = evaluate(self.X, self.y, self.cv, {"kind": "lasso", "alpha": 10}, "reg")
        np.testing.assert_allclose(dummy["prediction"], lasso["prediction"], atol=1e-12)
        self.assertLess(dummy["mean"]["r2"], 0)
        for fold, (tr, te) in enumerate(self.cv):
            np.testing.assert_allclose(np.asarray(dummy["prediction"])[te], self.y[tr].mean())

    def test_required_baselines_and_report_assets(self):
        checks = json.loads((ROOT / "results/baseline_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(len(checks), 19)
        self.assertLessEqual(max(abs(c["delta"]) for c in checks), .01)
        report = (ROOT / "report.md").read_text(encoding="utf-8")
        paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report)
        self.assertGreaterEqual(len(paths), 8)
        for path in paths:
            self.assertTrue((ROOT / path).is_file(), path)
        self.assertIn("AI 使用声明", report)
        self.assertNotIn("TODO", report)


if __name__ == "__main__":
    unittest.main()
