"""Naive Bayes 协议模型测试：正确性（对拍暴力实现）、数值稳定性、接口契约。"""

from __future__ import annotations

import inspect
import sys
import typing
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from assignment2.naive_bayes import NaiveBayesClassifier          # noqa: E402
from assignment2.tests._reference import brute_naive_bayes_scores  # noqa: E402


def make_data(n=300, f=12, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 256, size=(n, f)).astype(np.float64)
    y = rng.integers(0, n_classes, size=n)
    return X, y


class TestProtocol(unittest.TestCase):
    """讲义 2.1 节要求的接口必须逐字满足。"""

    def test_constructor_signature(self):
        sig = inspect.signature(NaiveBayesClassifier.__init__)
        self.assertEqual(list(sig.parameters), ["self", "alpha"])
        self.assertEqual(sig.parameters["alpha"].default, 1.0)
        # 模块启用 `from __future__ import annotations`，sig 里的注解是字符串；
        # 用 get_type_hints 解析成真正的类型再比较，避免 `is float` 这类误判。
        self.assertIs(typing.get_type_hints(NaiveBayesClassifier.__init__)["alpha"], float)

    def test_required_methods_exist(self):
        for name in ("fit", "predict", "predict_proba"):
            self.assertTrue(callable(getattr(NaiveBayesClassifier, name)), name)

    def test_fit_returns_self(self):
        X, y = make_data()
        model = NaiveBayesClassifier()
        self.assertIs(model.fit(X, y), model)

    def test_default_alpha_is_laplace(self):
        self.assertEqual(NaiveBayesClassifier().alpha, 1.0)
        self.assertEqual(NaiveBayesClassifier(alpha=0.5).alpha, 0.5)


class TestCorrectness(unittest.TestCase):
    """三种似然族都必须与「逐特征循环」的暴力定义逐元素一致。"""

    def test_bernoulli_matches_brute_force(self):
        X, y = make_data()
        model = NaiveBayesClassifier(alpha=1.0)
        model.likelihood = "bernoulli"
        model.binarize_threshold = 100.0
        model.fit(X, y)
        classes, ref = brute_naive_bayes_scores(
            X, y, 1.0, likelihood="bernoulli", binarize_threshold=100.0)
        np.testing.assert_allclose(model.classes_, classes)
        np.testing.assert_allclose(model.predict_log_joint(X), ref, atol=1e-9)

    def test_multinomial_matches_brute_force(self):
        X, y = make_data()
        model = NaiveBayesClassifier(alpha=0.3)
        model.likelihood = "multinomial"
        model.fit(X, y)
        classes, ref = brute_naive_bayes_scores(X, y, 0.3, likelihood="multinomial")
        np.testing.assert_allclose(model.predict_log_joint(X), ref, atol=1e-8)

    def test_discrete_matches_brute_force(self):
        X, y = make_data()
        model = NaiveBayesClassifier(alpha=2.0)
        model.likelihood = "discrete"
        model.n_bins = 5
        model.fit(X, y)
        classes, ref = brute_naive_bayes_scores(X, y, 2.0, likelihood="discrete", n_bins=5)
        np.testing.assert_allclose(model.predict_log_joint(X), ref, atol=1e-8)

    def test_predict_is_argmax_of_log_joint(self):
        X, y = make_data()
        for likelihood in ("bernoulli", "multinomial", "discrete"):
            model = NaiveBayesClassifier()
            model.likelihood = likelihood
            model.fit(X, y)
            expected = model.classes_[np.argmax(model.predict_log_joint(X), axis=1)]
            np.testing.assert_array_equal(model.predict(X), expected)

    def test_learns_a_separable_signal(self):
        """若某两个像素完全决定类别，模型必须学到。"""
        rng = np.random.default_rng(3)
        n = 400
        y = rng.integers(0, 2, size=n)
        X = np.zeros((n, 8))
        X[y == 1, 0] = 255
        X[y == 0, 1] = 255
        model = NaiveBayesClassifier().fit(X, y)
        self.assertGreater((model.predict(X) == y).mean(), 0.99)


class TestNumericsAndRobustness(unittest.TestCase):

    def test_probabilities_are_normalised(self):
        X, y = make_data()
        model = NaiveBayesClassifier().fit(X, y)
        p = model.predict_proba(X)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue((p >= 0).all())

    def test_no_underflow_with_784_features(self):
        """784 个特征连乘会下溢；用对数概率必须保持有限且判别力不变。"""
        rng = np.random.default_rng(5)
        X = rng.integers(0, 256, size=(50, 784)).astype(np.float64)
        y = rng.integers(0, 10, size=50)
        model = NaiveBayesClassifier().fit(X, y)
        scores = model.predict_log_joint(X)
        self.assertTrue(np.isfinite(scores).all())
        p = model.predict_proba(X)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((p.sum(axis=1) > 0.999).all())

    def test_zero_alpha_does_not_explode(self):
        X, y = make_data()
        model = NaiveBayesClassifier(alpha=0.0).fit(X, y)
        self.assertTrue(np.isfinite(model.predict_log_joint(X)).all())

    def test_unseen_feature_values_are_handled(self):
        """测试集里出现训练集没见过的灰度档时，平滑必须避免 log(0)。"""
        X, y = make_data()
        model = NaiveBayesClassifier(alpha=1.0).fit(X, y)
        X_new = np.full((5, X.shape[1]), 255.0)
        scores = model.predict_log_joint(X_new)
        self.assertTrue(np.isfinite(scores).all())

    def test_negative_alpha_rejected(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier(alpha=-1.0)

    def test_single_class_training(self):
        X, _ = make_data()
        y = np.zeros(X.shape[0], dtype=int)
        model = NaiveBayesClassifier().fit(X, y)
        np.testing.assert_array_equal(model.predict(X), np.zeros(X.shape[0], dtype=int))
        self.assertEqual(model.predict_proba(X).shape, (X.shape[0], 1))

    def test_accepts_28x28_input(self):
        rng = np.random.default_rng(7)
        X3 = rng.integers(0, 256, size=(20, 28, 28))
        y = rng.integers(0, 3, size=20)
        model = NaiveBayesClassifier().fit(X3, y)
        flat = X3.reshape(20, -1)
        np.testing.assert_array_equal(model.predict(X3), model.predict(flat))

    def test_input_is_not_modified(self):
        X, y = make_data()
        X_copy = X.copy()
        model = NaiveBayesClassifier()
        model.likelihood = "bernoulli"
        model.fit(X, y)
        model.predict(X)
        model.predict_proba(X)
        np.testing.assert_array_equal(X, X_copy)

    def test_deterministic(self):
        X, y = make_data()
        a = NaiveBayesClassifier(alpha=0.5).fit(X, y).predict(X)
        b = NaiveBayesClassifier(alpha=0.5).fit(X, y).predict(X)
        np.testing.assert_array_equal(a, b)

    def test_mismatched_shapes_rejected(self):
        X, y = make_data()
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit(X, y[:-1])
        model = NaiveBayesClassifier().fit(X, y)
        with self.assertRaises(ValueError):
            model.predict(X[:, :-1])

    def test_predict_before_fit_raises(self):
        X, _ = make_data()
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict(X)

    def test_predict_labels_come_from_training_set(self):
        X, y = make_data()
        model = NaiveBayesClassifier().fit(X, y)
        self.assertTrue(set(np.unique(model.predict(X))).issubset(set(np.unique(y))))

    def test_predict_log_proba_normalised(self):
        X, y = make_data()
        model = NaiveBayesClassifier().fit(X, y)
        lp = model.predict_log_proba(X)
        np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-12)


class TestSmoothingEffect(unittest.TestCase):

    def test_smoothing_avoids_zero_probability(self):
        """某个类别下某像素从未取过某个值；不做平滑会让该格概率为 0。"""
        # 类别 0 的像素 0 恒为 0，类别 1 恒为 255
        X = np.zeros((20, 4))
        y = np.zeros(20, dtype=int)
        X[:10, 0] = 0.0
        X[10:, 0] = 255.0
        y[10:] = 1
        model = NaiveBayesClassifier(alpha=1e-6)
        model.likelihood = "bernoulli"
        model.fit(X, y)
        # 把训练时未出现的组合喂进去，分数仍必须有限
        X_probe = np.tile([0.0, 255.0, 0.0, 255.0], (2, 1))
        self.assertTrue(np.isfinite(model.predict_log_joint(X_probe)).all())

    def test_alpha_scales_log_likelihood_magnitude(self):
        """alpha 越大，类条件概率越接近均匀，对数似然越平滑（极差变小）。"""
        X, y = make_data(n=400, f=30, n_classes=4)
        spread = []
        for alpha in (1e-3, 10.0):
            model = NaiveBayesClassifier(alpha=alpha).fit(X, y)
            s = model.predict_log_joint(X)
            spread.append(float(np.mean(np.ptp(s, axis=1))))
        self.assertLess(spread[1], spread[0])


if __name__ == "__main__":
    unittest.main()
