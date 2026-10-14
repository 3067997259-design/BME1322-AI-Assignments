"""贝叶斯网络测试：特征契约、结构约束、CPT 正确性、连通域对拍。"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import assignment2.bayes_net as bn                                    # noqa: E402
from assignment2.tests._reference import (                            # noqa: E402
    brute_bayes_net_scores, brute_components, brute_holes,
)


# ----------------------------------------------------------------------
# 合成图像：画方块、圆环，便于人工核对连通块与孔洞
# ----------------------------------------------------------------------

def make_images(n=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 40, size=(n, 28, 28)).astype(np.uint8)
    for k in range(n):
        r0, c0 = 3 + k, 4 + (k % 5)
        X[k, r0:r0 + 12, c0:c0 + 10] = 220          # 实心块：1 个连通块、0 个孔
    return X.reshape(n, -1)


def ring_image(fill_inner: bool):
    """实心方块；``fill_inner=False`` 时挖掉内部方块 → 1 个连通块、1 个孔。"""
    X = np.zeros((28, 28), dtype=np.uint8)
    X[4:24, 4:24] = 220
    if not fill_inner:
        X[8:20, 8:20] = 0
    return X


class TestProtocol(unittest.TestCase):

    def test_constructor_signature(self):
        sig = inspect.signature(bn.BayesNetClassifier.__init__)
        self.assertEqual(list(sig.parameters), ["self", "alpha"])
        self.assertEqual(sig.parameters["alpha"].default, 1.0)

    def test_required_symbols(self):
        for name in ("fit", "predict"):
            self.assertTrue(callable(getattr(bn.BayesNetClassifier, name)), name)
        self.assertTrue(callable(bn.extract_features))

    def test_fit_returns_self(self):
        X = make_images()
        y = np.arange(X.shape[0]) % 3
        model = bn.BayesNetClassifier()
        self.assertIs(model.fit(X, y), model)


class TestFeatureContract(unittest.TestCase):
    """讲义 4.2 节：6–12 个离散特征，每个 2–5 个取值。"""

    def test_shape_and_dtype(self):
        X = make_images(10)
        F = bn.extract_features(X)
        self.assertEqual(F.ndim, 2)
        self.assertEqual(F.shape[0], 10)
        self.assertEqual(F.shape[1], len(bn.FEATURE_ORDER))
        self.assertTrue(np.issubdtype(F.dtype, np.integer))

    def test_feature_count_in_range(self):
        self.assertGreaterEqual(len(bn.FEATURE_ORDER), 6)
        self.assertLessEqual(len(bn.FEATURE_ORDER), 12)

    def test_values_in_range(self):
        for X in (make_images(6), np.stack([ring_image(False), ring_image(True)]).reshape(2, -1)):
            F = bn.extract_features(X)
            for j, name in enumerate(bn.FEATURE_ORDER):
                card = len(bn.FEATURE_SPECS[name]["edges"]) + 1
                self.assertGreaterEqual(card, 2, name)
                self.assertLessEqual(card, 5, name)
                self.assertTrue((F[:, j] >= 0).all(), name)
                self.assertTrue((F[:, j] < card).all(), f"{name} 超出档位数 {card}")

    def test_accepts_28x28(self):
        X3 = make_images(4).reshape(4, 28, 28)
        np.testing.assert_array_equal(bn.extract_features(X3), bn.extract_features(X3.reshape(4, -1)))

    def test_input_not_modified(self):
        X = make_images(6)
        Xc = X.copy()
        bn.extract_features(X)
        np.testing.assert_array_equal(X, Xc)

    def test_bad_shape_rejected(self):
        with self.assertRaises(ValueError):
            bn.extract_features(np.zeros((3, 100)))

    def test_deterministic(self):
        X = make_images(6)
        np.testing.assert_array_equal(bn.extract_features(X), bn.extract_features(X))


class TestStructure(unittest.TestCase):

    def test_structure_is_valid(self):
        bn.validate_structure()          # 不合规会直接抛异常

    def test_description_matches_constraints(self):
        st = bn.structure_description()
        self.assertEqual(st["class_node"], "Y")
        self.assertGreaterEqual(st["n_feature_to_feature_edges"], 2)
        for name in st["feature_nodes"]:
            parents = st["feature_parents"][name]
            # 含类别节点后父节点总数不超过 2
            self.assertLessEqual(len(parents) + 1, 2, name)

    def test_acyclic_by_construction(self):
        order = {n: i for i, n in enumerate(bn.FEATURE_ORDER)}
        for child, parents in bn.FEATURE_PARENTS.items():
            for p in parents:
                self.assertLess(order[p], order[child],
                                f"边 {p}->{child} 违反拓扑序，可能成环")

    def test_validate_rejects_bad_structure(self):
        original_order, original_parents = bn.FEATURE_ORDER, dict(bn.FEATURE_PARENTS)
        try:
            bn.FEATURE_PARENTS = {k: () for k in bn.FEATURE_ORDER}
            with self.assertRaises(ValueError):
                bn.validate_structure()          # 只有 0 条特征边
        finally:
            bn.FEATURE_ORDER, bn.FEATURE_PARENTS = original_order, original_parents
        bn.validate_structure()


class TestCptCorrectness(unittest.TestCase):

    def setUp(self):
        X = make_images(40, seed=1)
        self.y = np.arange(40) % 4
        self.model = bn.BayesNetClassifier(alpha=1.0).fit(X, self.y)
        self.F = bn.extract_features(X)

    def test_log_joint_matches_brute_force(self):
        classes, ref = brute_bayes_net_scores(
            self.F, self.y, list(bn.FEATURE_ORDER), dict(bn.FEATURE_PARENTS),
            bn.feature_cardinalities(), 1.0)
        np.testing.assert_allclose(self.model.classes_, classes)
        np.testing.assert_allclose(self.model.log_joint_from_features(self.F), ref, atol=1e-9)

    def test_predict_matches_predict_from_features(self):
        X = make_images(6, seed=9)
        np.testing.assert_array_equal(self.model.predict(X),
                                      self.model.predict_from_features(bn.extract_features(X)))

    def test_proba_normalised(self):
        p = self.model.predict_proba_from_features(self.F)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            bn.BayesNetClassifier().log_joint_from_features(self.F)

    def test_fit_features_shape_check(self):
        with self.assertRaises(ValueError):
            bn.BayesNetClassifier().fit_features(self.F[:, :-1], self.y)

    def test_negative_alpha_rejected(self):
        with self.assertRaises(ValueError):
            bn.BayesNetClassifier(alpha=-1.0)

    def test_deterministic(self):
        X = make_images(12)
        y = np.arange(12) % 3
        a = bn.BayesNetClassifier().fit(X, y).predict(X)
        b = bn.BayesNetClassifier().fit(X, y).predict(X)
        np.testing.assert_array_equal(a, b)


class TestTopology(unittest.TestCase):
    """连通块/孔洞的自研向量化实现必须与洪泛法逐图一致。"""

    def test_foreground_components_random_masks(self):
        rng = np.random.default_rng(11)
        masks = [rng.random((28, 28)) < p for p in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)]
        total, _ = bn._component_stats(np.stack(masks), eight_connected=True)
        for i, m in enumerate(masks):
            ref, _ = brute_components(m, eight_connected=True)
            self.assertEqual(int(total[i]), ref, f"随机掩码 {i} 的 8-连通块数不符")

    def test_structured_masks(self):
        masks = []
        empty = np.zeros((28, 28), bool)
        full = np.ones((28, 28), bool)
        ring = ring_image(False) > 128
        ring_filled = ring_image(True) > 128
        stripes = np.zeros((28, 28), bool)
        stripes[::2, :] = True
        two_blocks = np.zeros((28, 28), bool)
        two_blocks[2:10, 2:10] = True
        two_blocks[18:26, 18:26] = True
        masks = [empty, full, ring, ring_filled, stripes, two_blocks,
                 two_blocks.copy(), np.eye(28, dtype=bool)]
        total, _ = bn._component_stats(np.stack(masks), eight_connected=True)
        for i, m in enumerate(masks):
            ref, _ = brute_components(m, eight_connected=True)
            self.assertEqual(int(total[i]), ref, f"结构化掩码 {i} 的 8-连通块数不符")

    def test_holes_match_brute_force(self):
        cases = [ring_image(False) > 128, ring_image(True) > 128,
                 np.zeros((28, 28), bool), np.ones((28, 28), bool)]
        rng = np.random.default_rng(13)
        cases += [rng.random((28, 28)) < p for p in (0.3, 0.5, 0.65)]
        # 画一个双层环（2 个孔）
        double = np.zeros((28, 28), bool)
        double[2:26, 2:26] = True
        double[5:23, 5:23] = False
        double[8:20, 8:20] = True
        double[11:17, 11:17] = False
        cases.append(double)

        _, non_border = bn._component_stats(~np.stack(cases), eight_connected=False)
        for i, m in enumerate(cases):
            self.assertEqual(int(non_border[i]), brute_holes(m), f"第 {i} 张孔洞数不符")

    def test_ring_has_one_hole(self):
        _, non_border = bn._component_stats(~(ring_image(False) > 128)[None], eight_connected=False)
        self.assertEqual(int(non_border[0]), 1)

    def test_filled_ring_has_no_hole(self):
        _, non_border = bn._component_stats(~(ring_image(True) > 128)[None], eight_connected=False)
        self.assertEqual(int(non_border[0]), 0)

    def test_batch_size_invariant(self):
        """整批计算与逐张/小批计算结果必须一致（批处理不能改变语义）。"""
        rng = np.random.default_rng(23)
        masks = np.stack([rng.random((28, 28)) < p for p in (0.2, 0.35, 0.5, 0.65, 0.8)])
        whole, _ = bn._component_stats(masks, eight_connected=True)
        one_by_one = np.array([bn._component_stats(masks[i:i + 1], eight_connected=True)[0][0]
                               for i in range(masks.shape[0])])
        np.testing.assert_array_equal(whole, one_by_one)

    def test_matches_brute_force_on_real_mnist(self):
        """在真实 MNIST 图像上对拍洪泛法（数据不可用时跳过）。

        这是交付报告 5.1 节所引用的事实来源：默认取 300 张随机 MNIST 测试图，
        对 8-连通前景块数与 4-连通非边界背景块数（孔洞）逐图比较。
        """
        try:
            from assignment2.data_utils import find_data_dir, load_mnist
            data_dir = find_data_dir()
        except FileNotFoundError:
            self.skipTest("未找到 MNIST 数据目录，跳过真实图像对拍")
        _, _, Xte, _ = load_mnist(data_dir)
        rng = np.random.default_rng(31)
        idx = rng.choice(Xte.shape[0], size=300, replace=False)
        # _component_stats 是底层函数，接收 (B, 28, 28)；
        # extract_features 会自己把 (n, 784) reshape 成同样的形状。
        imgs = np.asarray(Xte[idx], dtype=np.float64)
        self.assertEqual(imgs.shape, (300, 28, 28))
        fg = imgs > bn.INK_THRESHOLD

        total, _ = bn._component_stats(fg, eight_connected=True)
        _, non_border = bn._component_stats(~fg, eight_connected=False)
        for i in range(idx.size):
            mask = fg[i]
            ref_n, _ = brute_components(mask, eight_connected=True)
            self.assertEqual(int(total[i]), ref_n, f"MNIST 第 {i} 张 8-连通块数不符")
            self.assertEqual(int(non_border[i]), brute_holes(mask), f"MNIST 第 {i} 张孔洞数不符")

    def test_matches_brute_force_on_random_masks(self):
        """127 张随机/结构化掩码对拍（交付报告 5.1 节引用的另一部分）。"""
        rng = np.random.default_rng(37)
        masks = [rng.random((28, 28)) < p for p in np.linspace(0.1, 0.7, 120)]
        # 再补几张结构化掩码，凑满 127 张并覆盖退化情形
        masks += [np.zeros((28, 28), bool), np.ones((28, 28), bool),
                  ring_image(False) > 128, ring_image(True) > 128,
                  np.eye(28, dtype=bool),
                  np.tile([True, False], (28, 14)),
                  np.zeros((28, 28), bool)]
        masks[-1][0:4, 0:4] = True
        self.assertEqual(len(masks), 127)

        batch = np.stack(masks)
        total, _ = bn._component_stats(batch, eight_connected=True)
        _, non_border = bn._component_stats(~batch, eight_connected=False)
        for i, mask in enumerate(masks):
            ref_n, _ = brute_components(mask, eight_connected=True)
            self.assertEqual(int(total[i]), ref_n, f"掩码 {i} 的 8-连通块数不符")
            self.assertEqual(int(non_border[i]), brute_holes(mask), f"掩码 {i} 的孔洞数不符")


class TestMutualInformation(unittest.TestCase):

    def test_mi_non_negative_and_zero_for_independent(self):
        rng = np.random.default_rng(17)
        n = 2000
        # 每列都按该特征的合法档位取值，避免越界
        F = np.column_stack([
            rng.integers(0, len(bn.FEATURE_SPECS[name]["edges"]) + 1, size=n)
            for name in bn.FEATURE_ORDER
        ])
        y = rng.integers(0, 10, size=n)
        mi = bn.mutual_information(F, y)
        for name, v in mi.items():
            self.assertGreaterEqual(v, -1e-12, name)
            self.assertLess(v, np.log2(10) + 1e-9, name)

    def test_mi_detects_perfect_dependence(self):
        """若某个特征的档位完全由标签决定，互信息必须明显大于 0。"""
        n = 3000
        y = np.arange(n) % 4                       # 4 类均匀
        F = np.column_stack([
            y % (len(bn.FEATURE_SPECS[name]["edges"]) + 1)
            for name in bn.FEATURE_ORDER
        ])
        mi = bn.mutual_information(F, y)
        for name, v in mi.items():
            self.assertGreater(v, 0.9, name)
            self.assertLessEqual(v, np.log2(4) + 1e-9, name)

    def test_cmi_reports_zero_for_independent(self):
        rng = np.random.default_rng(19)
        n = 3000
        F = np.column_stack([
            rng.integers(0, len(bn.FEATURE_SPECS[name]["edges"]) + 1, size=n)
            for name in bn.FEATURE_ORDER
        ])
        y = rng.integers(0, 3, size=n)
        a = bn.FEATURE_ORDER[0]
        b = bn.FEATURE_ORDER[1]
        r = bn.conditional_dependence(F, y, a, b)
        self.assertLess(r["cmi_bits"], 0.05)
        self.assertGreaterEqual(r["cmi_bits"], 0.0)


if __name__ == "__main__":
    unittest.main()
