"""Protocol, reproducibility, attribution, and artifact verification tests for Assignment 5."""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from data import (
    CLASSES,
    NORM_MEAN,
    NORM_STD,
    SpatialMaskTransform,
    compute_train_channel_stats,
    default_data_path,
    load_dermamnist,
    nested_subset_indices,
)
from explain import compute_attention_rollout, compute_gradcam
from models import build_model, count_parameters, default_model_config

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PREDS = ROOT / "preds"


class Assignment5ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_path = default_data_path()
        cls.arrays = load_dermamnist(cls.data_path)

    def test_01_official_splits_and_train_stats(self) -> None:
        self.assertEqual(self.arrays["train_x"].shape, (7007, 28, 28, 3))
        self.assertEqual(self.arrays["val_x"].shape, (1003, 28, 28, 3))
        self.assertEqual(self.arrays["test_x"].shape, (2005, 28, 28, 3))
        mean, std = compute_train_channel_stats(self.arrays["train_x"])
        np.testing.assert_allclose(mean, NORM_MEAN, atol=1e-4)
        np.testing.assert_allclose(std, NORM_STD, atol=1e-4)

    def test_02_model_architectures_and_budgets(self) -> None:
        mlp = build_model(default_model_config("mlp"))
        mlp_wide = build_model(default_model_config("mlp", hidden=512))
        cnn = build_model(default_model_config("cnn"))
        vit = build_model(default_model_config("vit"))
        vit_nopos = build_model(default_model_config("vit", zero_pos_embed=True))

        self.assertEqual(count_parameters(mlp)["total"], 670983)
        self.assertGreater(count_parameters(mlp_wide)["total"], 1_400_000)
        cnn_params = count_parameters(cnn)["total"]
        self.assertTrue(400_000 <= cnn_params <= 900_000)
        self.assertEqual(count_parameters(vit)["total"], 543879)

        # Verify ViT zero_pos_embed really zeroes and freezes pos_embed.
        self.assertFalse(vit_nopos.pos_embed.requires_grad)
        self.assertEqual(float(vit_nopos.pos_embed.abs().max().item()), 0.0)

        # Verify ViT return_attention=True contract.
        x = torch.randn(2, 3, 28, 28)
        vit.eval()
        with torch.no_grad():
            logits, attns = vit(x, return_attention=True)
        self.assertEqual(tuple(logits.shape), (2, 7))
        self.assertEqual(len(attns), 4)
        for a in attns:
            self.assertEqual(tuple(a.shape), (2, 50, 50))
            np.testing.assert_allclose(a.sum(dim=-1).numpy(), np.ones((2, 50)), atol=1e-5)

        # Verify CNN Grad-CAM & ViT Rollout self-implemented outputs on synthetic input.
        g = compute_gradcam(cnn, x[:1])
        self.assertEqual(g["feature_shape"], [192, 7, 7])
        np.testing.assert_allclose(g["raw_7x7"], np.maximum(g["pre_relu_7x7"], 0.0), atol=1e-7)
        r = compute_attention_rollout(vit, x[:1])
        self.assertEqual(r["raw_7x7"].shape, (7, 7))
        self.assertLess(r["rollout_row_sum_err"], 1e-6)

    def test_03_forbidden_imports_and_isolation(self) -> None:
        # infer.py must not import train.py (§4.1).
        infer_tree = ast.parse((ROOT / "infer.py").read_text(encoding="utf-8"))
        for node in ast.walk(infer_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "train")
            elif isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "train")

        # explain.py must not import external attribution packages (§4.7 / §7).
        forbidden = {"pytorch_grad_cam", "captum", "timm"}
        explain_tree = ast.parse((ROOT / "explain.py").read_text(encoding="utf-8"))
        for node in ast.walk(explain_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_04_nested_subsets_and_spatial_masks(self) -> None:
        y = self.arrays["train_y"]
        i10 = set(nested_subset_indices(y, 0.10, seed=0).tolist())
        i25 = set(nested_subset_indices(y, 0.25, seed=0).tolist())
        i50 = set(nested_subset_indices(y, 0.50, seed=0).tolist())
        i100 = set(nested_subset_indices(y, 1.00, seed=0).tolist())
        self.assertTrue(i10 < i25 < i50 < i100)
        # All 7 classes present even at 10%.
        self.assertEqual(len(np.unique(y[list(i10)])), 7)

        ones = torch.ones(3, 28, 28)
        border = SpatialMaskTransform("border", 4)(ones)
        center = SpatialMaskTransform("center", 4)(ones)
        self.assertEqual(float(border[:, 4:24, 4:24].abs().sum().item()), 0.0)
        self.assertEqual(float(center[:, :4, :].abs().sum().item()), 0.0)
        self.assertEqual(float((border + center - ones).abs().max().item()), 0.0)

    def test_05_baseline_reproduction_tolerance(self) -> None:
        import sys

        data_dir = str(self.data_path.parent)
        if data_dir not in sys.path:
            sys.path.insert(0, data_dir)
        import baselines as ref_baselines  # type: ignore
        from train import set_seed

        # 1. Exact bitwise init & forward equivalence with instructor baselines.py.
        x = torch.randn(4, 3, 28, 28)
        for arch, ref_cls in (
            ("mlp", ref_baselines.SmallMLP),
            ("cnn", ref_baselines.SmallCNN),
            ("vit", ref_baselines.SmallViT),
        ):
            set_seed(0)
            m_mine = build_model(default_model_config(arch)).eval()
            set_seed(0)
            m_ref = ref_cls().eval()
            with torch.no_grad():
                diff = float((m_mine(x) - m_ref(x)).abs().max().item())
            self.assertEqual(diff, 0.0, f"{arch} init/forward mismatch vs baselines.py: {diff}")

        # 2. Check §2.5 reproduction table: all 9/9 acc <= 0.015, all 3/3 model means <= 0.015,
        #    and true per_class_recall arithmetic mean equals balanced accuracy.
        repro = json.loads((RESULTS / "repro_check.json").read_text(encoding="utf-8"))
        main_res = json.loads((RESULTS / "main_experiments.json").read_text(encoding="utf-8"))
        for arch in ("mlp", "cnn", "vit"):
            rows = repro["models"][arch]["rows"]
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertLessEqual(abs(row["delta_acc"]), 0.015)
                # Individual seeds stay tightly bounded even under cross-platform Pillow/CUDA drift.
                self.assertLessEqual(abs(row["delta_macro_f1"]), 0.025)
            mean_d_acc = abs(np.mean([r["delta_acc"] for r in rows]))
            mean_d_f1 = abs(np.mean([r["delta_macro_f1"] for r in rows]))
            self.assertLessEqual(mean_d_acc, 0.015)
            self.assertLessEqual(mean_d_f1, 0.015)
            # True per-class recall average must match balanced_accuracy_score.
            bacc = main_res["models"][arch]["mean"]["bacc"]
            rec_mean = float(np.mean(main_res["models"][arch]["per_class_recall_mean"]))
            self.assertAlmostEqual(bacc, rec_mean, places=10)

    def test_06_part_d_inference_contracts(self) -> None:
        part_d = json.loads((RESULTS / "part_d_inference.json").read_text(encoding="utf-8"))
        expected_header = "index," + ",".join(f"prob_{c}" for c in CLASSES) + ",pred,confidence"
        for arch in ("mlp", "cnn", "vit"):
            chk = part_d["contract_checks"][arch]
            self.assertTrue(chk["bitwise_identical"])
            self.assertTrue(chk["batch_invariant_under_1e6"])
            self.assertTrue(chk["row_sum_under_1e5"])
            for seed in (0, 1, 2):
                csv_path = PREDS / f"{arch}_s{seed}.csv"
                self.assertTrue(csv_path.is_file(), f"Missing {csv_path}")
                lines = csv_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(lines[0], expected_header)
                self.assertEqual(len(lines), 2006)
            for cal in part_d["calibration"][arch]["seeds"]:
                self.assertTrue(cal["acc_preserved"])

    def test_07_part_e_attributions_and_self_checks(self) -> None:
        attr = json.loads((RESULTS / "attribution.json").read_text(encoding="utf-8"))
        self.assertTrue(attr["gradcam_self_checks"]["relu_elementwise_check"]["passed"])
        self.assertTrue(attr["gradcam_self_checks"]["zero_input_check"]["passed"])
        self.assertLess(attr["rollout_verification"]["max_row_sum_err_across_selected"], 1e-6)
        self.assertGreaterEqual(len(attr["cnn_triptychs"]), 6)
        self.assertGreaterEqual(len(attr["vit_triptychs"]), 6)
        for rec in attr["cnn_triptychs"] + attr["vit_triptychs"]:
            self.assertTrue((ROOT / rec["figure"]).is_file(), rec["figure"])

    def test_08_report_analysis_and_hygiene(self) -> None:
        report = (ROOT / "report.md").read_text(encoding="utf-8")
        analysis = (ROOT / "analysis.md").read_text(encoding="utf-8")
        self.assertIn("AI 使用声明", report)
        self.assertNotIn("TODO", report)
        self.assertNotIn("TODO", analysis)
        for q_prefix in ("## 1.", "## 2.", "## 3.", "## 4."):
            self.assertIn(q_prefix, analysis)
        img_paths = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", report)
        self.assertGreaterEqual(len(img_paths), 10)
        for rel in img_paths:
            self.assertTrue((ROOT / rel).is_file(), f"Broken image link in report.md: {rel}")
        # Forbidden large/raw artifacts must not sit inside assignment5/.
        self.assertEqual(list(ROOT.rglob("dermamnist_28.npz")), [])
        self.assertEqual(list(ROOT.rglob("best.pt")), [])
        self.assertEqual(list(ROOT.rglob("log.csv")), [])


if __name__ == "__main__":
    unittest.main()
