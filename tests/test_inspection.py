"""Unit and integration tests for the MVTec AD inspection baseline."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from inspect_demo.dataset import load_mvtec_category
from inspect_demo.evaluate import compute_pixel_metrics, run_evaluation
from inspect_demo.model import PatchMahalanobisInspector
from inspect_demo.perturbations import DEFAULT_PERTURBATIONS, apply_perturbation
from inspect_demo.visualize import render_heatmap_overlay


def _make_synthetic_bottle(path: Path, defect: bool = False) -> None:
    """Create a deterministic synthetic centered object image for unit testing."""
    img = Image.new("RGB", (128, 128), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((32, 32, 96, 96), fill=(40, 40, 45))
    if defect:
        draw.rectangle((56, 56, 72, 72), fill=(245, 30, 30))
    img.save(path)


class InspectionTests(unittest.TestCase):
    def test_dataset_split_has_no_test_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "bottle"
            (cat / "train" / "good").mkdir(parents=True)
            (cat / "test" / "good").mkdir(parents=True)
            (cat / "test" / "broken_small").mkdir(parents=True)
            (cat / "ground_truth" / "broken_small").mkdir(parents=True)

            for i in range(10):
                _make_synthetic_bottle(cat / "train" / "good" / f"{i:03d}.png")
            _make_synthetic_bottle(cat / "test" / "good" / "000.png")
            _make_synthetic_bottle(cat / "test" / "broken_small" / "000.png", defect=True)
            Image.new("L", (128, 128), 255).save(
                cat / "ground_truth" / "broken_small" / "000_mask.png"
            )

            train_fit, val_good, test = load_mvtec_category(root, "bottle", val_fraction=0.2)
            self.assertEqual(len(train_fit), 8)
            self.assertEqual(len(val_good), 2)
            self.assertEqual(len(test), 2)
            self.assertTrue(all(s.split == "val_good" and s.label == 0 for s in val_good))
            self.assertTrue(
                {s.path for s in train_fit}.isdisjoint({s.path for s in val_good})
            )
            self.assertTrue(
                {s.path for s in val_good}.isdisjoint({s.path for s in test})
            )

    def test_perturbations_are_deterministic_and_modify_pixels(self) -> None:
        img = Image.new("RGB", (64, 64), color=(100, 120, 140))
        ImageDraw.Draw(img).rectangle((20, 20, 44, 44), fill=(200, 50, 50))
        base = np.asarray(apply_perturbation(img, DEFAULT_PERTURBATIONS["original"]))

        for name in ("blur_strong", "lighting_bright", "lighting_dark", "lighting_uneven"):
            out1 = np.asarray(apply_perturbation(img, DEFAULT_PERTURBATIONS[name]))
            out2 = np.asarray(apply_perturbation(img, DEFAULT_PERTURBATIONS[name]))
            self.assertEqual(out1.shape, base.shape)
            self.assertTrue(np.array_equal(out1, out2))
            self.assertFalse(np.array_equal(out1, base), f"{name} did not alter image")

    def test_inspector_fit_calibrate_score_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(6):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False)
                train_paths.append(p)

            val_paths = []
            for i in range(3):
                p = root / f"val_{i}.png"
                _make_synthetic_bottle(p, defect=False)
                val_paths.append(p)

            defect_path = root / "defect.png"
            _make_synthetic_bottle(defect_path, defect=True)

            inspector = PatchMahalanobisInspector(image_size=128, grid_size=16).fit(train_paths)
            thr = inspector.calibrate_threshold(val_paths, quantile=0.95)
            self.assertGreater(thr, 0.0)

            with Image.open(val_paths[0]) as normal_img, Image.open(defect_path) as defect_img:
                normal_res = inspector.score_image(normal_img)
                defect_res = inspector.score_image(defect_img)

            self.assertEqual(normal_res.heatmap.shape, (128, 128))
            self.assertGreater(defect_res.score, normal_res.score)
            self.assertTrue(defect_res.is_anomaly)

            ckpt = root / "baseline.pt"
            inspector.save(ckpt)
            reloaded = PatchMahalanobisInspector.load(ckpt)
            with Image.open(defect_path) as defect_img:
                reloaded_res = reloaded.score_image(defect_img)
                overlay = render_heatmap_overlay(defect_img, reloaded_res.heatmap)
            self.assertAlmostEqual(reloaded_res.score, defect_res.score, places=5)
            self.assertEqual(overlay.size, (128, 128))

    def test_lighting_normalized_mode_resists_dark_lighting_shift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(6):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False)
                train_paths.append(p)

            base_insp = PatchMahalanobisInspector(
                image_size=128, grid_size=16, normalize_lighting=False
            ).fit(train_paths)
            norm_insp = PatchMahalanobisInspector(
                image_size=128, grid_size=16, normalize_lighting=True
            ).fit(train_paths)

            with Image.open(train_paths[0]) as normal_img:
                base_dark = base_insp.score_image(
                    normal_img, DEFAULT_PERTURBATIONS["lighting_dark"]
                ).score
                norm_orig = norm_insp.score_image(normal_img).score
                norm_dark = norm_insp.score_image(
                    normal_img, DEFAULT_PERTURBATIONS["lighting_dark"]
                ).score

            self.assertLess(abs(norm_dark - norm_orig), base_dark)

            ckpt = root / "norm.pt"
            norm_insp.save(ckpt)
            reloaded = PatchMahalanobisInspector.load(ckpt)
            self.assertTrue(reloaded.normalize_lighting)

    def test_compute_pixel_metrics_exact_and_edge_cases(self) -> None:
        targets = np.array(
            [
                [0, 0, 0, 0],
                [0, 1, 1, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
            ],
            dtype=bool,
        )
        scores = np.array(
            [
                [0.5, 1.0, 1.0, 0.5],
                [1.0, 5.0, 6.0, 2.0],
                [1.0, 5.5, 6.5, 1.0],
                [0.5, 1.5, 1.0, 0.5],
            ],
            dtype=np.float32,
        )

        # Threshold 3.0 cleanly separates all 4 positive pixels from negatives.
        res_clean = compute_pixel_metrics(targets, scores, threshold=3.0)
        self.assertAlmostEqual(res_clean["pixel_auroc"], 1.0, places=6)
        self.assertAlmostEqual(res_clean["best_pixel_iou"], 1.0, places=6)
        self.assertAlmostEqual(res_clean["thresholded_pixel_iou"], 1.0, places=6)
        self.assertGreater(res_clean["best_pixel_iou_threshold"], 2.0)

        # Suboptimal threshold 1.8 includes one FP pixel (2.0) -> IoU = 4 / 5 = 0.8.
        res_sub = compute_pixel_metrics(targets, scores, threshold=1.8)
        self.assertAlmostEqual(res_sub["thresholded_pixel_iou"], 0.8, places=6)
        self.assertGreaterEqual(res_sub["best_pixel_iou"], res_sub["thresholded_pixel_iou"])

        # All-zero ground-truth masks should return None rather than crashing.
        res_empty = compute_pixel_metrics(np.zeros((4, 4), dtype=bool), scores, threshold=2.0)
        self.assertIsNone(res_empty["pixel_auroc"])
        self.assertIsNone(res_empty["best_pixel_iou"])
        self.assertIsNone(res_empty["best_pixel_iou_threshold"])
        self.assertIsNone(res_empty["thresholded_pixel_iou"])

    def test_run_evaluation_writes_pixel_localization_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"
            cat = data_root / "bottle"
            (cat / "train" / "good").mkdir(parents=True)
            (cat / "test" / "good").mkdir(parents=True)
            (cat / "test" / "broken_small").mkdir(parents=True)
            (cat / "ground_truth" / "broken_small").mkdir(parents=True)

            for i in range(6):
                _make_synthetic_bottle(cat / "train" / "good" / f"{i:03d}.png", defect=False)
            for i in range(2):
                _make_synthetic_bottle(cat / "test" / "good" / f"{i:03d}.png", defect=False)
                _make_synthetic_bottle(
                    cat / "test" / "broken_small" / f"{i:03d}.png", defect=True
                )
                mask = Image.new("L", (128, 128), 0)
                ImageDraw.Draw(mask).rectangle((56, 56, 72, 72), fill=255)
                mask.save(cat / "ground_truth" / "broken_small" / f"{i:03d}_mask.png")

            out_dir = root / "outputs"
            report = run_evaluation(data_root=data_root, category="bottle", output_dir=out_dir)

            metrics_file = out_dir / "metrics.json"
            self.assertTrue(metrics_file.exists())
            loaded = json.loads(metrics_file.read_text(encoding="utf-8"))
            self.assertEqual(len(loaded["conditions"]), len(report["conditions"]))

            orig = next(c for c in loaded["conditions"] if c["condition"] == "original")
            self.assertEqual(orig["pixel_evaluated_count"], 4)
            self.assertIsNotNone(orig["pixel_auroc"])
            self.assertIsNotNone(orig["best_pixel_iou"])
            self.assertIsNotNone(orig["best_pixel_iou_threshold"])
            self.assertIsNotNone(orig["thresholded_pixel_iou"])
            self.assertGreater(orig["pixel_auroc"], 0.85)
            self.assertGreater(orig["best_pixel_iou"], 0.1)


if __name__ == "__main__":
    unittest.main()
