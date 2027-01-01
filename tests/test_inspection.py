"""Unit and integration tests for the MVTec AD inspection baseline."""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from streamlit.testing.v1 import AppTest

from inspect_demo.compare import (
    build_condition_comparison_rows,
    build_multi_category_overview_rows,
    compare_inspectors_on_image,
    load_metrics_by_mode,
    load_or_fit_inspector_pair,
    resolve_category_artifact_paths,
)
from inspect_demo.dataset import discover_mvtec_categories, load_mvtec_category
from inspect_demo.evaluate import (
    SamplePrediction,
    compute_defect_type_breakdown,
    compute_pixel_metrics,
    main as evaluate_main,
    run_benchmark,
    run_evaluation,
    run_multi_category_evaluation,
)
from inspect_demo.model import PatchKNNInspector, PatchMahalanobisInspector, load_inspector
from inspect_demo.perturbations import (
    DEFAULT_PERTURBATIONS,
    UNALIGNED_PERTURBATIONS,
    apply_perturbation,
)
from inspect_demo.predict import collect_input_images, main as predict_main, run_prediction
from inspect_demo.visualize import render_heatmap_overlay


def _make_synthetic_bottle(
    path: Path,
    defect: bool = False,
    contrast: float = 1.0,
    center: tuple[int, int] = (64, 64),
) -> None:
    """Create a deterministic synthetic object image for unit testing."""
    cx, cy = center
    img = Image.new("RGB", (128, 128), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse((cx - 32, cy - 32, cx + 32, cy + 32), fill=(40, 40, 45))
    if defect:
        draw.rectangle((cx - 8, cy - 8, cx + 8, cy + 8), fill=(245, 30, 30))
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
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

    def test_compute_defect_type_breakdown_metrics_and_edge_cases(self) -> None:
        predictions = [
            SamplePrediction("test/good/000.png", "g0.png", "good", 0, 1.0, False),
            SamplePrediction("test/good/001.png", "g1.png", "good", 0, 2.0, False),
            SamplePrediction("test/broken_large/000.png", "bl0.png", "broken_large", 1, 8.0, True),
            SamplePrediction("test/broken_small/000.png", "bs0.png", "broken_small", 1, 5.0, True),
            SamplePrediction("test/broken_small/001.png", "bs1.png", "broken_small", 1, 3.0, False),
            SamplePrediction("test/contamination/000.png", "c0.png", "contamination", 1, 2.5, False),
        ]

        # 4x4 masks where defect region is center 2x2
        zero_mask = np.zeros((4, 4), dtype=bool)
        defect_mask = np.zeros((4, 4), dtype=bool)
        defect_mask[1:3, 1:3] = True

        low_map = np.ones((4, 4), dtype=np.float32)
        high_defect_map = np.ones((4, 4), dtype=np.float32)
        high_defect_map[1:3, 1:3] = 7.0

        pixel_by_id = {
            "test/good/000.png": (zero_mask, low_map),
            "test/good/001.png": (zero_mask, low_map),
            "test/broken_large/000.png": (defect_mask, high_defect_map),
            "test/broken_small/000.png": (defect_mask, high_defect_map),
            "test/broken_small/001.png": (defect_mask, low_map),
            # Omit contamination mask intentionally to verify None pixel metrics fallback
        }

        breakdown = compute_defect_type_breakdown(
            predictions, pixel_by_sample_id=pixel_by_id, threshold=4.0
        )
        self.assertEqual(
            [d.defect_type for d in breakdown],
            ["broken_large", "broken_small", "contamination"],
        )

        bl, bs, cont = breakdown
        self.assertEqual((bl.count, bl.detected, bl.missed), (1, 1, 0))
        self.assertAlmostEqual(bl.true_positive_rate, 1.0)
        self.assertAlmostEqual(bl.auroc, 1.0)
        self.assertAlmostEqual(bl.average_precision, 1.0)
        self.assertAlmostEqual(bl.pixel_auroc, 1.0)
        self.assertAlmostEqual(bl.best_pixel_iou, 1.0)
        self.assertAlmostEqual(bl.thresholded_pixel_iou, 1.0)

        self.assertEqual((bs.count, bs.detected, bs.missed), (2, 1, 1))
        self.assertAlmostEqual(bs.true_positive_rate, 0.5)
        self.assertAlmostEqual(bs.auroc, 1.0)
        self.assertAlmostEqual(bs.mean_score, 4.0)
        self.assertAlmostEqual(bs.min_score, 3.0)
        self.assertAlmostEqual(bs.max_score, 5.0)
        self.assertIsNotNone(bs.pixel_auroc)
        self.assertLess(bs.thresholded_pixel_iou, 1.0)

        self.assertEqual((cont.count, cont.detected, cont.missed), (1, 0, 1))
        self.assertAlmostEqual(cont.true_positive_rate, 0.0)
        self.assertIsNone(cont.pixel_auroc)
        self.assertIsNone(cont.best_pixel_iou)
        self.assertIsNone(cont.thresholded_pixel_iou)

        # Without normal samples, image AUROC/AP should gracefully be None
        no_normal_breakdown = compute_defect_type_breakdown(
            [p for p in predictions if p.label == 1],
            pixel_by_sample_id=None,
            threshold=4.0,
        )
        self.assertTrue(all(d.auroc is None and d.average_precision is None for d in no_normal_breakdown))

    def test_run_evaluation_writes_per_defect_type_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"
            cat = data_root / "bottle"
            (cat / "train" / "good").mkdir(parents=True)
            (cat / "test" / "good").mkdir(parents=True)

            for i in range(6):
                _make_synthetic_bottle(cat / "train" / "good" / f"{i:03d}.png", defect=False)
            for i in range(2):
                _make_synthetic_bottle(cat / "test" / "good" / f"{i:03d}.png", defect=False)

            for defect_type in ("broken_large", "broken_small", "contamination"):
                (cat / "test" / defect_type).mkdir(parents=True)
                (cat / "ground_truth" / defect_type).mkdir(parents=True)
                _make_synthetic_bottle(cat / "test" / defect_type / "000.png", defect=True)
                mask = Image.new("L", (128, 128), 0)
                ImageDraw.Draw(mask).rectangle((56, 56, 72, 72), fill=255)
                mask.save(cat / "ground_truth" / defect_type / "000_mask.png")

            out_dir = root / "outputs"
            run_evaluation(data_root=data_root, category="bottle", output_dir=out_dir)

            loaded = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            orig = next(c for c in loaded["conditions"] if c["condition"] == "original")
            per_defect = orig["per_defect_type"]
            self.assertEqual(
                [d["defect_type"] for d in per_defect],
                ["broken_large", "broken_small", "contamination"],
            )
            for d in per_defect:
                self.assertEqual(d["count"], 1)
                self.assertIsNotNone(d["auroc"])
                self.assertIsNotNone(d["pixel_auroc"])
                self.assertGreaterEqual(d["max_score"], d["min_score"])

    def test_load_or_fit_inspector_pair_loads_existing_and_fits_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(6):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False)
                train_paths.append(p)
            val_paths = train_paths[:3]

            base = PatchMahalanobisInspector(
                image_size=128, grid_size=16, normalize_lighting=False
            ).fit(train_paths)
            base.calibrate_threshold(val_paths, quantile=0.95)
            base_ckpt = root / "baseline.pt"
            base.save(base_ckpt)

            loaded_base, fitted_norm = load_or_fit_inspector_pair(
                train_paths=train_paths,
                val_paths=val_paths,
                checkpoint_paths=(base_ckpt, root / "missing_norm.pt"),
                image_size=128,
                grid_size=16,
            )
            self.assertFalse(loaded_base.normalize_lighting)
            self.assertTrue(fitted_norm.normalize_lighting)
            self.assertAlmostEqual(loaded_base.threshold, base.threshold, places=6)
            self.assertIsNotNone(fitted_norm.threshold)

            norm_ckpt = root / "normalized.pt"
            fitted_norm.save(norm_ckpt)
            reloaded_base, reloaded_norm = load_or_fit_inspector_pair(
                train_paths=train_paths,
                val_paths=val_paths,
                checkpoint_paths=(base_ckpt, norm_ckpt),
                image_size=128,
                grid_size=16,
            )
            self.assertAlmostEqual(reloaded_base.threshold, base.threshold, places=6)
            self.assertAlmostEqual(reloaded_norm.threshold, fitted_norm.threshold, places=6)

    def test_compare_inspectors_on_image_detects_verdict_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i, contrast in enumerate((0.85, 0.90, 0.95, 1.05, 1.10, 1.15)):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False, contrast=contrast)
                train_paths.append(p)
            val_paths = []
            for i, contrast in enumerate((0.88, 1.00, 1.12)):
                p = root / f"val_{i}.png"
                _make_synthetic_bottle(p, defect=False, contrast=contrast)
                val_paths.append(p)
            normal_path = root / "normal_test.png"
            _make_synthetic_bottle(normal_path, defect=False)
            defect_path = root / "defect.png"
            _make_synthetic_bottle(defect_path, defect=True)

            base, norm = load_or_fit_inspector_pair(
                train_paths=train_paths,
                val_paths=val_paths,
                image_size=128,
                grid_size=16,
            )
            with Image.open(normal_path) as normal_img:
                dark_cmp = compare_inspectors_on_image(
                    base, norm, normal_img, DEFAULT_PERTURBATIONS["lighting_dark"]
                )
            self.assertTrue(dark_cmp.baseline.is_anomaly)
            self.assertFalse(dark_cmp.normalized.is_anomaly)
            self.assertTrue(dark_cmp.verdict_changed)
            self.assertEqual(dark_cmp.comparison_summary, "Outcome changed: REJECT -> PASS")
            self.assertEqual(dark_cmp.baseline.heatmap.shape, (128, 128))
            self.assertEqual(dark_cmp.normalized.overlay.size, (128, 128))
            self.assertGreater(dark_cmp.baseline.threshold_ratio, 1.0)
            self.assertLess(dark_cmp.normalized.threshold_ratio, 1.0)

            with Image.open(defect_path) as defect_img:
                defect_cmp = compare_inspectors_on_image(
                    base, norm, defect_img, DEFAULT_PERTURBATIONS["original"]
                )
            self.assertTrue(defect_cmp.baseline.is_anomaly)
            self.assertTrue(defect_cmp.normalized.is_anomaly)
            self.assertFalse(defect_cmp.verdict_changed)
            self.assertEqual(defect_cmp.comparison_summary, "Both modes: REJECT")

    def test_build_condition_comparison_rows_aligns_conditions(self) -> None:
        base_metrics = {
            "normalize_lighting": False,
            "conditions": [
                {
                    "condition": "original",
                    "auroc": 0.989,
                    "pixel_auroc": 0.958,
                    "false_reject_rate": 0.0,
                    "true_positive_rate": 0.921,
                },
                {
                    "condition": "lighting_dark",
                    "auroc": 0.692,
                    "pixel_auroc": None,
                    "false_reject_rate": 1.0,
                    "true_positive_rate": 1.0,
                },
            ],
        }
        norm_metrics = {
            "normalize_lighting": True,
            "conditions": [
                {
                    "condition": "original",
                    "auroc": 0.994,
                    "pixel_auroc": 0.965,
                    "false_reject_rate": 0.0,
                    "true_positive_rate": 0.984,
                },
                {
                    "condition": "lighting_dark",
                    "auroc": 0.990,
                    "pixel_auroc": 0.951,
                    "false_reject_rate": 0.0,
                    "true_positive_rate": 0.937,
                },
            ],
        }
        rows = build_condition_comparison_rows(base_metrics, norm_metrics)
        self.assertEqual([r["Condition"] for r in rows], ["original", "lighting_dark"])
        self.assertEqual(rows[0]["TPR Delta"], "+0.063")
        self.assertEqual(rows[1]["Base PixAUC"], "N/A")
        self.assertEqual(rows[1]["FRR Delta"], "-1.000")

    def test_streamlit_app_comparison_and_mode_toggles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"
            cat = data_root / "bottle"
            (cat / "train" / "good").mkdir(parents=True)
            (cat / "test" / "good").mkdir(parents=True)
            (cat / "test" / "broken_small").mkdir(parents=True)
            (cat / "ground_truth" / "broken_small").mkdir(parents=True)

            train_paths = []
            for i in range(6):
                p = cat / "train" / "good" / f"{i:03d}.png"
                _make_synthetic_bottle(p, defect=False, contrast=0.9 + i * 0.04)
                train_paths.append(p)
            _make_synthetic_bottle(cat / "test" / "good" / "000.png", defect=False)
            _make_synthetic_bottle(cat / "test" / "broken_small" / "000.png", defect=True)
            mask = Image.new("L", (128, 128), 0)
            ImageDraw.Draw(mask).rectangle((56, 56, 72, 72), fill=255)
            mask.save(cat / "ground_truth" / "broken_small" / "000_mask.png")

            out_dir = root / "outputs"
            base, norm = load_or_fit_inspector_pair(
                train_paths=train_paths,
                val_paths=train_paths[:2],
                image_size=128,
                grid_size=16,
            )
            base_ckpt = out_dir / "baseline.pt"
            norm_ckpt = out_dir / "normalized.pt"
            base.save(base_ckpt)
            norm.save(norm_ckpt)

            base_metrics = {
                "normalize_lighting": False,
                "conditions": [
                    {
                        "condition": "original",
                        "auroc": 1.0,
                        "average_precision": 1.0,
                        "pixel_auroc": 0.99,
                        "best_pixel_iou": 0.8,
                        "thresholded_pixel_iou": 0.7,
                        "false_reject_rate": 0.0,
                        "false_positives": 0,
                        "normal_count": 1,
                        "true_positive_rate": 1.0,
                        "missed_defects": 0,
                        "defect_count": 1,
                        "representative_false_positives": [],
                        "representative_missed_defects": [],
                        "per_defect_type": [],
                    }
                ],
            }
            norm_metrics = {**base_metrics, "normalize_lighting": True}
            (out_dir / "metrics.json").write_text(json.dumps(base_metrics), encoding="utf-8")
            (out_dir / "metrics_normalized.json").write_text(
                json.dumps(norm_metrics), encoding="utf-8"
            )

            app_path = Path(__file__).resolve().parents[1] / "app.py"
            with mock.patch.dict(
                os.environ,
                {
                    "INSPECT_DATA_ROOT": str(data_root),
                    "INSPECT_OUTPUT_DIR": str(out_dir),
                },
            ):
                at = AppTest.from_file(str(app_path), default_timeout=20)
                at.run()
                self.assertFalse(at.exception, f"Unexpected app exception: {at.exception}")
                self.assertEqual(at.radio(key="inspection_mode").value, "Side-by-Side Comparison")

                # Click Preset 5 (Dark Lighting recovery) and verify no errors
                at.button[4].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.selectbox(key="selected_category").value, "bottle")
                self.assertEqual(at.selectbox[2].value, "lighting_dark")

                # Switch between Baseline and Lighting-Normalized single modes
                at.radio(key="inspection_mode").set_value("Baseline").run()
                self.assertFalse(at.exception)
                at.radio(key="inspection_mode").set_value("Lighting-Normalized").run()
                self.assertFalse(at.exception)

    def test_collect_input_images_filters_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            top_img = root / "top.png"
            sub_dir = root / "sub"
            sub_dir.mkdir()
            sub_img = sub_dir / "nested.jpg"
            ignored = root / "notes.txt"

            _make_synthetic_bottle(top_img, defect=False)
            _make_synthetic_bottle(sub_img, defect=True)
            ignored.write_text("ignore me", encoding="utf-8")

            non_recursive = collect_input_images([root], recursive=False)
            self.assertEqual([item.path for item in non_recursive], [top_img])

            recursive = collect_input_images([root, top_img], recursive=True)
            self.assertEqual([item.path for item in recursive], [sub_img, top_img])

            with self.assertRaises(FileNotFoundError):
                collect_input_images([root / "missing.png"])
            with self.assertRaises(ValueError):
                collect_input_images([ignored])

    def test_predict_cli_single_and_batch_exports_json_csv_and_heatmaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(6):
                p = root / "train" / f"{i:03d}.png"
                p.parent.mkdir(parents=True, exist_ok=True)
                _make_synthetic_bottle(p, defect=False, contrast=0.95 + i * 0.02)
                train_paths.append(p)

            inspector = PatchMahalanobisInspector(image_size=128, grid_size=16).fit(train_paths)
            inspector.calibrate_threshold(train_paths[:3], quantile=0.95)
            ckpt = root / "baseline.pt"
            inspector.save(ckpt)

            batch_dir = root / "batch"
            (batch_dir / "good").mkdir(parents=True)
            (batch_dir / "defect").mkdir(parents=True)
            normal_img = batch_dir / "good" / "000.png"
            defect_img = batch_dir / "defect" / "000.png"
            _make_synthetic_bottle(normal_img, defect=False)
            _make_synthetic_bottle(defect_img, defect=True)

            # Single-image invocation via CLI main
            single_json = root / "single.json"
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = predict_main(
                    [
                        str(defect_img),
                        "--model",
                        str(ckpt),
                        "--json-out",
                        str(single_json),
                    ]
                )
            self.assertEqual(rc, 0)
            single_report = json.loads(single_json.read_text(encoding="utf-8"))
            self.assertEqual(single_report["summary"]["total"], 1)
            self.assertEqual(single_report["summary"]["reject_count"], 1)
            self.assertEqual(single_report["predictions"][0]["verdict"], "REJECT")

            # Recursive folder batch invocation with JSON, CSV, and nested heatmaps
            heatmap_dir = root / "heatmaps"
            batch_json = root / "batch.json"
            batch_csv = root / "batch.csv"
            rc = predict_main(
                [
                    str(batch_dir),
                    "--recursive",
                    "--model",
                    str(ckpt),
                    "--heatmap-dir",
                    str(heatmap_dir),
                    "--json-out",
                    str(batch_json),
                    "--csv-out",
                    str(batch_csv),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)

            batch_report = json.loads(batch_json.read_text(encoding="utf-8"))
            self.assertEqual(batch_report["summary"]["total"], 2)
            self.assertEqual(batch_report["summary"]["pass_count"], 1)
            self.assertEqual(batch_report["summary"]["reject_count"], 1)

            by_rel = {p["relative_path"]: p for p in batch_report["predictions"]}
            self.assertEqual(by_rel["good/000.png"]["verdict"], "PASS")
            self.assertEqual(by_rel["defect/000.png"]["verdict"], "REJECT")
            for rel_key in ("good/000.png", "defect/000.png"):
                hpath = Path(by_rel[rel_key]["heatmap_path"])
                self.assertTrue(hpath.exists())
                with Image.open(hpath) as overlay:
                    self.assertEqual(overlay.size, (128, 128))

            with batch_csv.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                {r["relative_path"]: r["verdict"] for r in rows},
                {"good/000.png": "PASS", "defect/000.png": "REJECT"},
            )

    def test_predict_supports_threshold_override_unthresholded_and_missing_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(4):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False)
                train_paths.append(p)
            test_img = root / "test.png"
            _make_synthetic_bottle(test_img, defect=True)

            unthresholded = PatchMahalanobisInspector(image_size=128, grid_size=16).fit(train_paths)
            ckpt = root / "unthresholded.pt"
            unthresholded.save(ckpt)

            report_none = run_prediction([test_img], model_path=ckpt)
            self.assertIsNone(report_none["threshold"])
            self.assertEqual(report_none["summary"]["unthresholded_count"], 1)
            self.assertEqual(report_none["predictions"][0]["verdict"], "UNTHRESHOLDED")

            report_high = run_prediction(
                [test_img],
                model_path=ckpt,
                threshold=1e6,
                perturbation_name="lighting_dark",
            )
            self.assertEqual(report_high["perturbation"], "lighting_dark")
            self.assertEqual(report_high["predictions"][0]["verdict"], "PASS")

            with self.assertRaises(FileNotFoundError):
                run_prediction([test_img], model_path=root / "does_not_exist.pt")

    def test_patch_knn_inspector_coreset_roundtrip_and_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_paths = []
            for i in range(4):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(p, defect=False, contrast=0.95 + 0.03 * i)
                train_paths.append(p)
            val_paths = train_paths[:2]
            defect_path = root / "defect.png"
            _make_synthetic_bottle(defect_path, defect=True)

            knn = PatchKNNInspector(
                image_size=128,
                grid_size=16,
                max_memory_patches=256,
                n_neighbors=3,
            ).fit(train_paths)
            self.assertIsNotNone(knn.memory_bank)
            self.assertLessEqual(knn.memory_bank.shape[0], 256)

            thr = knn.calibrate_threshold(val_paths, quantile=0.95)
            self.assertGreaterEqual(thr, 0.0)

            with Image.open(val_paths[0]) as normal_img, Image.open(defect_path) as defect_img:
                normal_res = knn.score_image(normal_img)
                defect_res = knn.score_image(defect_img)

            self.assertEqual(normal_res.heatmap.shape, (128, 128))
            self.assertGreater(defect_res.score, normal_res.score)
            self.assertTrue(defect_res.is_anomaly)

            ckpt = root / "knn.pt"
            knn.save(ckpt)
            reloaded = load_inspector(ckpt)
            self.assertIsInstance(reloaded, PatchKNNInspector)
            with Image.open(defect_path) as defect_img:
                reloaded_res = reloaded.score_image(defect_img)
            self.assertAlmostEqual(reloaded_res.score, defect_res.score, places=5)

            with self.assertRaises(ValueError):
                PatchMahalanobisInspector.load(ckpt)

            # predict CLI/runner should transparently load PatchKNNInspector checkpoints
            pred_report = run_prediction([val_paths[0], defect_path], model_path=ckpt)
            self.assertEqual(pred_report["detector"], "knn")
            self.assertEqual(pred_report["summary"]["total"], 2)
            self.assertEqual(pred_report["predictions"][1]["verdict"], "REJECT")

    def test_patch_knn_spatial_invariance_vs_mahalanobis_on_unaligned_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Off-center object in train/val so 90/180-degree rotations misalign spatial coordinates.
            train_paths = []
            for i in range(6):
                p = root / f"train_{i}.png"
                _make_synthetic_bottle(
                    p, defect=False, contrast=0.95 + 0.02 * i, center=(46, 50)
                )
                train_paths.append(p)
            val_paths = []
            for i, c in enumerate((0.94, 1.00, 1.06)):
                p = root / f"val_{i}.png"
                _make_synthetic_bottle(p, defect=False, contrast=c, center=(46, 50))
                val_paths.append(p)

            normal_test = root / "normal_test.png"
            defect_test = root / "defect_test.png"
            _make_synthetic_bottle(normal_test, defect=False, contrast=1.0, center=(46, 50))
            _make_synthetic_bottle(defect_test, defect=True, contrast=1.0, center=(46, 50))

            mah = PatchMahalanobisInspector(image_size=128, grid_size=16).fit(train_paths)
            mah.calibrate_threshold(val_paths, quantile=0.95)
            knn = PatchKNNInspector(
                image_size=128, grid_size=16, max_memory_patches=1024, n_neighbors=3
            ).fit(train_paths)
            knn.calibrate_threshold(val_paths, quantile=0.95)

            with Image.open(normal_test) as n_img, Image.open(defect_test) as d_img:
                knn_orig_n = knn.score_image(n_img).score
                knn_rot90_n = knn.score_image(n_img, UNALIGNED_PERTURBATIONS["rotate_90"]).score
                knn_rot180_n = knn.score_image(n_img, UNALIGNED_PERTURBATIONS["rotate_180"]).score
                knn_rot90_d = knn.score_image(d_img, UNALIGNED_PERTURBATIONS["rotate_90"]).score

                mah_orig_n = mah.score_image(n_img).score
                mah_rot90_n = mah.score_image(n_img, UNALIGNED_PERTURBATIONS["rotate_90"]).score

            # PatchKNN is invariant to 90/180-degree rotations and still separates rotated defects.
            self.assertAlmostEqual(knn_rot90_n, knn_orig_n, places=4)
            self.assertAlmostEqual(knn_rot180_n, knn_orig_n, places=4)
            self.assertLess(knn_rot90_n, knn.threshold)
            self.assertGreater(knn_rot90_d, knn.threshold)

            # Mahalanobis spikes sharply when the off-center object rotates into new spatial cells.
            self.assertGreater(mah_rot90_n, mah.threshold)
            self.assertGreater(mah_rot90_n, mah_orig_n * 2.0)

    def test_run_benchmark_compares_mahalanobis_and_knn_with_rotated_masks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"
            cat = data_root / "bottle"
            (cat / "train" / "good").mkdir(parents=True)
            (cat / "test" / "good").mkdir(parents=True)
            (cat / "test" / "broken_small").mkdir(parents=True)
            (cat / "ground_truth" / "broken_small").mkdir(parents=True)

            for i in range(10):
                _make_synthetic_bottle(
                    cat / "train" / "good" / f"{i:03d}.png",
                    defect=False,
                    contrast=0.92 + 0.02 * i,
                    center=(46, 50),
                )
            for i in range(2):
                _make_synthetic_bottle(
                    cat / "test" / "good" / f"{i:03d}.png",
                    defect=False,
                    contrast=0.99 + 0.02 * i,
                    center=(46, 50),
                )
                _make_synthetic_bottle(
                    cat / "test" / "broken_small" / f"{i:03d}.png",
                    defect=True,
                    center=(46, 50),
                )
                mask = Image.new("L", (128, 128), 0)
                ImageDraw.Draw(mask).rectangle((38, 42, 54, 58), fill=255)
                mask.save(cat / "ground_truth" / "broken_small" / f"{i:03d}_mask.png")

            out_dir = root / "outputs"
            bench = run_benchmark(
                data_root=data_root,
                category="bottle",
                output_dir=out_dir,
                include_unaligned=True,
                max_memory_patches=2048,
            )

            bench_file = out_dir / "benchmark.json"
            self.assertTrue(bench_file.exists())
            self.assertTrue((out_dir / "mahalanobis" / "baseline.pt").exists())
            self.assertTrue((out_dir / "knn" / "knn.pt").exists())

            by_cond = {row["condition"]: row for row in bench["comparison"]}
            self.assertIn("rotate_90", by_cond)
            self.assertIn("rotate_180", by_cond)
            rot90 = by_cond["rotate_90"]
            self.assertAlmostEqual(rot90["knn_frr"], 0.0)
            self.assertAlmostEqual(rot90["knn_tpr"], 1.0)
            self.assertGreater(rot90["mahalanobis_frr"], rot90["knn_frr"])
            self.assertGreater(rot90["knn_pixel_auroc"], 0.9)

            # Single-detector knn evaluation with include_unaligned=True
            knn_only_dir = root / "knn_only"
            knn_report = run_evaluation(
                data_root=data_root,
                category="bottle",
                output_dir=knn_only_dir,
                detector="knn",
                include_unaligned=True,
                max_memory_patches=2048,
            )
            self.assertEqual(knn_report["detector"], "knn")
            self.assertTrue((knn_only_dir / "knn.pt").exists())
            self.assertEqual(
                len(knn_report["conditions"]),
                len(DEFAULT_PERTURBATIONS) + len(UNALIGNED_PERTURBATIONS),
            )

    def test_discover_mvtec_categories_filters_incomplete_and_hidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp)
            self.assertEqual(discover_mvtec_categories(data_root / "missing"), [])

            # Valid categories
            for cat_name in ("hazelnut", "bottle"):
                cat = data_root / cat_name
                (cat / "train" / "good").mkdir(parents=True)
                (cat / "test" / "good").mkdir(parents=True)
                _make_synthetic_bottle(cat / "train" / "good" / "000.png")
                _make_synthetic_bottle(cat / "test" / "good" / "000.png")

            # Hidden cache dir and incomplete directories should be ignored
            (data_root / ".cache" / "train" / "good").mkdir(parents=True)
            (data_root / ".cache" / "test" / "good").mkdir(parents=True)
            _make_synthetic_bottle(data_root / ".cache" / "train" / "good" / "000.png")
            _make_synthetic_bottle(data_root / ".cache" / "test" / "good" / "000.png")

            (data_root / "empty_cat" / "train" / "good").mkdir(parents=True)
            (data_root / "empty_cat" / "test" / "good").mkdir(parents=True)

            (data_root / "no_test" / "train" / "good").mkdir(parents=True)
            _make_synthetic_bottle(data_root / "no_test" / "train" / "good" / "000.png")

            self.assertEqual(discover_mvtec_categories(data_root), ["bottle", "hazelnut"])

    def test_multi_category_evaluation_cli_and_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"
            categories = {
                "bottle": ("broken_small",),
                "hazelnut": ("crack", "hole"),
            }
            for cat_name, defect_types in categories.items():
                cat = data_root / cat_name
                (cat / "train" / "good").mkdir(parents=True)
                (cat / "test" / "good").mkdir(parents=True)
                for i in range(6):
                    _make_synthetic_bottle(
                        cat / "train" / "good" / f"{i:03d}.png",
                        defect=False,
                        contrast=0.95 + 0.02 * i,
                    )
                for i in range(2):
                    _make_synthetic_bottle(cat / "test" / "good" / f"{i:03d}.png", defect=False)
                for d_type in defect_types:
                    (cat / "test" / d_type).mkdir(parents=True)
                    (cat / "ground_truth" / d_type).mkdir(parents=True)
                    _make_synthetic_bottle(cat / "test" / d_type / "000.png", defect=True)
                    mask = Image.new("L", (128, 128), 0)
                    ImageDraw.Draw(mask).rectangle((56, 56, 72, 72), fill=255)
                    mask.save(cat / "ground_truth" / d_type / "000_mask.png")

            out_dir = root / "outputs"
            stdout_buf = io.StringIO()
            with mock.patch("sys.stdout", stdout_buf):
                rc = evaluate_main(
                    [
                        "--data-root",
                        str(data_root),
                        "--categories",
                        "bottle",
                        "hazelnut",
                        "--output-dir",
                        str(out_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            summary_path = out_dir / "multi_category_summary.json"
            self.assertTrue(summary_path.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual([c["category"] for c in summary["categories"]], ["bottle", "hazelnut"])
            self.assertTrue((out_dir / "bottle" / "metrics.json").exists())
            self.assertTrue((out_dir / "hazelnut" / "metrics.json").exists())

            haz_metrics = json.loads((out_dir / "hazelnut" / "metrics.json").read_text(encoding="utf-8"))
            orig_haz = next(c for c in haz_metrics["conditions"] if c["condition"] == "original")
            self.assertEqual(
                [d["defect_type"] for d in orig_haz["per_defect_type"]],
                ["crack", "hole"],
            )

            bench_dir = root / "bench_outputs"
            with mock.patch("sys.stdout", io.StringIO()):
                rc_bench = evaluate_main(
                    [
                        "--data-root",
                        str(data_root),
                        "--all-categories",
                        "--benchmark",
                        "--max-memory-patches",
                        "512",
                        "--output-dir",
                        str(bench_dir),
                    ]
                )
            self.assertEqual(rc_bench, 0)
            bench_summary = json.loads(
                (bench_dir / "multi_category_benchmark.json").read_text(encoding="utf-8")
            )
            self.assertEqual(bench_summary["mode"], "benchmark")
            self.assertEqual(
                [c["category"] for c in bench_summary["categories"]],
                ["bottle", "hazelnut"],
            )
            self.assertTrue((bench_dir / "bottle" / "benchmark.json").exists())
            self.assertTrue((bench_dir / "hazelnut" / "benchmark.json").exists())

    def test_category_artifact_resolution_prevents_cross_category_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "outputs"
            out_dir.mkdir(parents=True)
            (out_dir / "baseline.pt").write_bytes(b"bottle-ckpt")
            (out_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "category": "bottle",
                        "normalize_lighting": False,
                        "conditions": [
                            {
                                "condition": "original",
                                "auroc": 0.99,
                                "pixel_auroc": 0.95,
                                "false_reject_rate": 0.0,
                                "true_positive_rate": 0.92,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            haz_dir = out_dir / "hazelnut"
            haz_dir.mkdir(parents=True)
            (haz_dir / "baseline.pt").write_bytes(b"hazelnut-ckpt")
            (haz_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "category": "hazelnut",
                        "normalize_lighting": False,
                        "conditions": [
                            {
                                "condition": "original",
                                "auroc": 0.96,
                                "pixel_auroc": 0.91,
                                "false_reject_rate": 0.05,
                                "true_positive_rate": 0.90,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            bottle_ckpts, bottle_metrics_paths = resolve_category_artifact_paths(out_dir, "bottle")
            self.assertIn(out_dir / "baseline.pt", bottle_ckpts)
            b_base, b_norm = load_metrics_by_mode(bottle_metrics_paths, category="bottle")
            self.assertIsNotNone(b_base)
            self.assertIsNone(b_norm)
            self.assertEqual(b_base["category"], "bottle")

            haz_ckpts, haz_metrics_paths = resolve_category_artifact_paths(out_dir, "hazelnut")
            self.assertIn(haz_dir / "baseline.pt", haz_ckpts)
            self.assertNotIn(out_dir / "baseline.pt", haz_ckpts)
            h_base, _ = load_metrics_by_mode(haz_metrics_paths, category="hazelnut")
            self.assertIsNotNone(h_base)
            self.assertEqual(h_base["category"], "hazelnut")

            pill_ckpts, pill_metrics_paths = resolve_category_artifact_paths(out_dir, "pill")
            self.assertFalse(any(p.exists() for p in pill_ckpts))
            p_base, p_norm = load_metrics_by_mode(pill_metrics_paths, category="pill")
            self.assertIsNone(p_base)
            self.assertIsNone(p_norm)

            overview = build_multi_category_overview_rows(out_dir, ["bottle", "hazelnut", "pill"])
            self.assertEqual([row["Category"] for row in overview], ["bottle", "hazelnut"])
            self.assertEqual(overview[0]["Base AUROC"], "0.990")
            self.assertEqual(overview[1]["Base AUROC"], "0.960")

    def test_streamlit_app_category_switching_and_index_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_root = root / "mvtec"

            # bottle: 5 test images; hazelnut: 2 test images (smaller test set)
            for cat_name, good_count, defect_type in (("bottle", 4, "broken_small"), ("hazelnut", 1, "crack")):
                cat = data_root / cat_name
                (cat / "train" / "good").mkdir(parents=True)
                (cat / "test" / "good").mkdir(parents=True)
                (cat / "test" / defect_type).mkdir(parents=True)
                (cat / "ground_truth" / defect_type).mkdir(parents=True)
                for i in range(6):
                    _make_synthetic_bottle(
                        cat / "train" / "good" / f"{i:03d}.png",
                        defect=False,
                        contrast=0.9 + 0.03 * i,
                    )
                for i in range(good_count):
                    _make_synthetic_bottle(cat / "test" / "good" / f"{i:03d}.png", defect=False)
                _make_synthetic_bottle(cat / "test" / defect_type / "000.png", defect=True)
                mask = Image.new("L", (128, 128), 0)
                ImageDraw.Draw(mask).rectangle((56, 56, 72, 72), fill=255)
                mask.save(cat / "ground_truth" / defect_type / "000_mask.png")

            out_dir = root / "outputs"
            run_multi_category_evaluation(
                data_root=data_root,
                categories=["bottle", "hazelnut"],
                output_dir=out_dir,
            )

            app_path = Path(__file__).resolve().parents[1] / "app.py"
            with mock.patch.dict(
                os.environ,
                {
                    "INSPECT_DATA_ROOT": str(data_root),
                    "INSPECT_OUTPUT_DIR": str(out_dir),
                },
            ):
                at = AppTest.from_file(str(app_path), default_timeout=20)
                at.run()
                self.assertFalse(at.exception, f"Unexpected app exception: {at.exception}")
                self.assertEqual(
                    list(at.selectbox(key="selected_category").options),
                    ["bottle", "hazelnut"],
                )
                self.assertEqual(at.selectbox(key="selected_category").value, "bottle")

                # Select the last test image of bottle (index 4), which is out of bounds for hazelnut (len=2)
                at.selectbox[1].set_value(4).run()
                self.assertFalse(at.exception)

                # Switch category to hazelnut and verify clean reset to hazelnut's normal sample (index 1, after "crack")
                at.selectbox(key="selected_category").set_value("hazelnut").run()
                self.assertFalse(at.exception, f"Category switch raised: {at.exception}")
                self.assertIn("hazelnut", at.title[0].value)
                self.assertEqual(len(at.selectbox[1].options), 2)
                self.assertEqual(at.selectbox[1].value, 1)
                self.assertEqual(at.selectbox[2].value, "original")


if __name__ == "__main__":
    unittest.main()
