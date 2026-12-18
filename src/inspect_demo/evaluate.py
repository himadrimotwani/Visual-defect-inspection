"""Reproducible evaluation pipeline for the MVTec AD inspection baseline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve

from inspect_demo.dataset import Sample, load_mvtec_category
from inspect_demo.model import PatchMahalanobisInspector
from inspect_demo.perturbations import DEFAULT_PERTURBATIONS, PerturbationConfig, apply_perturbation
from inspect_demo.visualize import render_heatmap_overlay


@dataclass(frozen=True)
class SamplePrediction:
    """Prediction record for a single test image under a given condition."""

    sample_id: str
    path: str
    defect_type: str
    label: int
    score: float
    predicted_anomaly: bool


@dataclass(frozen=True)
class ConditionMetrics:
    """Image-level evaluation metrics for one perturbation condition."""

    condition: str
    auroc: float
    average_precision: float
    threshold: float
    false_reject_rate: float
    true_positive_rate: float
    false_positives: int
    normal_count: int
    missed_defects: int
    defect_count: int
    pixel_auroc: float | None
    best_pixel_iou: float | None
    best_pixel_iou_threshold: float | None
    thresholded_pixel_iou: float | None
    pixel_evaluated_count: int
    representative_false_positives: list[dict[str, object]]
    representative_missed_defects: list[dict[str, object]]


def _load_ground_truth_mask(sample: Sample, target_hw: tuple[int, int]) -> np.ndarray | None:
    """Load binary ground-truth defect mask resized to ``(height, width)``."""
    h, w = target_hw
    if sample.label == 0 and sample.mask_path is None:
        return np.zeros((h, w), dtype=bool)
    if sample.mask_path is None:
        return None
    with Image.open(sample.mask_path) as mask_img:
        resized = mask_img.convert("L").resize((w, h), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8) > 0


def compute_pixel_metrics(
    pixel_targets: np.ndarray,
    pixel_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    """Compute Pixel AUROC, thresholded IoU, and best IoU across all pixels."""
    y_true = np.asarray(pixel_targets, dtype=bool).ravel()
    y_score = np.asarray(pixel_scores, dtype=np.float32).ravel()
    if y_true.size != y_score.size:
        raise ValueError(
            f"Pixel target and score sizes differ: {y_true.size} vs {y_score.size}"
        )

    total_pos = int(y_true.sum())
    total_neg = int(y_true.size - total_pos)
    if y_true.size == 0 or total_pos == 0 or total_neg == 0:
        return {
            "pixel_auroc": None,
            "best_pixel_iou": None,
            "best_pixel_iou_threshold": None,
            "thresholded_pixel_iou": None,
        }

    pred_thr = y_score >= threshold
    tp_thr = int(np.logical_and(pred_thr, y_true).sum())
    union_thr = int(np.logical_or(pred_thr, y_true).sum())
    thresholded_iou = float(tp_thr / union_thr) if union_thr > 0 else 0.0

    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    pixel_auroc = float(auc(fpr, tpr))

    tp = tpr * total_pos
    fp = fpr * total_neg
    fn = total_pos - tp
    denom = tp + fp + fn
    ious = np.divide(tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)
    best_idx = int(np.argmax(ious))
    best_iou = float(ious[best_idx])
    best_thr_raw = float(thresholds[best_idx])
    best_iou_threshold = best_thr_raw if np.isfinite(best_thr_raw) else float(y_score.max())

    return {
        "pixel_auroc": pixel_auroc,
        "best_pixel_iou": best_iou,
        "best_pixel_iou_threshold": best_iou_threshold,
        "thresholded_pixel_iou": thresholded_iou,
    }


def evaluate_condition(
    inspector: PatchMahalanobisInspector,
    test_samples: Sequence[Sample],
    config: PerturbationConfig,
    threshold: float,
    max_examples: int = 3,
) -> tuple[ConditionMetrics, list[SamplePrediction]]:
    """Score all test samples under one perturbation and compute metrics."""
    predictions: list[SamplePrediction] = []
    pixel_targets: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    for sample in test_samples:
        with Image.open(sample.path) as img:
            res = inspector.score_image(img, perturbation=config)
        pred_anom = bool(res.score >= threshold)
        predictions.append(
            SamplePrediction(
                sample_id=sample.sample_id,
                path=str(sample.path),
                defect_type=sample.defect_type,
                label=sample.label,
                score=float(res.score),
                predicted_anomaly=pred_anom,
            )
        )
        gt_mask = _load_ground_truth_mask(sample, res.heatmap.shape)
        if gt_mask is not None:
            pixel_targets.append(gt_mask)
            pixel_scores.append(res.heatmap)

    labels = [p.label for p in predictions]
    scores = [p.score for p in predictions]
    auroc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))

    normals = [p for p in predictions if p.label == 0]
    defects = [p for p in predictions if p.label == 1]
    fps = sorted([p for p in normals if p.predicted_anomaly], key=lambda p: p.score, reverse=True)
    fns = sorted([p for p in defects if not p.predicted_anomaly], key=lambda p: p.score)

    frr = len(fps) / len(normals) if normals else 0.0
    tpr = (len(defects) - len(fns)) / len(defects) if defects else 0.0

    if pixel_targets:
        pixel_stats = compute_pixel_metrics(
            np.stack(pixel_targets, axis=0),
            np.stack(pixel_scores, axis=0),
            threshold=threshold,
        )
    else:
        pixel_stats = {
            "pixel_auroc": None,
            "best_pixel_iou": None,
            "best_pixel_iou_threshold": None,
            "thresholded_pixel_iou": None,
        }

    metrics = ConditionMetrics(
        condition=config.name,
        auroc=auroc,
        average_precision=ap,
        threshold=threshold,
        false_reject_rate=frr,
        true_positive_rate=tpr,
        false_positives=len(fps),
        normal_count=len(normals),
        missed_defects=len(fns),
        defect_count=len(defects),
        pixel_auroc=pixel_stats["pixel_auroc"],
        best_pixel_iou=pixel_stats["best_pixel_iou"],
        best_pixel_iou_threshold=pixel_stats["best_pixel_iou_threshold"],
        thresholded_pixel_iou=pixel_stats["thresholded_pixel_iou"],
        pixel_evaluated_count=len(pixel_targets),
        representative_false_positives=[asdict(p) for p in fps[:max_examples]],
        representative_missed_defects=[asdict(p) for p in fns[:max_examples]],
    )
    return metrics, predictions


def _save_example_overlays(
    inspector: PatchMahalanobisInspector,
    test_samples: Sequence[Sample],
    threshold: float,
    output_dir: Path,
) -> dict[str, str]:
    """Save representative heatmap overlays (normal, real defect, lighting failure)."""
    examples_dir = output_dir / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    sample_by_id = {s.sample_id: s for s in test_samples}

    # Pick lowest-scoring normal, highest-scoring defect, and a normal under lighting_bright.
    orig_records: list[tuple[Sample, float]] = []
    for s in test_samples:
        with Image.open(s.path) as img:
            res = inspector.score_image(img, DEFAULT_PERTURBATIONS["original"])
        orig_records.append((s, res.score))

    normal_best = min((r for r in orig_records if r[0].label == 0), key=lambda r: r[1])[0]
    defect_best = max((r for r in orig_records if r[0].label == 1), key=lambda r: r[1])[0]
    missed_defects = [r for r in orig_records if r[0].label == 1 and r[1] < threshold]

    saved: dict[str, str] = {}
    cases: list[tuple[str, Sample, PerturbationConfig]] = [
        ("normal_pass", normal_best, DEFAULT_PERTURBATIONS["original"]),
        ("real_defect", defect_best, DEFAULT_PERTURBATIONS["original"]),
        ("lighting_failure", normal_best, DEFAULT_PERTURBATIONS["lighting_bright"]),
    ]
    if missed_defects:
        missed_sample = min(missed_defects, key=lambda r: r[1])[0]
        cases.append(("missed_defect", missed_sample, DEFAULT_PERTURBATIONS["original"]))

    vmax = max(threshold * 2.0, 10.0)
    for tag, sample, cfg in cases:
        s = sample_by_id[sample.sample_id]
        with Image.open(s.path) as img:
            perturbed = apply_perturbation(img, cfg)
            res = inspector.score_image(perturbed)
            overlay = render_heatmap_overlay(perturbed, res.heatmap, vmax=vmax)
        out_path = examples_dir / f"{tag}.png"
        overlay.save(out_path)
        saved[tag] = str(out_path)
    return saved


def run_evaluation(
    data_root: Path,
    category: str = "bottle",
    output_dir: Path = Path("outputs"),
    val_fraction: float = 0.2,
    quantile: float = 0.95,
    normalize_lighting: bool = False,
) -> dict[str, object]:
    """Fit baseline, calibrate threshold on val_good, and evaluate all conditions."""
    train_fit, val_good, test_samples = load_mvtec_category(
        data_root=data_root,
        category=category,
        val_fraction=val_fraction,
    )
    inspector = PatchMahalanobisInspector(normalize_lighting=normalize_lighting).fit(
        [s.path for s in train_fit]
    )
    threshold = inspector.calibrate_threshold([s.path for s in val_good], quantile=quantile)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "baseline.pt"
    inspector.save(model_path)

    all_metrics: list[ConditionMetrics] = []
    for cfg in DEFAULT_PERTURBATIONS.values():
        metrics, _ = evaluate_condition(inspector, test_samples, cfg, threshold)
        all_metrics.append(metrics)

    example_paths = _save_example_overlays(inspector, test_samples, threshold, output_dir)

    report = {
        "category": category,
        "normalize_lighting": normalize_lighting,
        "splits": {
            "train_fit": len(train_fit),
            "val_good": len(val_good),
            "test_total": len(test_samples),
            "test_good": sum(1 for s in test_samples if s.label == 0),
            "test_defect": sum(1 for s in test_samples if s.label == 1),
        },
        "calibration": {
            "method": f"val_good_quantile_{quantile:.2f}",
            "threshold": threshold,
        },
        "model_path": str(model_path),
        "example_overlays": example_paths,
        "conditions": [asdict(m) for m in all_metrics],
    }

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate PyTorch MVTec AD inspection baseline.")
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument(
        "--normalize-lighting",
        action="store_true",
        help="Apply local illumination + channel z-normalization before feature extraction.",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        data_root=args.data_root,
        category=args.category,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        quantile=args.quantile,
        normalize_lighting=args.normalize_lighting,
    )

    print(
        f"Category: {report['category']} | "
        f"train_fit={report['splits']['train_fit']}, "
        f"val_good={report['splits']['val_good']}, "
        f"test={report['splits']['test_total']} | "
        f"threshold={report['calibration']['threshold']:.4f}"
    )
    print("-" * 114)
    print(
        f"{'Condition':16s} | {'AUROC':>6s} | {'AP':>6s} | {'PixAUC':>6s} | "
        f"{'BestIoU':>7s} | {'ThrIoU':>7s} | {'FRR':>12s} | {'TPR (Recall)':>18s}"
    )
    print("-" * 114)
    for c in report["conditions"]:
        pix_auc = f"{c['pixel_auroc']:.3f}" if c["pixel_auroc"] is not None else "N/A"
        best_iou = f"{c['best_pixel_iou']:.3f}" if c["best_pixel_iou"] is not None else "N/A"
        thr_iou = (
            f"{c['thresholded_pixel_iou']:.3f}" if c["thresholded_pixel_iou"] is not None else "N/A"
        )
        frr_str = f"{c['false_reject_rate']:.3f} ({c['false_positives']}/{c['normal_count']})"
        tpr_str = f"{c['true_positive_rate']:.3f} (miss {c['missed_defects']}/{c['defect_count']})"
        print(
            f"{c['condition']:16s} | {c['auroc']:6.3f} | {c['average_precision']:6.3f} | "
            f"{pix_auc:>6s} | {best_iou:>7s} | {thr_iou:>7s} | "
            f"{frr_str:>12s} | {tpr_str:>18s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
