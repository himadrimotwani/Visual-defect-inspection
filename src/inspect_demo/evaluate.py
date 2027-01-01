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

from inspect_demo.dataset import Sample, discover_mvtec_categories, load_mvtec_category
from inspect_demo.model import PatchInspector, PatchKNNInspector, PatchMahalanobisInspector
from inspect_demo.perturbations import (
    DEFAULT_PERTURBATIONS,
    UNALIGNED_PERTURBATIONS,
    PerturbationConfig,
    apply_perturbation,
)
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
class DefectTypeMetrics:
    """Evaluation metrics for one defect type against normal test images."""

    defect_type: str
    count: int
    detected: int
    missed: int
    true_positive_rate: float
    auroc: float | None
    average_precision: float | None
    pixel_auroc: float | None
    best_pixel_iou: float | None
    thresholded_pixel_iou: float | None
    mean_score: float
    min_score: float
    max_score: float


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
    per_defect_type: list[DefectTypeMetrics]


def _load_ground_truth_mask(
    sample: Sample,
    target_hw: tuple[int, int],
    perturbation: PerturbationConfig | None = None,
) -> np.ndarray | None:
    """Load binary ground-truth defect mask resized to ``(height, width)``."""
    h, w = target_hw
    if sample.label == 0 and sample.mask_path is None:
        return np.zeros((h, w), dtype=bool)
    if sample.mask_path is None:
        return None
    with Image.open(sample.mask_path) as mask_img:
        mask_l = mask_img.convert("L")
        if perturbation is not None and perturbation.kind == "rotate":
            angle = float(perturbation.param) % 360.0
            if np.isclose(angle, 90.0):
                mask_l = mask_l.transpose(Image.Transpose.ROTATE_90)
            elif np.isclose(angle, 180.0):
                mask_l = mask_l.transpose(Image.Transpose.ROTATE_180)
            elif np.isclose(angle, 270.0):
                mask_l = mask_l.transpose(Image.Transpose.ROTATE_270)
            else:
                mask_l = mask_l.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)
        resized = mask_l.resize((w, h), Image.Resampling.NEAREST)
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


def compute_defect_type_breakdown(
    predictions: Sequence[SamplePrediction],
    pixel_by_sample_id: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    threshold: float = 0.0,
) -> list[DefectTypeMetrics]:
    """Compute per-defect-type detection and localization metrics vs. normal test images."""
    normals = [p for p in predictions if p.label == 0]
    defects = [p for p in predictions if p.label == 1]
    defect_types = sorted({p.defect_type for p in defects})

    normal_scores = [p.score for p in normals]
    normal_pixels = (
        [pixel_by_sample_id[p.sample_id] for p in normals if p.sample_id in pixel_by_sample_id]
        if pixel_by_sample_id
        else []
    )

    breakdown: list[DefectTypeMetrics] = []
    for defect_type in defect_types:
        subset = [p for p in defects if p.defect_type == defect_type]
        scores = [p.score for p in subset]
        detected = sum(1 for p in subset if p.predicted_anomaly)
        missed = len(subset) - detected
        tpr = detected / len(subset) if subset else 0.0

        if normals and subset:
            pair_labels = [0] * len(normals) + [1] * len(subset)
            pair_scores = normal_scores + scores
            auroc: float | None = float(roc_auc_score(pair_labels, pair_scores))
            ap: float | None = float(average_precision_score(pair_labels, pair_scores))
        else:
            auroc = None
            ap = None

        subset_pixels = (
            [pixel_by_sample_id[p.sample_id] for p in subset if p.sample_id in pixel_by_sample_id]
            if pixel_by_sample_id
            else []
        )
        if subset_pixels:
            combined_pixels = normal_pixels + subset_pixels
            pixel_stats = compute_pixel_metrics(
                np.stack([target for target, _ in combined_pixels], axis=0),
                np.stack([score_map for _, score_map in combined_pixels], axis=0),
                threshold=threshold,
            )
        else:
            pixel_stats = {
                "pixel_auroc": None,
                "best_pixel_iou": None,
                "thresholded_pixel_iou": None,
            }

        breakdown.append(
            DefectTypeMetrics(
                defect_type=defect_type,
                count=len(subset),
                detected=detected,
                missed=missed,
                true_positive_rate=tpr,
                auroc=auroc,
                average_precision=ap,
                pixel_auroc=pixel_stats["pixel_auroc"],
                best_pixel_iou=pixel_stats["best_pixel_iou"],
                thresholded_pixel_iou=pixel_stats["thresholded_pixel_iou"],
                mean_score=float(np.mean(scores)),
                min_score=float(np.min(scores)),
                max_score=float(np.max(scores)),
            )
        )
    return breakdown


def evaluate_condition(
    inspector: PatchInspector,
    test_samples: Sequence[Sample],
    config: PerturbationConfig,
    threshold: float,
    max_examples: int = 3,
) -> tuple[ConditionMetrics, list[SamplePrediction]]:
    """Score all test samples under one perturbation and compute metrics."""
    predictions: list[SamplePrediction] = []
    pixel_targets: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    pixel_by_sample_id: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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
        gt_mask = _load_ground_truth_mask(sample, res.heatmap.shape, perturbation=config)
        if gt_mask is not None:
            pixel_targets.append(gt_mask)
            pixel_scores.append(res.heatmap)
            pixel_by_sample_id[sample.sample_id] = (gt_mask, res.heatmap)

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

    per_defect = compute_defect_type_breakdown(
        predictions,
        pixel_by_sample_id=pixel_by_sample_id,
        threshold=threshold,
    )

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
        per_defect_type=per_defect,
    )
    return metrics, predictions


def _save_example_overlays(
    inspector: PatchInspector,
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


def build_inspector(
    detector: str = "mahalanobis",
    normalize_lighting: bool = False,
    max_memory_patches: int = 4096,
    n_neighbors: int = 3,
) -> PatchInspector:
    """Instantiate a detector by name."""
    if detector == "mahalanobis":
        return PatchMahalanobisInspector(normalize_lighting=normalize_lighting)
    if detector == "knn":
        return PatchKNNInspector(
            normalize_lighting=normalize_lighting,
            max_memory_patches=max_memory_patches,
            n_neighbors=n_neighbors,
        )
    raise ValueError(f"Unsupported detector '{detector}'. Choose 'mahalanobis' or 'knn'.")


def _condition_configs(include_unaligned: bool) -> list[PerturbationConfig]:
    configs = list(DEFAULT_PERTURBATIONS.values())
    if include_unaligned:
        configs.extend(UNALIGNED_PERTURBATIONS.values())
    return configs


def run_evaluation(
    data_root: Path,
    category: str = "bottle",
    output_dir: Path = Path("outputs"),
    val_fraction: float = 0.2,
    quantile: float = 0.95,
    normalize_lighting: bool = False,
    detector: str = "mahalanobis",
    include_unaligned: bool = False,
    max_memory_patches: int = 4096,
    n_neighbors: int = 3,
) -> dict[str, object]:
    """Fit detector, calibrate threshold on val_good, and evaluate all conditions."""
    train_fit, val_good, test_samples = load_mvtec_category(
        data_root=data_root,
        category=category,
        val_fraction=val_fraction,
    )
    inspector = build_inspector(
        detector=detector,
        normalize_lighting=normalize_lighting,
        max_memory_patches=max_memory_patches,
        n_neighbors=n_neighbors,
    ).fit([s.path for s in train_fit])
    threshold = inspector.calibrate_threshold([s.path for s in val_good], quantile=quantile)

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = "knn.pt" if detector == "knn" else "baseline.pt"
    model_path = output_dir / ckpt_name
    inspector.save(model_path)

    all_metrics: list[ConditionMetrics] = []
    for cfg in _condition_configs(include_unaligned):
        metrics, _ = evaluate_condition(inspector, test_samples, cfg, threshold)
        all_metrics.append(metrics)

    example_paths = _save_example_overlays(inspector, test_samples, threshold, output_dir)

    report = {
        "category": category,
        "detector": detector,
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


def run_benchmark(
    data_root: Path,
    category: str = "bottle",
    output_dir: Path = Path("outputs"),
    val_fraction: float = 0.2,
    quantile: float = 0.95,
    normalize_lighting: bool = False,
    include_unaligned: bool = True,
    max_memory_patches: int = 4096,
    n_neighbors: int = 3,
) -> dict[str, object]:
    """Benchmark PatchMahalanobisInspector vs. PatchKNNInspector on identical splits."""
    configs = _condition_configs(include_unaligned)

    mah_report = run_evaluation(
        data_root=data_root,
        category=category,
        output_dir=output_dir / "mahalanobis",
        val_fraction=val_fraction,
        quantile=quantile,
        normalize_lighting=normalize_lighting,
        detector="mahalanobis",
        include_unaligned=include_unaligned,
    )
    knn_report = run_evaluation(
        data_root=data_root,
        category=category,
        output_dir=output_dir / "knn",
        val_fraction=val_fraction,
        quantile=quantile,
        normalize_lighting=normalize_lighting,
        detector="knn",
        include_unaligned=include_unaligned,
        max_memory_patches=max_memory_patches,
        n_neighbors=n_neighbors,
    )

    mah_by_cond = {c["condition"]: c for c in mah_report["conditions"]}
    knn_by_cond = {c["condition"]: c for c in knn_report["conditions"]}
    comparison: list[dict[str, object]] = []
    for cfg in configs:
        m = mah_by_cond[cfg.name]
        k = knn_by_cond[cfg.name]
        comparison.append(
            {
                "condition": cfg.name,
                "mahalanobis_auroc": m["auroc"],
                "knn_auroc": k["auroc"],
                "mahalanobis_pixel_auroc": m["pixel_auroc"],
                "knn_pixel_auroc": k["pixel_auroc"],
                "mahalanobis_frr": m["false_reject_rate"],
                "knn_frr": k["false_reject_rate"],
                "mahalanobis_tpr": m["true_positive_rate"],
                "knn_tpr": k["true_positive_rate"],
            }
        )

    benchmark_report = {
        "category": category,
        "normalize_lighting": normalize_lighting,
        "include_unaligned": include_unaligned,
        "splits": mah_report["splits"],
        "detectors": {
            "mahalanobis": {
                "threshold": mah_report["calibration"]["threshold"],
                "model_path": mah_report["model_path"],
            },
            "knn": {
                "threshold": knn_report["calibration"]["threshold"],
                "model_path": knn_report["model_path"],
                "max_memory_patches": max_memory_patches,
                "n_neighbors": n_neighbors,
            },
        },
        "comparison": comparison,
        "reports": {
            "mahalanobis": mah_report,
            "knn": knn_report,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    bench_path = output_dir / "benchmark.json"
    bench_path.write_text(json.dumps(benchmark_report, indent=2), encoding="utf-8")
    return benchmark_report


def run_multi_category_evaluation(
    data_root: Path,
    categories: Sequence[str],
    output_dir: Path = Path("outputs"),
    val_fraction: float = 0.2,
    quantile: float = 0.95,
    normalize_lighting: bool = False,
    detector: str = "mahalanobis",
    include_unaligned: bool = False,
    max_memory_patches: int = 4096,
    n_neighbors: int = 3,
    benchmark: bool = False,
    per_category_subdir: str | None = None,
) -> dict[str, object]:
    """Run evaluation or benchmarking across multiple MVTec AD categories."""
    unique_categories = list(dict.fromkeys(categories))
    if not unique_categories:
        raise ValueError("At least one category must be provided for multi-category evaluation.")

    entries: list[dict[str, object]] = []
    reports: dict[str, dict[str, object]] = {}

    for cat in unique_categories:
        cat_out_dir = output_dir / cat / per_category_subdir if per_category_subdir else output_dir / cat
        if benchmark:
            bench = run_benchmark(
                data_root=data_root,
                category=cat,
                output_dir=cat_out_dir,
                val_fraction=val_fraction,
                quantile=quantile,
                normalize_lighting=normalize_lighting,
                include_unaligned=True,
                max_memory_patches=max_memory_patches,
                n_neighbors=n_neighbors,
            )
            reports[cat] = bench
            comp = bench["comparison"]
            orig = next((r for r in comp if r["condition"] == "original"), comp[0])
            rot90 = next((r for r in comp if r["condition"] == "rotate_90"), None)
            entries.append(
                {
                    "category": cat,
                    "splits": bench["splits"],
                    "detectors": bench["detectors"],
                    "benchmark_path": str(cat_out_dir / "benchmark.json"),
                    "original": orig,
                    "rotate_90": rot90,
                    "mean_mahalanobis_auroc": float(np.mean([r["mahalanobis_auroc"] for r in comp])),
                    "mean_knn_auroc": float(np.mean([r["knn_auroc"] for r in comp])),
                }
            )
        else:
            report = run_evaluation(
                data_root=data_root,
                category=cat,
                output_dir=cat_out_dir,
                val_fraction=val_fraction,
                quantile=quantile,
                normalize_lighting=normalize_lighting,
                detector=detector,
                include_unaligned=include_unaligned,
                max_memory_patches=max_memory_patches,
                n_neighbors=n_neighbors,
            )
            reports[cat] = report
            conditions = report["conditions"]
            orig = next((c for c in conditions if c["condition"] == "original"), conditions[0])
            pix_aurocs = [c["pixel_auroc"] for c in conditions if c.get("pixel_auroc") is not None]
            entries.append(
                {
                    "category": cat,
                    "detector": report["detector"],
                    "normalize_lighting": report["normalize_lighting"],
                    "splits": report["splits"],
                    "threshold": report["calibration"]["threshold"],
                    "model_path": report["model_path"],
                    "metrics_path": str(cat_out_dir / "metrics.json"),
                    "original": {
                        "auroc": orig["auroc"],
                        "average_precision": orig["average_precision"],
                        "pixel_auroc": orig["pixel_auroc"],
                        "best_pixel_iou": orig["best_pixel_iou"],
                        "thresholded_pixel_iou": orig["thresholded_pixel_iou"],
                        "false_reject_rate": orig["false_reject_rate"],
                        "true_positive_rate": orig["true_positive_rate"],
                    },
                    "mean_auroc": float(np.mean([c["auroc"] for c in conditions])),
                    "mean_pixel_auroc": float(np.mean(pix_aurocs)) if pix_aurocs else None,
                    "mean_frr": float(np.mean([c["false_reject_rate"] for c in conditions])),
                    "mean_tpr": float(np.mean([c["true_positive_rate"] for c in conditions])),
                }
            )

    summary = {
        "mode": "benchmark" if benchmark else "evaluation",
        "detector": "benchmark" if benchmark else detector,
        "normalize_lighting": normalize_lighting,
        "categories": entries,
        "reports": reports,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_name = "multi_category_benchmark.json" if benchmark else "multi_category_summary.json"
    (output_dir / summary_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _fmt_opt(value: float | None, width: int = 6) -> str:
    return f"{value:{width}.3f}" if value is not None else f"{'N/A':>{width}s}"


def _print_condition_table(report: dict[str, object]) -> None:
    print(
        f"Category: {report['category']} | "
        f"detector={report.get('detector', 'mahalanobis')} | "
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
        pix_auc = _fmt_opt(c["pixel_auroc"], 6)
        best_iou = _fmt_opt(c["best_pixel_iou"], 7)
        thr_iou = _fmt_opt(c["thresholded_pixel_iou"], 7)
        frr_str = f"{c['false_reject_rate']:.3f} ({c['false_positives']}/{c['normal_count']})"
        tpr_str = f"{c['true_positive_rate']:.3f} (miss {c['missed_defects']}/{c['defect_count']})"
        print(
            f"{c['condition']:16s} | {c['auroc']:6.3f} | {c['average_precision']:6.3f} | "
            f"{pix_auc} | {best_iou} | {thr_iou} | "
            f"{frr_str:>12s} | {tpr_str:>18s}"
        )

    if any(c.get("per_defect_type") for c in report["conditions"]):
        print()
        print("Per-Defect-Type Breakdown (vs. normal test images):")
        print("-" * 114)
        print(
            f"{'Condition':16s} | {'Defect Type':14s} | {'Count':>5s} | {'AUROC':>6s} | "
            f"{'AP':>6s} | {'PixAUC':>6s} | {'BestIoU':>7s} | {'ThrIoU':>7s} | {'TPR (Recall)':>18s}"
        )
        print("-" * 114)
        for c in report["conditions"]:
            for d in c.get("per_defect_type", []):
                auroc_s = _fmt_opt(d["auroc"], 6)
                ap_s = _fmt_opt(d["average_precision"], 6)
                pix_auc = _fmt_opt(d["pixel_auroc"], 6)
                best_iou = _fmt_opt(d["best_pixel_iou"], 7)
                thr_iou = _fmt_opt(d["thresholded_pixel_iou"], 7)
                tpr_str = f"{d['true_positive_rate']:.3f} (miss {d['missed']}/{d['count']})"
                print(
                    f"{c['condition']:16s} | {d['defect_type']:14s} | {d['count']:5d} | {auroc_s} | "
                    f"{ap_s} | {pix_auc} | {best_iou} | {thr_iou} | {tpr_str:>18s}"
                )


def _print_multi_category_table(summary: dict[str, object]) -> None:
    print(f"Multi-Category Summary ({summary['mode']}, normalize_lighting={summary['normalize_lighting']})")
    if summary["mode"] == "benchmark":
        print("-" * 102)
        print(
            f"{'Category':14s} | {'Train':>5s} | {'Test':>5s} | {'OrigMah':>7s} | {'OrigKNN':>7s} | "
            f"{'RotMahFRR':>9s} | {'RotKNNFRR':>9s} | {'MeanMah':>7s} | {'MeanKNN':>7s}"
        )
        print("-" * 102)
        for row in summary["categories"]:
            orig = row["original"]
            rot90 = row.get("rotate_90") or {}
            splits = row["splits"]
            print(
                f"{row['category']:14s} | {splits['train_fit']:5d} | {splits['test_total']:5d} | "
                f"{orig['mahalanobis_auroc']:7.3f} | {orig['knn_auroc']:7.3f} | "
                f"{_fmt_opt(rot90.get('mahalanobis_frr'), 9)} | "
                f"{_fmt_opt(rot90.get('knn_frr'), 9)} | "
                f"{row['mean_mahalanobis_auroc']:7.3f} | {row['mean_knn_auroc']:7.3f}"
            )
        return

    print("-" * 108)
    print(
        f"{'Category':14s} | {'Train':>5s} | {'Test':>5s} | {'Thr':>7s} | {'OrigAUC':>7s} | "
        f"{'OrigPix':>7s} | {'OrigFRR':>7s} | {'OrigTPR':>7s} | {'MeanAUC':>7s} | {'MeanFRR':>7s}"
    )
    print("-" * 108)
    for row in summary["categories"]:
        orig = row["original"]
        splits = row["splits"]
        print(
            f"{row['category']:14s} | {splits['train_fit']:5d} | {splits['test_total']:5d} | "
            f"{row['threshold']:7.3f} | {orig['auroc']:7.3f} | "
            f"{_fmt_opt(orig.get('pixel_auroc'), 7)} | "
            f"{orig['false_reject_rate']:7.3f} | {orig['true_positive_rate']:7.3f} | "
            f"{row['mean_auroc']:7.3f} | {row['mean_frr']:7.3f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate PyTorch MVTec AD inspection detectors.")
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--category", type=str, default="bottle")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Evaluate multiple MVTec AD categories (e.g. --categories bottle hazelnut metal_nut).",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="Discover and evaluate all MVTec AD categories present under --data-root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/ for bottle, outputs/<category>/ for other categories).",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--quantile", type=float, default=0.95)
    parser.add_argument(
        "--detector",
        type=str,
        default="mahalanobis",
        choices=("mahalanobis", "knn"),
        help="Detector architecture to fit and evaluate (default: mahalanobis).",
    )
    parser.add_argument(
        "--include-unaligned",
        action="store_true",
        help="Also evaluate rotation conditions (rotate_90, rotate_180).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Benchmark PatchMahalanobisInspector vs. PatchKNNInspector across all conditions.",
    )
    parser.add_argument(
        "--max-memory-patches",
        type=int,
        default=4096,
        help="Coreset memory bank size for PatchKNNInspector (default: 4096).",
    )
    parser.add_argument(
        "--n-neighbors",
        type=int,
        default=3,
        help="Number of nearest neighbors averaged by PatchKNNInspector (default: 3).",
    )
    parser.add_argument(
        "--normalize-lighting",
        action="store_true",
        help="Apply local illumination + channel z-normalization before feature extraction.",
    )
    args = parser.parse_args(argv)

    if args.all_categories and args.categories:
        parser.error("Pass either --all-categories or --categories, not both.")

    if args.all_categories:
        selected_categories = discover_mvtec_categories(args.data_root)
        if not selected_categories:
            parser.error(f"No MVTec AD categories found under {args.data_root}")
    elif args.categories:
        selected_categories = list(dict.fromkeys(args.categories))
    else:
        selected_categories = None

    if selected_categories is not None:
        base_out = args.output_dir if args.output_dir is not None else Path("outputs")
        subdir = (
            "normalized"
            if args.output_dir is None and args.normalize_lighting and not args.benchmark
            else ("benchmark" if args.output_dir is None and args.benchmark else None)
        )
        summary = run_multi_category_evaluation(
            data_root=args.data_root,
            categories=selected_categories,
            output_dir=base_out,
            val_fraction=args.val_fraction,
            quantile=args.quantile,
            normalize_lighting=args.normalize_lighting,
            detector=args.detector,
            include_unaligned=args.include_unaligned,
            max_memory_patches=args.max_memory_patches,
            n_neighbors=args.n_neighbors,
            benchmark=args.benchmark,
            per_category_subdir=subdir,
        )
        _print_multi_category_table(summary)
        return 0

    if args.output_dir is not None:
        single_out = args.output_dir
    elif args.category == "bottle":
        single_out = Path("outputs")
    elif args.benchmark:
        single_out = Path("outputs") / args.category / "benchmark"
    elif args.normalize_lighting:
        single_out = Path("outputs") / args.category / "normalized"
    else:
        single_out = Path("outputs") / args.category

    if args.benchmark:
        bench = run_benchmark(
            data_root=args.data_root,
            category=args.category,
            output_dir=single_out,
            val_fraction=args.val_fraction,
            quantile=args.quantile,
            normalize_lighting=args.normalize_lighting,
            include_unaligned=True,
            max_memory_patches=args.max_memory_patches,
            n_neighbors=args.n_neighbors,
        )
        print(
            f"Benchmark ({bench['category']}) | "
            f"Mahalanobis thr={bench['detectors']['mahalanobis']['threshold']:.4f} | "
            f"PatchKNN thr={bench['detectors']['knn']['threshold']:.4f}"
        )
        print("-" * 102)
        print(
            f"{'Condition':16s} | {'MahAUC':>6s} | {'KNNAUC':>6s} | "
            f"{'MahPix':>6s} | {'KNNPix':>6s} | {'MahFRR':>6s} | {'KNNFRR':>6s} | "
            f"{'MahTPR':>6s} | {'KNNTPR':>6s}"
        )
        print("-" * 102)
        for row in bench["comparison"]:
            print(
                f"{row['condition']:16s} | {row['mahalanobis_auroc']:6.3f} | {row['knn_auroc']:6.3f} | "
                f"{_fmt_opt(row['mahalanobis_pixel_auroc'], 6)} | "
                f"{_fmt_opt(row['knn_pixel_auroc'], 6)} | "
                f"{row['mahalanobis_frr']:6.3f} | {row['knn_frr']:6.3f} | "
                f"{row['mahalanobis_tpr']:6.3f} | {row['knn_tpr']:6.3f}"
            )
        return 0

    report = run_evaluation(
        data_root=args.data_root,
        category=args.category,
        output_dir=single_out,
        val_fraction=args.val_fraction,
        quantile=args.quantile,
        normalize_lighting=args.normalize_lighting,
        detector=args.detector,
        include_unaligned=args.include_unaligned,
        max_memory_patches=args.max_memory_patches,
        n_neighbors=args.n_neighbors,
    )
    _print_condition_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
