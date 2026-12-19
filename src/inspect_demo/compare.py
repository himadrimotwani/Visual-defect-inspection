"""Comparison helpers for Baseline vs. Lighting-Normalized inspection modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from inspect_demo.model import PatchMahalanobisInspector
from inspect_demo.perturbations import PerturbationConfig, apply_perturbation
from inspect_demo.visualize import render_heatmap_overlay


@dataclass(frozen=True)
class ModeOutcome:
    """Inspection result and rendered heatmap overlay for one detector mode."""

    mode: str
    label: str
    score: float
    threshold: float
    is_anomaly: bool
    verdict: str
    threshold_ratio: float
    heatmap: np.ndarray
    overlay: Image.Image


@dataclass(frozen=True)
class ComparisonOutcome:
    """Side-by-side comparison of Baseline vs. Lighting-Normalized modes on one image."""

    perturbation: str
    perturbed_image: Image.Image
    baseline: ModeOutcome
    normalized: ModeOutcome
    verdict_changed: bool
    comparison_summary: str


def load_or_fit_inspector_pair(
    train_paths: Sequence[Path],
    val_paths: Sequence[Path],
    checkpoint_paths: Sequence[Path] = (),
    quantile: float = 0.95,
    image_size: int = 256,
    grid_size: int = 32,
) -> tuple[PatchMahalanobisInspector, PatchMahalanobisInspector]:
    """Load saved baseline/normalized inspectors when available, fitting any missing mode."""
    baseline: PatchMahalanobisInspector | None = None
    normalized: PatchMahalanobisInspector | None = None

    for ckpt in checkpoint_paths:
        if not ckpt.exists():
            continue
        loaded = PatchMahalanobisInspector.load(ckpt)
        if loaded.normalize_lighting and normalized is None:
            normalized = loaded
        elif not loaded.normalize_lighting and baseline is None:
            baseline = loaded

    if baseline is None:
        baseline = PatchMahalanobisInspector(
            image_size=image_size,
            grid_size=grid_size,
            normalize_lighting=False,
        ).fit(train_paths)
    if baseline.threshold is None:
        baseline.calibrate_threshold(val_paths, quantile=quantile)

    if normalized is None:
        normalized = PatchMahalanobisInspector(
            image_size=image_size,
            grid_size=grid_size,
            normalize_lighting=True,
        ).fit(train_paths)
    if normalized.threshold is None:
        normalized.calibrate_threshold(val_paths, quantile=quantile)

    return baseline, normalized


def evaluate_single_mode(
    inspector: PatchMahalanobisInspector,
    image: Image.Image,
    mode: str,
    label: str,
) -> ModeOutcome:
    """Score an already-perturbed image with one inspector and render its overlay."""
    threshold = float(inspector.threshold or 0.0)
    result = inspector.score_image(image)
    is_anomaly = bool(result.is_anomaly) if result.is_anomaly is not None else bool(
        result.score >= threshold
    )
    verdict = "REJECT (Anomaly)" if is_anomaly else "PASS (Normal)"
    threshold_ratio = float(result.score / threshold) if threshold > 0.0 else 0.0
    vmax = max(threshold * 2.0, float(result.heatmap.max()), 10.0)
    overlay = render_heatmap_overlay(image, result.heatmap, vmax=vmax)
    return ModeOutcome(
        mode=mode,
        label=label,
        score=float(result.score),
        threshold=threshold,
        is_anomaly=is_anomaly,
        verdict=verdict,
        threshold_ratio=threshold_ratio,
        heatmap=result.heatmap,
        overlay=overlay,
    )


def compare_inspectors_on_image(
    baseline_inspector: PatchMahalanobisInspector,
    normalized_inspector: PatchMahalanobisInspector,
    raw_image: Image.Image,
    perturbation: PerturbationConfig,
) -> ComparisonOutcome:
    """Run Baseline and Lighting-Normalized inspectors side by side on one image."""
    perturbed = apply_perturbation(raw_image, perturbation)
    baseline_out = evaluate_single_mode(
        baseline_inspector, perturbed, mode="baseline", label="Baseline"
    )
    normalized_out = evaluate_single_mode(
        normalized_inspector,
        perturbed,
        mode="lighting_normalized",
        label="Lighting-Normalized",
    )

    verdict_changed = baseline_out.is_anomaly != normalized_out.is_anomaly
    if verdict_changed:
        base_short = "REJECT" if baseline_out.is_anomaly else "PASS"
        norm_short = "REJECT" if normalized_out.is_anomaly else "PASS"
        comparison_summary = f"Outcome changed: {base_short} -> {norm_short}"
    elif baseline_out.is_anomaly:
        comparison_summary = "Both modes: REJECT"
    else:
        comparison_summary = "Both modes: PASS"

    return ComparisonOutcome(
        perturbation=perturbation.name,
        perturbed_image=perturbed,
        baseline=baseline_out,
        normalized=normalized_out,
        verdict_changed=verdict_changed,
        comparison_summary=comparison_summary,
    )


def _fmt_opt(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "N/A"


def build_condition_comparison_rows(
    baseline_metrics: dict[str, object],
    normalized_metrics: dict[str, object],
) -> list[dict[str, object]]:
    """Build side-by-side condition rows from baseline and normalized metrics reports."""
    base_by_cond = {
        str(c["condition"]): c for c in baseline_metrics.get("conditions", [])
    }
    norm_by_cond = {
        str(c["condition"]): c for c in normalized_metrics.get("conditions", [])
    }

    rows: list[dict[str, object]] = []
    for cond_name, base in base_by_cond.items():
        norm = norm_by_cond.get(cond_name)
        if norm is None:
            continue
        frr_delta = float(norm["false_reject_rate"]) - float(base["false_reject_rate"])
        tpr_delta = float(norm["true_positive_rate"]) - float(base["true_positive_rate"])
        rows.append(
            {
                "Condition": cond_name,
                "Base AUROC": f"{float(base['auroc']):.3f}",
                "Norm AUROC": f"{float(norm['auroc']):.3f}",
                "Base PixAUC": _fmt_opt(base.get("pixel_auroc")),
                "Norm PixAUC": _fmt_opt(norm.get("pixel_auroc")),
                "Base FRR": f"{float(base['false_reject_rate']):.3f}",
                "Norm FRR": f"{float(norm['false_reject_rate']):.3f}",
                "FRR Delta": f"{frr_delta:+.3f}",
                "Base TPR": f"{float(base['true_positive_rate']):.3f}",
                "Norm TPR": f"{float(norm['true_positive_rate']):.3f}",
                "TPR Delta": f"{tpr_delta:+.3f}",
            }
        )
    return rows
