"""Streamlit interactive demo for MVTec AD visual defect inspection."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from PIL import Image
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from inspect_demo.compare import (
    build_condition_comparison_rows,
    build_multi_category_overview_rows,
    compare_inspectors_on_image,
    evaluate_single_mode,
    load_metrics_by_mode,
    load_or_fit_inspector_pair,
    resolve_category_artifact_paths,
)
from inspect_demo.dataset import discover_mvtec_categories, load_mvtec_category
from inspect_demo.perturbations import DEFAULT_PERTURBATIONS, apply_perturbation

DATA_ROOT = Path("data/mvtec_ad")
OUTPUT_DIR = Path("outputs")

INSPECTION_MODES = (
    "Side-by-Side Comparison",
    "Baseline",
    "Lighting-Normalized",
)


@st.cache_resource
def load_assets(data_root: Path, output_dir: Path, category: str):
    if not (data_root / category).exists():
        st.error(
            f"Missing MVTec AD dataset at `{data_root / category}`. "
            f"Download `{category}` first (see README.md)."
        )
        st.stop()
    train_fit, val_good, test_samples = load_mvtec_category(data_root, category)
    ckpt_paths, metrics_paths = resolve_category_artifact_paths(output_dir, category)
    baseline_inspector, normalized_inspector = load_or_fit_inspector_pair(
        train_paths=[s.path for s in train_fit],
        val_paths=[s.path for s in val_good],
        checkpoint_paths=ckpt_paths,
    )
    baseline_metrics, normalized_metrics = load_metrics_by_mode(metrics_paths, category=category)
    return (
        baseline_inspector,
        normalized_inspector,
        train_fit,
        val_good,
        test_samples,
        baseline_metrics,
        normalized_metrics,
    )


def _fmt_metric(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "N/A"


def _build_condition_rows(conditions: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "Condition": c["condition"],
            "AUROC": f"{c['auroc']:.3f}",
            "AP": f"{c['average_precision']:.3f}",
            "Pixel AUROC": _fmt_metric(c.get("pixel_auroc")),
            "Best IoU": _fmt_metric(c.get("best_pixel_iou")),
            "Thr IoU": _fmt_metric(c.get("thresholded_pixel_iou")),
            "False-Reject Rate (FRR)": (
                f"{c['false_reject_rate']:.3f} ({c['false_positives']}/{c['normal_count']})"
            ),
            "True-Positive Rate (TPR)": (
                f"{c['true_positive_rate']:.3f} (missed {c['missed_defects']}/{c['defect_count']})"
            ),
        }
        for c in conditions
    ]


def _build_defect_breakdown_rows(
    conditions: list[dict[str, object]],
    selected_condition: str | None = None,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for c in conditions:
        if selected_condition is not None and c["condition"] != selected_condition:
            continue
        for d in c.get("per_defect_type", []):
            rows.append(
                {
                    "Condition": c["condition"],
                    "Defect Type": d["defect_type"],
                    "Count": d["count"],
                    "AUROC": _fmt_metric(d.get("auroc")),
                    "AP": _fmt_metric(d.get("average_precision")),
                    "Pixel AUROC": _fmt_metric(d.get("pixel_auroc")),
                    "Best IoU": _fmt_metric(d.get("best_pixel_iou")),
                    "Thr IoU": _fmt_metric(d.get("thresholded_pixel_iou")),
                    "True-Positive Rate (TPR)": (
                        f"{d['true_positive_rate']:.3f} (missed {d['missed']}/{d['count']})"
                    ),
                    "Mean Score": f"{d['mean_score']:.3f}",
                    "Score Range": f"{d['min_score']:.3f} - {d['max_score']:.3f}",
                }
            )
    return rows


def _render_single_mode_details(outcome, truth: str, defect_type: str) -> None:
    st.metric(
        f"{outcome.label} Score",
        f"{outcome.score:.3f}",
        delta=f"Threshold: {outcome.threshold:.3f} ({outcome.threshold_ratio:.2f}x)",
    )
    st.write(f"**Model Decision:** `{outcome.verdict}`")
    st.write(f"**Ground Truth:** `{truth}` (`{defect_type}`)")


def _evaluate_command_hint(category: str, normalize_lighting: bool = False) -> str:
    if normalize_lighting:
        if category == "bottle":
            return (
                "PYTHONPATH=src python3 -m inspect_demo.evaluate "
                "--normalize-lighting --output-dir outputs/normalized"
            )
        return f"PYTHONPATH=src python3 -m inspect_demo.evaluate --category {category} --normalize-lighting"
    if category == "bottle":
        return "PYTHONPATH=src python3 -m inspect_demo.evaluate"
    return f"PYTHONPATH=src python3 -m inspect_demo.evaluate --category {category}"


def _render_detailed_metrics(metrics: dict[str, object], pert_name: str, key_prefix: str) -> None:
    st.dataframe(_build_condition_rows(metrics["conditions"]), width="stretch", hide_index=True)

    st.subheader("Per-Defect-Type Breakdown")
    scope = st.radio(
        "Breakdown scope",
        options=["Selected condition", "All conditions"],
        horizontal=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_breakdown_scope",
    )
    selected = pert_name if scope == "Selected condition" else None
    breakdown_rows = _build_defect_breakdown_rows(metrics["conditions"], selected_condition=selected)
    if breakdown_rows:
        st.dataframe(breakdown_rows, width="stretch", hide_index=True)
    else:
        st.info(
            "No per-defect-type breakdown found in `metrics.json`. "
            "Run `PYTHONPATH=src python3 -m inspect_demo.evaluate` to populate it."
        )

    with st.expander("Representative False Positives & Missed Defects"):
        for c in metrics["conditions"]:
            if c["representative_false_positives"] or c["representative_missed_defects"]:
                st.markdown(f"**{c['condition']}**")
                if c["representative_false_positives"]:
                    st.write(
                        "False Positives:",
                        [p["sample_id"] for p in c["representative_false_positives"]],
                    )
                if c["representative_missed_defects"]:
                    st.write(
                        "Missed Defects:",
                        [p["sample_id"] for p in c["representative_missed_defects"]],
                    )


def main() -> None:
    st.set_page_config(page_title="MVTec AD Visual Defect Inspection Demo", layout="wide")

    data_root = Path(os.environ.get("INSPECT_DATA_ROOT", str(DATA_ROOT)))
    output_dir = Path(os.environ.get("INSPECT_OUTPUT_DIR", str(OUTPUT_DIR)))
    categories = discover_mvtec_categories(data_root)
    if not categories:
        st.error(
            f"No MVTec AD categories found under `{data_root}`. "
            "Download one or more categories (e.g., `bottle`, `hazelnut`, `metal_nut`, `pill`) "
            "first (see README.md)."
        )
        st.stop()

    env_category = os.environ.get("INSPECT_CATEGORY")
    if env_category in categories:
        default_category = env_category
    elif "bottle" in categories:
        default_category = "bottle"
    else:
        default_category = categories[0]

    title_col, cat_col = st.columns([3.2, 1.0])
    with cat_col:
        category = st.selectbox(
            "MVTec AD Category",
            options=categories,
            index=categories.index(default_category),
            key="selected_category",
        )
    with title_col:
        st.title(f"MVTec AD Visual Defect Inspection Demo (`{category}`)")

    (
        baseline_inspector,
        normalized_inspector,
        train_fit,
        val_good,
        test_samples,
        baseline_metrics,
        normalized_metrics,
    ) = load_assets(data_root, output_dir, category)

    defect_types = sorted({s.defect_type for s in test_samples if s.label == 1})
    st.caption(
        f"PyTorch patch-wise Mahalanobis baseline vs. lighting-normalized mode on `{category}` "
        f"(`train_fit={len(train_fit)}`, `val_good={len(val_good)}`, `test={len(test_samples)}`, "
        f"defect types: {', '.join(defect_types) if defect_types else 'none'})."
    )

    good_samples = [s for s in test_samples if s.label == 0]
    defect_samples = [s for s in test_samples if s.label == 1]

    default_normal_idx = test_samples.index(good_samples[0]) if good_samples else 0
    default_defect_idx = test_samples.index(defect_samples[0]) if defect_samples else 0
    default_missed_idx = default_defect_idx
    ref_metrics = baseline_metrics or normalized_metrics
    if ref_metrics:
        orig_cond = next((c for c in ref_metrics["conditions"] if c["condition"] == "original"), None)
        if orig_cond and orig_cond["representative_missed_defects"]:
            missed_id = orig_cond["representative_missed_defects"][0]["sample_id"]
            for i, s in enumerate(test_samples):
                if s.sample_id == missed_id:
                    default_missed_idx = i
                    break

    if st.session_state.get("active_category") != category:
        st.session_state.active_category = category
        st.session_state.selected_idx = default_normal_idx
        st.session_state.selected_pert = "original"

    if "selected_idx" not in st.session_state or st.session_state.selected_idx >= len(test_samples):
        st.session_state.selected_idx = default_normal_idx
    if "selected_pert" not in st.session_state:
        st.session_state.selected_pert = "original"

    mode = st.radio(
        "Inspection Mode",
        options=list(INSPECTION_MODES),
        horizontal=True,
        key="inspection_mode",
    )

    st.subheader("Quick Inspection Presets")
    c1, c2, c3, c4, c5 = st.columns(5)
    if c1.button("1. Normal Image (Pass)", width="stretch"):
        st.session_state.selected_idx = default_normal_idx
        st.session_state.selected_pert = "original"
    if c2.button("2. Real Defect (Detected)", width="stretch"):
        st.session_state.selected_idx = default_defect_idx
        st.session_state.selected_pert = "original"
    if c3.button("3. Lighting Change (False Positive)", width="stretch"):
        st.session_state.selected_idx = default_normal_idx
        st.session_state.selected_pert = "lighting_bright"
    if c4.button("4. Missed Defect (Original)", width="stretch"):
        st.session_state.selected_idx = default_missed_idx
        st.session_state.selected_pert = "original"
    if c5.button("5. Dark Lighting (Norm Recovery)", width="stretch"):
        st.session_state.selected_idx = default_normal_idx
        st.session_state.selected_pert = "lighting_dark"

    st.divider()

    left, right = st.columns([1, 2.4])
    with left:
        sample_labels = [f"{s.defect_type} / {s.path.name}" for s in test_samples]
        idx = st.selectbox(
            "Test Image",
            range(len(test_samples)),
            index=st.session_state.selected_idx,
            format_func=lambda i: sample_labels[i],
        )
        st.session_state.selected_idx = idx

        pert_names = list(DEFAULT_PERTURBATIONS.keys())
        pert_name = st.selectbox(
            "Controlled Condition",
            pert_names,
            index=pert_names.index(st.session_state.selected_pert),
        )
        st.session_state.selected_pert = pert_name

        sample = test_samples[idx]
        pert_cfg = DEFAULT_PERTURBATIONS[pert_name]
        truth = "Defect" if sample.label == 1 else "Normal"

        with Image.open(sample.path) as raw_img:
            if mode == "Side-by-Side Comparison":
                comparison = compare_inspectors_on_image(
                    baseline_inspector, normalized_inspector, raw_img, pert_cfg
                )
                perturbed_img = comparison.perturbed_image
                single_outcome = None
            else:
                comparison = None
                perturbed_img = apply_perturbation(raw_img, pert_cfg)
                active_inspector = (
                    normalized_inspector if mode == "Lighting-Normalized" else baseline_inspector
                )
                single_outcome = evaluate_single_mode(
                    active_inspector,
                    perturbed_img,
                    mode="lighting_normalized" if mode == "Lighting-Normalized" else "baseline",
                    label=mode,
                )

        if comparison is not None:
            m1, m2 = st.columns(2)
            with m1:
                st.metric(
                    "Baseline",
                    f"{comparison.baseline.score:.3f}",
                    delta=(
                        f"Thr {comparison.baseline.threshold:.3f} "
                        f"({comparison.baseline.threshold_ratio:.2f}x)"
                    ),
                )
                st.write(f"`{comparison.baseline.verdict}`")
            with m2:
                st.metric(
                    "Normalized",
                    f"{comparison.normalized.score:.3f}",
                    delta=(
                        f"Thr {comparison.normalized.threshold:.3f} "
                        f"({comparison.normalized.threshold_ratio:.2f}x)"
                    ),
                )
                st.write(f"`{comparison.normalized.verdict}`")

            st.write(f"**Ground Truth:** `{truth}` (`{sample.defect_type}`)")
            if comparison.verdict_changed:
                if sample.label == 0 and not comparison.normalized.is_anomaly:
                    st.success(f"{comparison.comparison_summary} (false positive eliminated)")
                elif sample.label == 1 and comparison.normalized.is_anomaly:
                    st.success(f"{comparison.comparison_summary} (missed defect recovered)")
                else:
                    st.warning(comparison.comparison_summary)
            else:
                st.info(comparison.comparison_summary)
        elif single_outcome is not None:
            _render_single_mode_details(single_outcome, truth=truth, defect_type=sample.defect_type)

    with right:
        if comparison is not None:
            cols = st.columns(4 if sample.mask_path else 3)
            cols[0].image(perturbed_img, caption=f"Input ({pert_name})", width="stretch")
            cols[1].image(
                comparison.baseline.overlay,
                caption=(
                    f"Baseline: {comparison.baseline.score:.3f} / "
                    f"{comparison.baseline.threshold:.3f} -> {comparison.baseline.verdict}"
                ),
                width="stretch",
            )
            cols[2].image(
                comparison.normalized.overlay,
                caption=(
                    f"Lighting-Normalized: {comparison.normalized.score:.3f} / "
                    f"{comparison.normalized.threshold:.3f} -> {comparison.normalized.verdict}"
                ),
                width="stretch",
            )
            if sample.mask_path:
                with Image.open(sample.mask_path) as mask_img:
                    cols[3].image(mask_img, caption="Ground-Truth Mask", width="stretch")
        elif single_outcome is not None:
            cols = st.columns(3 if sample.mask_path else 2)
            cols[0].image(perturbed_img, caption=f"Input ({pert_name})", width="stretch")
            cols[1].image(
                single_outcome.overlay,
                caption=f"{single_outcome.label} Heatmap Overlay",
                width="stretch",
            )
            if sample.mask_path:
                with Image.open(sample.mask_path) as mask_img:
                    cols[2].image(mask_img, caption="Ground-Truth Mask", width="stretch")

    if baseline_metrics or normalized_metrics:
        st.divider()
        if baseline_metrics and normalized_metrics:
            st.subheader("Baseline vs. Lighting-Normalized Evaluation")
            st.dataframe(
                build_condition_comparison_rows(baseline_metrics, normalized_metrics),
                width="stretch",
                hide_index=True,
            )
            detail_mode = st.radio(
                "Detailed Metrics View",
                options=["Baseline", "Lighting-Normalized"],
                index=1 if mode == "Lighting-Normalized" else 0,
                horizontal=True,
            )
            selected_metrics = (
                normalized_metrics if detail_mode == "Lighting-Normalized" else baseline_metrics
            )
            _render_detailed_metrics(
                selected_metrics,
                pert_name=pert_name,
                key_prefix="norm" if detail_mode == "Lighting-Normalized" else "base",
            )
        else:
            only_metrics = baseline_metrics or normalized_metrics
            assert only_metrics is not None
            mode_label = (
                "Lighting-Normalized" if only_metrics.get("normalize_lighting") else "Baseline"
            )
            st.subheader(f"Measured Evaluation Across Conditions ({mode_label})")
            _render_detailed_metrics(only_metrics, pert_name=pert_name, key_prefix="single")
            if baseline_metrics is None:
                st.caption(
                    f"Tip: Run `{_evaluate_command_hint(category)}` to also load "
                    "Baseline aggregate metrics."
                )
            else:
                st.caption(
                    f"Tip: Run `{_evaluate_command_hint(category, normalize_lighting=True)}` "
                    "to also load Lighting-Normalized aggregate metrics."
                )
    else:
        st.divider()
        st.info(
            f"No precomputed aggregate metrics found for `{category}`. "
            f"Inspectors were fitted in memory; run `{_evaluate_command_hint(category)}` "
            "to save `metrics.json` and checkpoints."
        )

    overview_rows = build_multi_category_overview_rows(output_dir, categories)
    if len(overview_rows) > 1:
        st.divider()
        st.subheader("Multi-Category Overview (`original` condition)")
        st.dataframe(overview_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
