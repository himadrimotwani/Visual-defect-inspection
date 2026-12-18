"""Streamlit interactive demo for MVTec AD visual defect inspection."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from inspect_demo.dataset import load_mvtec_category
from inspect_demo.model import PatchMahalanobisInspector
from inspect_demo.perturbations import DEFAULT_PERTURBATIONS, apply_perturbation
from inspect_demo.visualize import render_heatmap_overlay

DATA_ROOT = Path("data/mvtec_ad")
MODEL_PATH = Path("outputs/baseline.pt")
METRICS_PATH = Path("outputs/metrics.json")

st.set_page_config(page_title="MVTec AD Bottle Inspection Demo", layout="wide")


@st.cache_resource
def load_assets():
    if not MODEL_PATH.exists():
        st.error(
            f"Missing fitted baseline at `{MODEL_PATH}`. "
            "Run `PYTHONPATH=src python3 -m inspect_demo.evaluate` first."
        )
        st.stop()
    inspector = PatchMahalanobisInspector.load(MODEL_PATH)
    _, _, test_samples = load_mvtec_category(DATA_ROOT, "bottle")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else None
    return inspector, test_samples, metrics


def _fmt_metric(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "N/A"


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


def main() -> None:
    st.title("MVTec AD Visual Defect Inspection Demo (`bottle`)")
    st.caption(
        "PyTorch patch-wise Mahalanobis baseline fitted on normal training images, "
        "with threshold calibrated on held-out normal validation images."
    )

    inspector, test_samples, metrics = load_assets()
    threshold = float(inspector.threshold or 0.0)

    # Identify preset sample indices from metrics or dataset defaults
    good_samples = [s for s in test_samples if s.label == 0]
    defect_samples = [s for s in test_samples if s.label == 1]

    default_normal_idx = test_samples.index(good_samples[0]) if good_samples else 0
    default_defect_idx = test_samples.index(defect_samples[0]) if defect_samples else 0
    default_missed_idx = default_defect_idx
    if metrics:
        orig_cond = next((c for c in metrics["conditions"] if c["condition"] == "original"), None)
        if orig_cond and orig_cond["representative_missed_defects"]:
            missed_id = orig_cond["representative_missed_defects"][0]["sample_id"]
            for i, s in enumerate(test_samples):
                if s.sample_id == missed_id:
                    default_missed_idx = i
                    break

    if "selected_idx" not in st.session_state:
        st.session_state.selected_idx = default_normal_idx
    if "selected_pert" not in st.session_state:
        st.session_state.selected_pert = "original"

    st.subheader("Quick Inspection Presets")
    c1, c2, c3, c4 = st.columns(4)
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

    st.divider()

    left, right = st.columns([1, 2])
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

        with Image.open(sample.path) as raw_img:
            perturbed_img = apply_perturbation(raw_img, pert_cfg)
            result = inspector.score_image(perturbed_img)
            vmax = max(threshold * 2.0, float(result.heatmap.max()), 10.0)
            overlay = render_heatmap_overlay(perturbed_img, result.heatmap, vmax=vmax)

        verdict = "REJECT (Anomaly)" if result.is_anomaly else "PASS (Normal)"
        truth = "Defect" if sample.label == 1 else "Normal"
        st.metric("Anomaly Score", f"{result.score:.3f}", delta=f"Threshold: {threshold:.3f}")
        st.write(f"**Model Decision:** `{verdict}`")
        st.write(f"**Ground Truth:** `{truth}` (`{sample.defect_type}`)")

    with right:
        cols = st.columns(3 if sample.mask_path else 2)
        cols[0].image(perturbed_img, caption=f"Input ({pert_name})", width="stretch")
        cols[1].image(overlay, caption="Anomaly Heatmap Overlay", width="stretch")
        if sample.mask_path:
            with Image.open(sample.mask_path) as mask_img:
                cols[2].image(mask_img, caption="Ground-Truth Mask", width="stretch")

    if metrics:
        st.divider()
        st.subheader("Measured Evaluation Across Conditions")
        rows = []
        for c in metrics["conditions"]:
            rows.append(
                {
                    "Condition": c["condition"],
                    "AUROC": f"{c['auroc']:.3f}",
                    "AP": f"{c['average_precision']:.3f}",
                    "Pixel AUROC": _fmt_metric(c.get("pixel_auroc")),
                    "Best IoU": _fmt_metric(c.get("best_pixel_iou")),
                    "Thr IoU": _fmt_metric(c.get("thresholded_pixel_iou")),
                    "False-Reject Rate (FRR)": f"{c['false_reject_rate']:.3f} ({c['false_positives']}/{c['normal_count']})",
                    "True-Positive Rate (TPR)": f"{c['true_positive_rate']:.3f} (missed {c['missed_defects']}/{c['defect_count']})",
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)

        st.subheader("Per-Defect-Type Breakdown")
        scope = st.radio(
            "Breakdown scope",
            options=["Selected condition", "All conditions"],
            horizontal=True,
            label_visibility="collapsed",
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
                        st.write("False Positives:", [p["sample_id"] for p in c["representative_false_positives"]])
                    if c["representative_missed_defects"]:
                        st.write("Missed Defects:", [p["sample_id"] for p in c["representative_missed_defects"]])


if __name__ == "__main__":
    main()
