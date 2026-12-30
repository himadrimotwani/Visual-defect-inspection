"""Standalone CLI for single-image or batch folder visual defect inspection."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from inspect_demo.dataset import IMAGE_EXTENSIONS
from inspect_demo.model import load_inspector
from inspect_demo.perturbations import (
    DEFAULT_PERTURBATIONS,
    UNALIGNED_PERTURBATIONS,
    PerturbationConfig,
    apply_perturbation,
)
from inspect_demo.visualize import render_heatmap_overlay


@dataclass(frozen=True)
class InputImage:
    """Resolved input image path and relative path for output naming."""

    path: Path
    relative_path: Path


@dataclass(frozen=True)
class PredictionRecord:
    """Structured inspection result for one input image."""

    path: str
    relative_path: str
    perturbation: str
    score: float
    threshold: float | None
    is_anomaly: bool | None
    verdict: str
    heatmap_peak: float
    heatmap_path: str | None = None


def collect_input_images(
    inputs: Sequence[Path],
    recursive: bool = False,
) -> list[InputImage]:
    """Resolve file and directory inputs into a sorted, deduplicated list of images."""
    if not inputs:
        raise ValueError("At least one input file or directory is required.")

    collected: list[InputImage] = []
    seen: set[Path] = set()

    for raw_path in inputs:
        if not raw_path.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw_path}")

        if raw_path.is_file():
            resolved = raw_path.resolve()
            if resolved.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported image extension for {raw_path}. "
                    f"Supported: {sorted(IMAGE_EXTENSIONS)}"
                )
            if resolved not in seen:
                seen.add(resolved)
                collected.append(InputImage(path=raw_path, relative_path=Path(raw_path.name)))
            continue

        if raw_path.is_dir():
            candidates = raw_path.rglob("*") if recursive else raw_path.iterdir()
            dir_images = sorted(
                p for p in candidates if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in dir_images:
                resolved = img_path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    collected.append(
                        InputImage(path=img_path, relative_path=img_path.relative_to(raw_path))
                    )
            continue

        raise ValueError(f"Unsupported input path type: {raw_path}")

    if not collected:
        raise FileNotFoundError("No supported image files found in the provided input path(s).")

    return collected


def _unique_heatmap_path(
    heatmap_dir: Path,
    relative_path: Path,
    used_paths: set[Path],
) -> Path:
    """Build a collision-free PNG path inside ``heatmap_dir`` for an input image."""
    base_stem = relative_path.stem
    candidate = heatmap_dir / relative_path.parent / f"{base_stem}_heatmap.png"
    counter = 1
    while candidate in used_paths:
        candidate = heatmap_dir / relative_path.parent / f"{base_stem}_heatmap_{counter}.png"
        counter += 1
    used_paths.add(candidate)
    return candidate


def _verdict_label(is_anomaly: bool | None) -> str:
    if is_anomaly is True:
        return "REJECT"
    if is_anomaly is False:
        return "PASS"
    return "UNTHRESHOLDED"


def run_prediction(
    inputs: Sequence[Path],
    model_path: Path = Path("outputs/baseline.pt"),
    threshold: float | None = None,
    perturbation_name: str = "original",
    recursive: bool = False,
    heatmap_dir: Path | None = None,
    json_out: Path | None = None,
    csv_out: Path | None = None,
) -> dict[str, object]:
    """Run inspection on single or batch images and optionally export JSON, CSV, and heatmaps."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. "
            "Run `PYTHONPATH=src python3 -m inspect_demo.evaluate` first or pass --model."
        )
    all_perturbations = {**DEFAULT_PERTURBATIONS, **UNALIGNED_PERTURBATIONS}
    if perturbation_name not in all_perturbations:
        raise ValueError(
            f"Unknown perturbation '{perturbation_name}'. "
            f"Choose from: {sorted(all_perturbations)}"
        )

    inspector = load_inspector(model_path)
    effective_threshold = float(threshold) if threshold is not None else inspector.threshold
    perturbation: PerturbationConfig = all_perturbations[perturbation_name]
    image_items = collect_input_images(inputs, recursive=recursive)

    used_heatmap_paths: set[Path] = set()
    records: list[PredictionRecord] = []

    for item in image_items:
        with Image.open(item.path) as raw_img:
            perturbed = apply_perturbation(raw_img, perturbation)
            result = inspector.score_image(perturbed)

        is_anomaly = (
            None
            if effective_threshold is None
            else bool(result.score >= effective_threshold)
        )
        heatmap_peak = float(np.max(result.heatmap))
        saved_heatmap_path: str | None = None

        if heatmap_dir is not None:
            out_path = _unique_heatmap_path(heatmap_dir, item.relative_path, used_heatmap_paths)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vmax = max(
                (effective_threshold * 2.0 if effective_threshold is not None else 0.0),
                heatmap_peak,
                10.0,
            )
            overlay = render_heatmap_overlay(perturbed, result.heatmap, vmax=vmax)
            overlay.save(out_path)
            saved_heatmap_path = str(out_path)

        records.append(
            PredictionRecord(
                path=str(item.path),
                relative_path=str(item.relative_path),
                perturbation=perturbation_name,
                score=float(result.score),
                threshold=effective_threshold,
                is_anomaly=is_anomaly,
                verdict=_verdict_label(is_anomaly),
                heatmap_peak=heatmap_peak,
                heatmap_path=saved_heatmap_path,
            )
        )

    scores = [r.score for r in records]
    pass_count = sum(1 for r in records if r.is_anomaly is False)
    reject_count = sum(1 for r in records if r.is_anomaly is True)
    unthresholded_count = sum(1 for r in records if r.is_anomaly is None)

    report: dict[str, object] = {
        "model_path": str(model_path),
        "detector": inspector.detector_name,
        "normalize_lighting": inspector.normalize_lighting,
        "perturbation": perturbation_name,
        "threshold": effective_threshold,
        "summary": {
            "total": len(records),
            "pass_count": pass_count,
            "reject_count": reject_count,
            "unthresholded_count": unthresholded_count,
            "mean_score": float(np.mean(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
        },
        "predictions": [asdict(r) for r in records],
    }

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if csv_out is not None:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "path",
            "relative_path",
            "perturbation",
            "score",
            "threshold",
            "is_anomaly",
            "verdict",
            "heatmap_peak",
            "heatmap_path",
        ]
        with csv_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                writer.writerow(asdict(rec))

    return report


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``inspect_demo.predict``."""
    parser = argparse.ArgumentParser(
        prog="python -m inspect_demo.predict",
        description="Inspect a single image or folder of images using a fitted checkpoint.",
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="Image file(s) or folder(s) to inspect.",
    )
    parser.add_argument(
        "--input",
        dest="extra_inputs",
        action="append",
        type=Path,
        default=[],
        help="Additional image file or folder to inspect (can be repeated).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/baseline.pt"),
        help="Path to fitted inspector checkpoint (Mahalanobis or k-NN; default: outputs/baseline.pt).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional decision threshold override (defaults to threshold stored in checkpoint).",
    )
    parser.add_argument(
        "--perturbation",
        type=str,
        default="original",
        choices=sorted({**DEFAULT_PERTURBATIONS, **UNALIGNED_PERTURBATIONS}),
        help="Optional controlled perturbation to apply before scoring (default: original).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories when an input is a folder.",
    )
    parser.add_argument(
        "--heatmap-dir",
        type=Path,
        default=None,
        help="Directory to save rendered heatmap overlay PNGs.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON prediction report.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to write per-image CSV predictions.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout summary table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    all_inputs = [*args.inputs, *args.extra_inputs]
    if not all_inputs:
        parser.error("Provide at least one input image or folder (positional or --input).")

    report = run_prediction(
        inputs=all_inputs,
        model_path=args.model,
        threshold=args.threshold,
        perturbation_name=args.perturbation,
        recursive=args.recursive,
        heatmap_dir=args.heatmap_dir,
        json_out=args.json_out,
        csv_out=args.csv_out,
    )

    if not args.quiet:
        thr = report["threshold"]
        thr_str = f"{thr:.4f}" if isinstance(thr, float) else "None"
        summary = report["summary"]
        print(
            f"Model: {report['model_path']} | "
            f"detector={report['detector']} | "
            f"normalize_lighting={report['normalize_lighting']} | "
            f"perturbation={report['perturbation']} | "
            f"threshold={thr_str}"
        )
        print("-" * 88)
        print(f"{'Verdict':14s} | {'Score':>8s} | {'Peak':>8s} | {'Image'}")
        print("-" * 88)
        preds = report["predictions"]
        use_full_path = len({p["relative_path"] for p in preds}) < len(preds)
        for pred in preds:
            label_path = pred["path"] if use_full_path else pred["relative_path"]
            print(
                f"{pred['verdict']:14s} | {pred['score']:8.4f} | "
                f"{pred['heatmap_peak']:8.4f} | {label_path}"
            )
        print("-" * 88)
        print(
            f"Total: {summary['total']} | "
            f"PASS: {summary['pass_count']} | "
            f"REJECT: {summary['reject_count']} | "
            f"Mean score: {summary['mean_score']:.4f} "
            f"(min={summary['min_score']:.4f}, max={summary['max_score']:.4f})"
        )
        if args.heatmap_dir is not None:
            print(f"Heatmaps saved to: {args.heatmap_dir}")
        if args.json_out is not None:
            print(f"JSON report written to: {args.json_out}")
        if args.csv_out is not None:
            print(f"CSV report written to: {args.csv_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
