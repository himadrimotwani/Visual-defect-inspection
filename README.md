# MVTec AD Visual Defect Inspection Demo (`bottle`)

A lightweight, reproducible PyTorch baseline and interactive inspection demo for industrial visual defect detection on the **MVTec AD `bottle`** category.

## Problem

Industrial visual inspection systems are typically trained only on **normal (defect-free)** product images because defects are rare and diverse. A key operational risk is that a threshold calibrated on clean normal images can break when factory conditions drift—**blur** can hide small defects, while **lighting changes** can cause normal parts to be falsely rejected (spiking the false-reject rate).

This project:
1. Fits a PyTorch patch-wise Mahalanobis baseline (`PatchMahalanobisInspector`) on normal `bottle` training images (`train_fit`).
2. Calibrates the anomaly decision threshold on a held-out normal validation split (`val_good`, 95th percentile) **without touching the final test set**.
3. Scores test images, renders spatial anomaly heatmaps, and surfaces representative false positives and missed defects.
4. Compares image-level detection, pixel-level localization quality (Pixel AUROC, Best IoU, and Thresholded IoU against `ground_truth/*_mask.png`), and per-defect-type breakdowns across the original images and controlled blur and lighting perturbations.

## Quickstart

### 1. Environment

Requires Python 3.11+ with `torch`, `numpy`, `pillow`, `scikit-learn`, and `streamlit` (see `pyproject.toml`).

### 2. Download MVTec AD (`bottle`)

```bash
python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='foersben/mvtec-ad', repo_type='dataset', allow_patterns='bottle/**', local_dir='data/mvtec_ad')"
```

### 3. Run the Reproducible Evaluation

Fits the baseline on `train_fit` (167 normal images), calibrates the threshold on `val_good` (42 normal images), evaluates all 83 test images across 6 conditions, and writes `outputs/baseline.pt`, `outputs/metrics.json`, and `outputs/examples/*.png`:

```bash
PYTHONPATH=src python3 -m inspect_demo.evaluate
```

### 4. Launch the Interactive Demo

```bash
streamlit run app.py
```

The demo supports switching between **Side-by-Side Comparison**, **Baseline**, and **Lighting-Normalized** modes (auto-fitting a missing mode in memory from `train_fit` / `val_good` if only one checkpoint is saved on disk), and includes one-click presets to inspect:
- **Normal Image (Pass)** — `test/good/000.png` under `original`
- **Real Defect (Detected)** — `test/broken_large/000.png` under `original`
- **Lighting Change (False Positive)** — `test/good/000.png` under `lighting_bright`
- **Missed Defect (Original)** — `test/contamination/019.png` under `original`
- **Dark Lighting (Norm Recovery)** — `test/good/000.png` under `lighting_dark` (Baseline rejects vs. Lighting-Normalized passes)

To also show the side-by-side aggregate metrics comparison table inside the app, run the normalized evaluation into `outputs/normalized`:

```bash
PYTHONPATH=src python3 -m inspect_demo.evaluate --normalize-lighting --output-dir outputs/normalized
```

### 5. Run Standalone Single-Image or Batch Prediction (`predict`)

Inspect a single image or an entire folder using a saved checkpoint (`outputs/baseline.pt` by default), with optional JSON/CSV exports and heatmap overlay saving:

```bash
# Single image
PYTHONPATH=src python3 -m inspect_demo.predict data/mvtec_ad/bottle/test/broken_large/000.png --heatmap-dir outputs/heatmaps

# Recursive folder batch with JSON & CSV export
PYTHONPATH=src python3 -m inspect_demo.predict data/mvtec_ad/bottle/test --recursive --model outputs/baseline.pt --heatmap-dir outputs/heatmaps --json-out outputs/predictions.json --csv-out outputs/predictions.csv
```

### 6. Run Tests (Synthetic Unit/Integration Suite)

Unit and integration tests use deterministic synthetic images (separate from the measured MVTec AD results below):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Example Walkthrough

Using the calibrated threshold `4.606` (95th percentile of `val_good`, zero test-set leakage):
- **Normal bottle (`test/good/000.png`, `original`)**: scores `3.529` -> **PASS**.
- **Broken bottle (`test/broken_large/000.png`, `original`)**: scores `7.152` -> **REJECT**, with the heatmap highlighting the fractured region.
- **Same normal bottle under brighter lighting (`test/good/000.png`, `lighting_bright`)**: scores `9.643` -> **FALSE POSITIVE**, because global brightness and contrast shifts push normal patch statistics outside the training distribution.
- **Subtle contamination (`test/contamination/019.png`, `original`)**: scores `3.240` -> **MISSED DEFECT**, as the localized blemish is below the `4.606` threshold.

## Measured Results (MVTec AD `bottle`)

All numbers below are **measured** on `data/mvtec_ad/bottle` (`train_fit=167`, `val_good=42`, `test=83` [20 good, 63 defective]) at fixed threshold `4.6057`:

| Condition | AUROC | AP | Pixel AUROC | Best IoU | Thr IoU | False-Reject Rate (FRR) | True-Positive Rate (TPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 0.989 | 0.997 | 0.958 | 0.481 | 0.353 | 0.000 (0/20) | 0.921 (miss 5/63) |
| `blur_mild` (radius=2.0) | 0.988 | 0.996 | 0.957 | 0.482 | 0.346 | 0.000 (0/20) | 0.873 (miss 8/63) |
| `blur_strong` (radius=4.0) | 0.961 | 0.989 | 0.939 | 0.433 | 0.335 | 0.050 (1/20) | 0.857 (miss 9/63) |
| `lighting_bright` (1.40x, contrast 0.90) | 0.937 | 0.982 | 0.830 | 0.384 | 0.091 | 1.000 (20/20) | 1.000 (miss 0/63) |
| `lighting_dark` (0.60x, contrast 0.90) | 0.692 | 0.860 | 0.259 | 0.058 | 0.034 | 1.000 (20/20) | 1.000 (miss 0/63) |
| `lighting_uneven` (ramp ±0.45) | 0.724 | 0.919 | 0.659 | 0.092 | 0.077 | 1.000 (20/20) | 1.000 (miss 0/63) |

**Representative Failure Cases (from `outputs/metrics.json`):**
- **Missed defects (`original`)**: `test/contamination/019.png` (`3.240`), `test/broken_small/005.png` (`3.699`), `test/contamination/003.png` (`3.703`).
- **False positives (`blur_strong`)**: `test/good/019.png` (`4.762`).
- **False positives (`lighting_bright` / `lighting_dark` / `lighting_uneven`)**: all 20/20 `test/good` images exceed `4.6057` (`FRR = 1.000`).

### Per-Defect-Type Breakdown (`original` vs. `blur_strong`)

Measured per defect type against `test/good` (`20` normal images) at fixed threshold `4.6057`:

| Condition | Defect Type | Count | AUROC | AP | Pixel AUROC | Best IoU | Thr IoU | TPR (Recall) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | `broken_large` | 20 | 1.000 | 1.000 | 0.959 | 0.440 | 0.208 | 1.000 (miss 0/20) |
| `original` | `broken_small` | 22 | 0.991 | 0.992 | 0.968 | 0.385 | 0.372 | 0.864 (miss 3/22) |
| `original` | `contamination` | 21 | 0.976 | 0.983 | 0.954 | 0.593 | 0.536 | 0.905 (miss 2/21) |
| `blur_strong` | `broken_large` | 20 | 1.000 | 1.000 | 0.941 | 0.374 | 0.189 | 1.000 (miss 0/20) |
| `blur_strong` | `broken_small` | 22 | 0.941 | 0.962 | 0.954 | 0.351 | 0.339 | 0.818 (miss 4/22) |
| `blur_strong` | `contamination` | 21 | 0.945 | 0.959 | 0.935 | 0.550 | 0.520 | 0.762 (miss 5/21) |

`broken_large` achieves `1.000` recall even under `blur_strong`, whereas `broken_small` and `contamination` account for all missed defects under both `original` (`5/63`) and `blur_strong` (`9/63`). Full per-defect-type metrics for all 6 conditions are saved in `outputs/metrics.json` and displayed in `app.py`.

### Lighting-Normalized Mode (`--normalize-lighting`)

Measured on the same `bottle` splits (`threshold = 7.1256` from `val_good`) using local illumination division + per-image channel z-normalization (`PYTHONPATH=src python3 -m inspect_demo.evaluate --normalize-lighting`):

| Condition | AUROC | AP | Pixel AUROC | Best IoU | Thr IoU | False-Reject Rate (FRR) | True-Positive Rate (TPR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `original` | 0.994 | 0.998 | 0.965 | 0.494 | 0.345 | 0.000 | 0.984 |
| `blur_mild` | 0.991 | 0.998 | 0.966 | 0.494 | 0.341 | 0.000 | 0.968 |
| `blur_strong` | 0.985 | 0.996 | 0.952 | 0.444 | 0.334 | 0.000 | 0.968 |
| `lighting_bright` | 0.938 | 0.981 | 0.793 | 0.171 | 0.138 | 1.000 | 1.000 |
| `lighting_dark` | 0.990 | 0.997 | 0.951 | 0.447 | 0.302 | 0.000 | 0.937 |
| `lighting_uneven` | 0.997 | 0.999 | 0.933 | 0.374 | 0.339 | 0.150 | 1.000 |

Note: `lighting_bright` (1.40x) still triggers false rejects because the bright white background (`~240`) clips at `255`, altering highlight ratios nonlinearly; `lighting_dark` (`FRR 1.000 -> 0.000`) and `lighting_uneven` (`FRR 1.000 -> 0.150`) improve dramatically.

## Known Limitations

- **Lighting sensitivity**: Because the baseline models raw local RGB/edge statistics per spatial location without photometric normalization or domain-invariant pretrained features, global or uneven illumination changes immediately trigger false rejects.
- **Spatial alignment assumption**: Per-location Gaussian modeling assumes centered, consistently oriented objects (true for MVTec AD `bottle`, but brittle for unaligned parts).
- **Blur attenuation of small defects**: Downsampling to `256x256` and `32x32` patch grids smooths fine defects, and additional Gaussian blur increases missed defects from `5/63` to `9/63`.
- **Single-category scope**: Evaluated only on `bottle`; other MVTec AD categories with rotation or texture variation (e.g., `hazelnut`, `screw`) are not yet tested.
