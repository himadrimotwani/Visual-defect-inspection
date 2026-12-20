# Project Roadmap

Incremental improvements for the MVTec AD visual defect inspection project. Each daily run picks one uncompleted item (or proposes a new improvement once these are complete), implements it with unit tests, updates measured results in `README.md` if applicable, and pushes to `origin main`.

- [x] **Day 0**: PyTorch `PatchMahalanobisInspector` baseline on MVTec AD `bottle`, `val_good` threshold calibration, controlled blur/lighting perturbations, reproducible `evaluate.py`, and Streamlit demo (`app.py`).
- [x] **Day 1**: Add `normalize_lighting` mode to `PatchMahalanobisInspector` to reduce false-reject rate under brightness/contrast and uneven illumination shifts.
- [x] **Day 2**: Add pixel-level localization metrics (Pixel AUROC and best/thresholded IoU against MVTec AD `ground_truth/*_mask.png`) to `evaluate.py` and `metrics.json`.
- [x] **Day 3**: Add per-defect-type breakdown (`broken_large`, `broken_small`, `contamination`) to `evaluate.py` and display it in `app.py`.
- [x] **Day 4**: Add a side-by-side **Baseline vs. Lighting-Normalized** toggle/comparison view in `app.py`.
- [x] **Day 5**: Add a standalone CLI command (`python -m inspect_demo.predict`) for single-image or folder batch inspection with JSON/CSV export and heatmap saving.
- [ ] **Day 6**: Add a spatial-invariant PatchCore-lite k-NN memory bank detector (`PatchKNNInspector`) for unaligned categories and benchmark it against `PatchMahalanobisInspector`.
- [ ] **Day 7**: Extend `evaluate.py` and `app.py` to support selecting additional MVTec AD categories (e.g., `hazelnut`, `metal_nut`, `pill`).
