"""Heatmap colormapping and side-by-side inspection visualization helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _hot_colormap(norm: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] values to an RGB heatmap (black -> red -> yellow -> white)."""
    r = np.clip(norm * 2.5, 0.0, 1.0)
    g = np.clip((norm - 0.35) * 2.2, 0.0, 1.0)
    b = np.clip((norm - 0.72) * 3.5, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def render_heatmap_overlay(
    image: Image.Image,
    heatmap: np.ndarray,
    vmax: float | None = None,
    alpha: float = 0.55,
) -> Image.Image:
    """Overlay an anomaly heatmap onto an RGB image."""
    h, w = heatmap.shape
    base = image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    base_arr = np.asarray(base, dtype=np.float32)

    hi = float(vmax) if vmax is not None else float(np.max(heatmap))
    hi = max(hi, 1e-6)
    norm = np.clip(heatmap / hi, 0.0, 1.0)
    heat_rgb = _hot_colormap(norm).astype(np.float32)

    # Weight alpha by anomaly intensity so normal background remains clearly visible.
    local_alpha = alpha * np.clip(norm * 1.4, 0.15, 1.0)[..., None]
    blended = (1.0 - local_alpha) * base_arr + local_alpha * heat_rgb
    return Image.fromarray(np.clip(blended, 0.0, 255.0).astype(np.uint8), mode="RGB")
