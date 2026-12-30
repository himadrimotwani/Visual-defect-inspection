"""Controlled image perturbations for robustness evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


@dataclass(frozen=True)
class PerturbationConfig:
    """Configuration for a controlled image perturbation."""

    name: str
    kind: str  # "none", "blur", "brightness", "uneven_lighting", "rotate"
    param: float = 0.0
    contrast: float = 1.0


DEFAULT_PERTURBATIONS: dict[str, PerturbationConfig] = {
    "original": PerturbationConfig(name="original", kind="none"),
    "blur_mild": PerturbationConfig(name="blur_mild", kind="blur", param=2.0),
    "blur_strong": PerturbationConfig(name="blur_strong", kind="blur", param=4.0),
    "lighting_bright": PerturbationConfig(
        name="lighting_bright", kind="brightness", param=1.40, contrast=0.90
    ),
    "lighting_dark": PerturbationConfig(
        name="lighting_dark", kind="brightness", param=0.60, contrast=0.90
    ),
    "lighting_uneven": PerturbationConfig(
        name="lighting_uneven", kind="uneven_lighting", param=0.45
    ),
}

UNALIGNED_PERTURBATIONS: dict[str, PerturbationConfig] = {
    "rotate_90": PerturbationConfig(name="rotate_90", kind="rotate", param=90.0),
    "rotate_180": PerturbationConfig(name="rotate_180", kind="rotate", param=180.0),
}


def apply_perturbation(image: Image.Image, config: PerturbationConfig) -> Image.Image:
    """Apply a deterministic perturbation to an RGB PIL image."""
    rgb = image.convert("RGB")
    if config.kind == "none":
        return rgb
    if config.kind == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=config.param))
    if config.kind == "brightness":
        out = ImageEnhance.Brightness(rgb).enhance(config.param)
        if config.contrast != 1.0:
            out = ImageEnhance.Contrast(out).enhance(config.contrast)
        return out
    if config.kind == "uneven_lighting":
        arr = np.asarray(rgb, dtype=np.float32)
        h, w, _ = arr.shape
        # Smooth left-to-right illumination ramp centered around 1.0.
        x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :, None]
        gain = 1.0 + config.param * x
        arr = np.clip(arr * gain, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if config.kind == "rotate":
        angle = float(config.param) % 360.0
        if np.isclose(angle, 90.0):
            return rgb.transpose(Image.Transpose.ROTATE_90)
        if np.isclose(angle, 180.0):
            return rgb.transpose(Image.Transpose.ROTATE_180)
        if np.isclose(angle, 270.0):
            return rgb.transpose(Image.Transpose.ROTATE_270)
        bg = rgb.getpixel((0, 0))
        return rgb.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=bg)
    raise ValueError(f"Unsupported perturbation kind: {config.kind}")
