"""PyTorch patch-wise Mahalanobis baseline for visual defect inspection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from inspect_demo.perturbations import PerturbationConfig, apply_perturbation


def pil_to_tensor(image: Image.Image, image_size: int = 256) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 tensor of shape (1, 3, H, W) in [0, 1]."""
    resized = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


class MultiScalePatchExtractor(nn.Module):
    """Fixed PyTorch filter bank extracting color, texture, and edge descriptors."""

    def __init__(self, grid_size: int = 32, normalize_lighting: bool = False) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.normalize_lighting = normalize_lighting

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(-1, -2).contiguous()
        laplacian = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)
        self.register_buffer("laplacian", laplacian)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch feature tensor of shape (B, D, grid_size, grid_size)."""
        if self.normalize_lighting:
            # Factor out global brightness/contrast and smooth illumination gradients.
            local_bg = F.avg_pool2d(x, kernel_size=31, stride=1, padding=15)
            x = x / torch.clamp(local_bg, min=0.05)
            mean = x.mean(dim=(2, 3), keepdim=True)
            std = x.std(dim=(2, 3), keepdim=True)
            x = (x - mean) / torch.clamp(std, min=1e-4)

        # Local color mean and local standard deviation (5x5 window)
        mean_5 = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        sq_mean_5 = F.avg_pool2d(x * x, kernel_size=5, stride=1, padding=2)
        std_5 = torch.sqrt(torch.clamp(sq_mean_5 - mean_5 * mean_5, min=1e-6))

        # Grayscale edge & high-frequency texture responses
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        lap = torch.abs(F.conv2d(gray, self.laplacian, padding=1))

        # Fine (patch) and coarser (wider context) descriptors
        fine = torch.cat([mean_5, std_5, grad_mag, lap], dim=1)  # (B, 8, H, W)
        fine_grid = F.adaptive_avg_pool2d(fine, (self.grid_size, self.grid_size))

        coarse = F.avg_pool2d(x, kernel_size=15, stride=1, padding=7)
        coarse_grid = F.adaptive_avg_pool2d(coarse, (self.grid_size, self.grid_size))

        return torch.cat([fine_grid, coarse_grid], dim=1)  # (B, 11, G, G)


@dataclass
class InspectionResult:
    """Per-image inspection output."""

    score: float
    heatmap: np.ndarray  # (H, W) float32 anomaly map
    is_anomaly: bool | None = None


class PatchMahalanobisInspector:
    """Baseline anomaly detector fitting per-patch Gaussians on normal training images."""

    def __init__(
        self,
        image_size: int = 256,
        grid_size: int = 32,
        reg_eps: float = 1e-3,
        top_k_fraction: float = 0.02,
        normalize_lighting: bool = False,
    ) -> None:
        self.image_size = image_size
        self.grid_size = grid_size
        self.reg_eps = reg_eps
        self.top_k_fraction = top_k_fraction
        self.normalize_lighting = normalize_lighting
        self.extractor = MultiScalePatchExtractor(
            grid_size=grid_size, normalize_lighting=normalize_lighting
        )
        self.extractor.eval()

        self.mean: torch.Tensor | None = None  # (G*G, D)
        self.inv_cov: torch.Tensor | None = None  # (G*G, D, D)
        self.threshold: float | None = None

    @torch.no_grad()
    def _extract_batch(self, tensors: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(tensors)  # (B, D, G, G)
        b, d, g1, g2 = feats.shape
        return feats.permute(0, 2, 3, 1).reshape(b, g1 * g2, d)  # (B, N, D)

    def fit(self, image_paths: Iterable[Path], batch_size: int = 32) -> "PatchMahalanobisInspector":
        """Fit per-location Gaussian mean and regularized precision on normal images."""
        paths = list(image_paths)
        if len(paths) < 2:
            raise ValueError("Need at least 2 normal images to fit covariance.")

        all_feats: list[torch.Tensor] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            batch_tensors = torch.cat(
                [pil_to_tensor(Image.open(p), self.image_size) for p in batch_paths], dim=0
            )
            all_feats.append(self._extract_batch(batch_tensors))

        feats = torch.cat(all_feats, dim=0)  # (M, N, D)
        m, n, d = feats.shape

        mean = feats.mean(dim=0)  # (N, D)
        centered = feats - mean.unsqueeze(0)  # (M, N, D)
        # Per-location covariance: (N, D, D)
        cov = torch.einsum("mnd,mne->nde", centered, centered) / max(1, m - 1)
        eye = torch.eye(d, dtype=torch.float32).unsqueeze(0)
        cov_reg = cov + self.reg_eps * eye
        inv_cov = torch.linalg.inv(cov_reg)

        self.mean = mean
        self.inv_cov = inv_cov
        return self

    @torch.no_grad()
    def score_image(
        self,
        image: Image.Image,
        perturbation: PerturbationConfig | None = None,
    ) -> InspectionResult:
        """Score a single PIL image and return its upsampled anomaly heatmap."""
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Inspector must be fitted before scoring.")

        if perturbation is not None:
            image = apply_perturbation(image, perturbation)

        tensor = pil_to_tensor(image, self.image_size)
        feats = self._extract_batch(tensor).squeeze(0)  # (N, D)
        diff = feats - self.mean  # (N, D)
        # Mahalanobis distance per spatial patch
        dist_sq = torch.einsum("nd,nde,ne->n", diff, self.inv_cov, diff)
        patch_scores = torch.sqrt(torch.clamp(dist_sq, min=0.0))

        grid = patch_scores.view(1, 1, self.grid_size, self.grid_size)
        heatmap_t = F.interpolate(
            grid,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze()
        heatmap = heatmap_t.cpu().numpy().astype(np.float32)

        # Image-level score: mean of top-k% patch distances (robust to single-pixel noise).
        k = max(1, int(round(patch_scores.numel() * self.top_k_fraction)))
        top_vals, _ = torch.topk(patch_scores, k=k)
        score = float(top_vals.mean().item())

        is_anomaly = None if self.threshold is None else bool(score >= self.threshold)
        return InspectionResult(score=score, heatmap=heatmap, is_anomaly=is_anomaly)

    def calibrate_threshold(
        self,
        val_paths: Iterable[Path],
        quantile: float = 0.95,
    ) -> float:
        """Select decision threshold from normal validation images only (no test leakage)."""
        scores = [self.score_image(Image.open(p)).score for p in val_paths]
        if not scores:
            raise ValueError("Validation set is empty.")
        self.threshold = float(np.quantile(scores, quantile))
        return self.threshold

    def save(self, path: Path) -> None:
        """Persist fitted baseline state."""
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Cannot save unfitted inspector.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "image_size": self.image_size,
                "grid_size": self.grid_size,
                "reg_eps": self.reg_eps,
                "top_k_fraction": self.top_k_fraction,
                "normalize_lighting": self.normalize_lighting,
                "mean": self.mean,
                "inv_cov": self.inv_cov,
                "threshold": self.threshold,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "PatchMahalanobisInspector":
        """Load fitted baseline state."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(
            image_size=int(state["image_size"]),
            grid_size=int(state["grid_size"]),
            reg_eps=float(state["reg_eps"]),
            top_k_fraction=float(state["top_k_fraction"]),
            normalize_lighting=bool(state.get("normalize_lighting", False)),
        )
        obj.mean = state["mean"]
        obj.inv_cov = state["inv_cov"]
        obj.threshold = state["threshold"]
        return obj
