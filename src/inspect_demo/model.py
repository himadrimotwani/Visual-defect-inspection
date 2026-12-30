"""PyTorch patch-wise Mahalanobis and spatial-invariant k-NN defect detectors."""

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


class _BasePatchInspector:
    """Shared patch feature extraction, heatmap upsampling, and threshold calibration."""

    detector_name: str = "base"

    def __init__(
        self,
        image_size: int = 256,
        grid_size: int = 32,
        top_k_fraction: float = 0.02,
        normalize_lighting: bool = False,
    ) -> None:
        self.image_size = image_size
        self.grid_size = grid_size
        self.top_k_fraction = top_k_fraction
        self.normalize_lighting = normalize_lighting
        self.extractor = MultiScalePatchExtractor(
            grid_size=grid_size, normalize_lighting=normalize_lighting
        )
        self.extractor.eval()
        self.threshold: float | None = None

    def _compute_feature_map(self, tensors: torch.Tensor) -> torch.Tensor:
        """Compute spatial feature map of shape (B, D, G, G)."""
        return self.extractor(tensors)

    @torch.no_grad()
    def _extract_batch(self, tensors: torch.Tensor) -> torch.Tensor:
        feats = self._compute_feature_map(tensors)
        b, d, g1, g2 = feats.shape
        return feats.permute(0, 2, 3, 1).reshape(b, g1 * g2, d)  # (B, N, D)

    def _score_patches(self, feats: torch.Tensor) -> torch.Tensor:
        """Compute per-patch anomaly scores of shape (N,) from patch features (N, D)."""
        raise NotImplementedError

    def _score_from_patch_scores(self, patch_scores: torch.Tensor) -> InspectionResult:
        """Upsample patch scores to an image heatmap and compute top-k% image score."""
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

    @torch.no_grad()
    def score_image(
        self,
        image: Image.Image,
        perturbation: PerturbationConfig | None = None,
    ) -> InspectionResult:
        """Score a single PIL image and return its upsampled anomaly heatmap."""
        if perturbation is not None:
            image = apply_perturbation(image, perturbation)

        tensor = pil_to_tensor(image, self.image_size)
        feats = self._extract_batch(tensor).squeeze(0)  # (N, D)
        patch_scores = self._score_patches(feats)
        return self._score_from_patch_scores(patch_scores)

    def calibrate_threshold(
        self,
        val_paths: Iterable[Path],
        quantile: float = 0.95,
    ) -> float:
        """Select decision threshold from normal validation images only (no test leakage)."""
        scores: list[float] = []
        for path in val_paths:
            with Image.open(path) as img:
                scores.append(self.score_image(img).score)
        if not scores:
            raise ValueError("Validation set is empty.")
        self.threshold = float(np.quantile(scores, quantile))
        return self.threshold


class PatchMahalanobisInspector(_BasePatchInspector):
    """Baseline anomaly detector fitting per-patch Gaussians on normal training images."""

    detector_name = "mahalanobis"

    def __init__(
        self,
        image_size: int = 256,
        grid_size: int = 32,
        reg_eps: float = 1e-3,
        top_k_fraction: float = 0.02,
        normalize_lighting: bool = False,
    ) -> None:
        super().__init__(
            image_size=image_size,
            grid_size=grid_size,
            top_k_fraction=top_k_fraction,
            normalize_lighting=normalize_lighting,
        )
        self.reg_eps = reg_eps
        self.mean: torch.Tensor | None = None  # (G*G, D)
        self.inv_cov: torch.Tensor | None = None  # (G*G, D, D)

    def fit(self, image_paths: Iterable[Path], batch_size: int = 32) -> "PatchMahalanobisInspector":
        """Fit per-location Gaussian mean and regularized precision on normal images."""
        paths = list(image_paths)
        if len(paths) < 2:
            raise ValueError("Need at least 2 normal images to fit covariance.")

        all_feats: list[torch.Tensor] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            batch_tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    batch_tensors.append(pil_to_tensor(img, self.image_size))
            all_feats.append(self._extract_batch(torch.cat(batch_tensors, dim=0)))

        feats = torch.cat(all_feats, dim=0)  # (M, N, D)
        m, _n, d = feats.shape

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

    def _score_patches(self, feats: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Inspector must be fitted before scoring.")
        diff = feats - self.mean  # (N, D)
        dist_sq = torch.einsum("nd,nde,ne->n", diff, self.inv_cov, diff)
        return torch.sqrt(torch.clamp(dist_sq, min=0.0))

    def save(self, path: Path) -> None:
        """Persist fitted baseline state."""
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Cannot save unfitted inspector.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "detector": self.detector_name,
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
        detector = str(state.get("detector", "mahalanobis"))
        if detector != cls.detector_name:
            raise ValueError(f"Expected '{cls.detector_name}' checkpoint, found '{detector}'.")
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


def _greedy_coreset(candidates: torch.Tensor, target_size: int) -> torch.Tensor:
    """Select representative patch embeddings via greedy farthest-point sampling."""
    if candidates.shape[0] <= target_size:
        return candidates

    chosen_indices: list[int] = [0]
    min_sq_dists = ((candidates - candidates[0]) ** 2).sum(dim=1)
    for _ in range(target_size - 1):
        next_idx = int(torch.argmax(min_sq_dists).item())
        chosen_indices.append(next_idx)
        sq_dists = ((candidates - candidates[next_idx]) ** 2).sum(dim=1)
        min_sq_dists = torch.minimum(min_sq_dists, sq_dists)
    return candidates[chosen_indices]


class PatchKNNInspector(_BasePatchInspector):
    """Spatial-invariant PatchCore-lite k-NN memory bank detector for unaligned objects."""

    detector_name = "knn"

    def __init__(
        self,
        image_size: int = 256,
        grid_size: int = 32,
        max_memory_patches: int = 4096,
        n_neighbors: int = 3,
        coreset_candidate_limit: int = 25000,
        local_context: bool = True,
        reg_eps: float = 1e-3,
        seed: int = 42,
        top_k_fraction: float = 0.02,
        normalize_lighting: bool = False,
    ) -> None:
        if max_memory_patches < 1:
            raise ValueError("max_memory_patches must be >= 1.")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1.")
        super().__init__(
            image_size=image_size,
            grid_size=grid_size,
            top_k_fraction=top_k_fraction,
            normalize_lighting=normalize_lighting,
        )
        self.max_memory_patches = max_memory_patches
        self.n_neighbors = n_neighbors
        self.coreset_candidate_limit = coreset_candidate_limit
        self.local_context = local_context
        self.reg_eps = reg_eps
        self.seed = seed

        self.feature_mean: torch.Tensor | None = None  # (D,)
        self.whitening_matrix: torch.Tensor | None = None  # (D, D)
        self.memory_bank: torch.Tensor | None = None  # (K, D)

    def _compute_feature_map(self, tensors: torch.Tensor) -> torch.Tensor:
        base = self.extractor(tensors)
        if not self.local_context:
            return base
        # Concatenate 1x1, 3x3, and 5x5 local neighborhood averages (PatchCore-style context).
        ctx_3 = F.avg_pool2d(base, kernel_size=3, stride=1, padding=1)
        ctx_5 = F.avg_pool2d(base, kernel_size=5, stride=1, padding=2)
        return torch.cat([base, ctx_3, ctx_5], dim=1)

    def fit(self, image_paths: Iterable[Path], batch_size: int = 32) -> "PatchKNNInspector":
        """Build a whitened, coreset-subsampled memory bank of normal patch descriptors."""
        paths = list(image_paths)
        if not paths:
            raise ValueError("Need at least 1 normal image to fit memory bank.")

        all_feats: list[torch.Tensor] = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            batch_tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    batch_tensors.append(pil_to_tensor(img, self.image_size))
            batch_patches = self._extract_batch(torch.cat(batch_tensors, dim=0))
            all_feats.append(batch_patches.reshape(-1, batch_patches.shape[-1]))

        flat = torch.cat(all_feats, dim=0)  # (M*N, D)
        d = flat.shape[1]

        feature_mean = flat.mean(dim=0)
        centered = flat - feature_mean.unsqueeze(0)
        cov = (centered.T @ centered) / max(1, flat.shape[0] - 1)
        cov_reg = cov + self.reg_eps * torch.eye(d, dtype=torch.float32)
        evals, evecs = torch.linalg.eigh(cov_reg)
        whitening_matrix = evecs @ torch.diag(evals.clamp(min=1e-6).rsqrt()) @ evecs.T
        whitened = centered @ whitening_matrix

        if whitened.shape[0] > self.max_memory_patches:
            if whitened.shape[0] > self.coreset_candidate_limit:
                gen = torch.Generator().manual_seed(self.seed)
                perm = torch.randperm(whitened.shape[0], generator=gen)[: self.coreset_candidate_limit]
                candidates = whitened[perm]
            else:
                candidates = whitened
            memory_bank = _greedy_coreset(candidates, self.max_memory_patches)
        else:
            memory_bank = whitened

        self.feature_mean = feature_mean
        self.whitening_matrix = whitening_matrix
        self.memory_bank = memory_bank.contiguous()
        return self

    def _score_patches(self, feats: torch.Tensor) -> torch.Tensor:
        if self.feature_mean is None or self.whitening_matrix is None or self.memory_bank is None:
            raise RuntimeError("Inspector must be fitted before scoring.")
        whitened = (feats - self.feature_mean.unsqueeze(0)) @ self.whitening_matrix
        dists = torch.cdist(whitened, self.memory_bank, p=2)
        k_nn = min(self.n_neighbors, self.memory_bank.shape[0])
        nearest_dists, _ = torch.topk(dists, k=k_nn, dim=1, largest=False)
        return nearest_dists.mean(dim=1)

    def save(self, path: Path) -> None:
        """Persist fitted memory bank state."""
        if self.feature_mean is None or self.whitening_matrix is None or self.memory_bank is None:
            raise RuntimeError("Cannot save unfitted inspector.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "detector": self.detector_name,
                "image_size": self.image_size,
                "grid_size": self.grid_size,
                "max_memory_patches": self.max_memory_patches,
                "n_neighbors": self.n_neighbors,
                "coreset_candidate_limit": self.coreset_candidate_limit,
                "local_context": self.local_context,
                "reg_eps": self.reg_eps,
                "seed": self.seed,
                "top_k_fraction": self.top_k_fraction,
                "normalize_lighting": self.normalize_lighting,
                "feature_mean": self.feature_mean,
                "whitening_matrix": self.whitening_matrix,
                "memory_bank": self.memory_bank,
                "threshold": self.threshold,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "PatchKNNInspector":
        """Load fitted memory bank state."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        detector = str(state.get("detector", ""))
        if detector != cls.detector_name:
            raise ValueError(f"Expected '{cls.detector_name}' checkpoint, found '{detector}'.")
        obj = cls(
            image_size=int(state["image_size"]),
            grid_size=int(state["grid_size"]),
            max_memory_patches=int(state["max_memory_patches"]),
            n_neighbors=int(state["n_neighbors"]),
            coreset_candidate_limit=int(state["coreset_candidate_limit"]),
            local_context=bool(state.get("local_context", True)),
            reg_eps=float(state["reg_eps"]),
            seed=int(state.get("seed", 42)),
            top_k_fraction=float(state["top_k_fraction"]),
            normalize_lighting=bool(state.get("normalize_lighting", False)),
        )
        obj.feature_mean = state["feature_mean"]
        obj.whitening_matrix = state["whitening_matrix"]
        obj.memory_bank = state["memory_bank"]
        obj.threshold = state["threshold"]
        return obj


PatchInspector = PatchMahalanobisInspector | PatchKNNInspector


def load_inspector(path: Path) -> PatchInspector:
    """Load either a PatchMahalanobisInspector or PatchKNNInspector checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    detector = str(state.get("detector", "mahalanobis"))
    if detector == PatchMahalanobisInspector.detector_name:
        return PatchMahalanobisInspector.load(path)
    if detector == PatchKNNInspector.detector_name:
        return PatchKNNInspector.load(path)
    raise ValueError(f"Unsupported detector type in checkpoint {path}: '{detector}'")
