"""MVTec AD dataset loading and deterministic train/val/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


@dataclass(frozen=True)
class Sample:
    """Single inspection image record."""

    path: Path
    label: int  # 0 = normal (good), 1 = defect
    defect_type: str
    split: Literal["train_fit", "val_good", "test"]
    mask_path: Path | None = None

    @property
    def sample_id(self) -> str:
        return f"{self.split}/{self.defect_type}/{self.path.name}"


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_mvtec_categories(data_root: Path) -> list[str]:
    """Return sorted MVTec AD category names present under ``data_root``."""
    if not data_root.exists() or not data_root.is_dir():
        return []
    categories: list[str] = []
    for entry in sorted(data_root.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        train_good_dir = entry / "train" / "good"
        test_dir = entry / "test"
        if not (train_good_dir.is_dir() and test_dir.is_dir()):
            continue
        has_train = bool(_list_images(train_good_dir))
        has_test = any(
            bool(_list_images(sub)) for sub in test_dir.iterdir() if sub.is_dir()
        )
        if has_train and has_test:
            categories.append(entry.name)
    return categories


def load_mvtec_category(
    data_root: Path,
    category: str = "bottle",
    val_fraction: float = 0.2,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Load train_fit, val_good, and test samples for one MVTec AD category.

    The threshold calibration split (`val_good`) is carved deterministically from
    `train/good` so the final `test/` set is never used for fitting or threshold selection.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    cat_dir = data_root / category
    train_good_dir = cat_dir / "train" / "good"
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"

    train_paths = _list_images(train_good_dir)
    if len(train_paths) < 5:
        raise FileNotFoundError(
            f"Expected MVTec AD training images in {train_good_dir}, found {len(train_paths)}"
        )

    # Deterministic strided split across sorted filenames so lighting/index order is balanced.
    val_count = max(1, int(round(len(train_paths) * val_fraction)))
    step = max(1, len(train_paths) // val_count)
    val_indices = set(range(0, len(train_paths), step)[:val_count])

    train_fit: list[Sample] = []
    val_good: list[Sample] = []
    for idx, path in enumerate(train_paths):
        split: Literal["train_fit", "val_good"] = "val_good" if idx in val_indices else "train_fit"
        sample = Sample(path=path, label=0, defect_type="good", split=split)
        if split == "val_good":
            val_good.append(sample)
        else:
            train_fit.append(sample)

    if not test_dir.exists():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    test_samples: list[Sample] = []
    for defect_dir in sorted(d for d in test_dir.iterdir() if d.is_dir()):
        defect_type = defect_dir.name
        is_defect = 0 if defect_type == "good" else 1
        for img_path in _list_images(defect_dir):
            mask_path: Path | None = None
            if is_defect:
                candidate = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                if candidate.exists():
                    mask_path = candidate
            test_samples.append(
                Sample(
                    path=img_path,
                    label=is_defect,
                    defect_type=defect_type,
                    split="test",
                    mask_path=mask_path,
                )
            )

    if not test_samples:
        raise FileNotFoundError(f"No test images found under {test_dir}")

    return train_fit, val_good, test_samples
