from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class MVTecSample:
    image_path: Path
    label: int
    defect_type: str
    mask_path: Path | None = None


def training_images(category_root: str | Path) -> list[Path]:
    good_dir = Path(category_root) / "train" / "good"
    images = _images_in(good_dir)
    if not images:
        raise FileNotFoundError(f"No training images found in {good_dir}")
    return images


def test_samples(category_root: str | Path) -> list[MVTecSample]:
    root = Path(category_root)
    test_root = root / "test"
    if not test_root.exists():
        raise FileNotFoundError(f"MVTec test directory not found: {test_root}")

    samples: list[MVTecSample] = []
    for defect_dir in sorted(path for path in test_root.iterdir() if path.is_dir()):
        defect_type = defect_dir.name
        for image_path in _images_in(defect_dir):
            mask_path = None
            if defect_type != "good":
                candidate = root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
                mask_path = candidate if candidate.exists() else None
            samples.append(
                MVTecSample(
                    image_path=image_path,
                    label=0 if defect_type == "good" else 1,
                    defect_type=defect_type,
                    mask_path=mask_path,
                )
            )
    return samples


def _images_in(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
