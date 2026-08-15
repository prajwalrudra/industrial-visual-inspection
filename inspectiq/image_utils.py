from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageFilter


ImageInput = Image.Image | np.ndarray | str | Path | BinaryIO | BytesIO


def to_rgb_array(image: ImageInput, size: tuple[int, int]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.dtype != np.uint8:
            array = np.clip(array * (255 if array.max() <= 1 else 1), 0, 255).astype(np.uint8)
        pil_image = Image.fromarray(array[..., :3])
    elif isinstance(image, (str, Path)):
        pil_image = Image.open(image)
    else:
        pil_image = Image.open(image) if not isinstance(image, Image.Image) else image

    resized = pil_image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def to_gray_float(rgb: np.ndarray) -> np.ndarray:
    values = rgb.astype(np.float32) / 255.0
    return 0.2126 * values[..., 0] + 0.7152 * values[..., 1] + 0.0722 * values[..., 2]


def smooth_map(values: np.ndarray, radius: float = 3.0) -> np.ndarray:
    normalized = normalize_map(values)
    image = Image.fromarray((normalized * 255).astype(np.uint8))
    blurred = image.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def normalize_map(values: np.ndarray, upper_percentile: float = 99.5) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    low = float(np.min(array))
    high = float(np.percentile(array, upper_percentile))
    if high <= low + 1e-8:
        return np.zeros_like(array)
    return np.clip((array - low) / (high - low), 0.0, 1.0)


def heatmap_overlay(rgb: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    heat = np.clip(heatmap, 0.0, 1.0)[..., None]
    color = np.concatenate(
        [
            245.0 * np.ones_like(heat),
            185.0 * np.square(heat),
            35.0 * (1.0 - heat),
        ],
        axis=2,
    )
    alpha = 0.72 * np.power(heat, 1.4)
    overlay = rgb.astype(np.float32) * (1.0 - alpha) + color * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)
