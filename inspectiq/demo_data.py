from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


DEFECT_TYPES = ("Normal", "Scratch", "Crack", "Surface stain")


def generate_panel(kind: str = "Normal", seed: int = 7, size: int = 320) -> Image.Image:
    """Generate aligned industrial panels for the transparent demo baseline."""
    if kind not in DEFECT_TYPES:
        raise ValueError(f"Unknown sample kind: {kind}")

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    texture = 0.54 + 0.025 * np.sin(xx / 7.0) + 0.018 * np.cos(yy / 11.0)
    texture += 0.018 * rng.normal(size=(size, size))
    vignette = 1.0 - 0.08 * ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size**2)
    base = np.clip(texture * vignette, 0.25, 0.82)
    rgb = np.stack([base * 0.93, base * 0.98, base], axis=2)
    image = Image.fromarray((rgb * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.45))
    draw = ImageDraw.Draw(image, "RGBA")

    margin = int(size * 0.075)
    draw.rounded_rectangle(
        (margin, margin, size - margin, size - margin),
        radius=8,
        outline=(32, 48, 49, 210),
        width=3,
    )
    for x, y in ((52, 52), (size - 52, 52), (52, size - 52), (size - 52, size - 52)):
        radius = 9
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(52, 66, 68, 255))
        draw.line((x - 5, y, x + 5, y), fill=(155, 166, 165, 230), width=2)

    if kind == "Scratch":
        offset = int(rng.integers(-16, 17))
        draw.line((82, 235 + offset, 246, 93 + offset), fill=(244, 231, 191, 245), width=5)
        draw.line((82, 239 + offset, 246, 97 + offset), fill=(35, 40, 40, 180), width=2)
    elif kind == "Crack":
        center = size // 2
        points = [(center - 58, 90), (center - 35, 128), (center - 44, 160), (center - 5, 188), (center + 20, 238)]
        draw.line(points, fill=(28, 31, 32, 255), width=6, joint="curve")
        draw.line(points, fill=(115, 121, 118, 150), width=2, joint="curve")
    elif kind == "Surface stain":
        cx, cy = int(size * 0.62), int(size * 0.48)
        stain = Image.new("RGBA", image.size, (0, 0, 0, 0))
        stain_draw = ImageDraw.Draw(stain, "RGBA")
        stain_draw.ellipse((cx - 45, cy - 29, cx + 45, cy + 29), fill=(117, 72, 38, 165))
        stain = stain.filter(ImageFilter.GaussianBlur(11))
        image = Image.alpha_composite(image.convert("RGBA"), stain).convert("RGB")

    return image


def normal_training_images(count: int = 28) -> list[Image.Image]:
    return [generate_panel("Normal", seed=1000 + index) for index in range(count)]


def demo_batch_labels(count: int = 64, seed: int = 2026) -> list[str]:
    rng = np.random.default_rng(seed)
    options = np.array(DEFECT_TYPES)
    probabilities = np.array([0.73, 0.11, 0.07, 0.09])
    return rng.choice(options, size=count, p=probabilities).tolist()


def inspection_hour(index: int) -> str:
    hour = 8 + (index // 8)
    minute = (index % 8) * 7
    return f"{hour:02d}:{minute:02d}"


def simulated_line_speed(index: int) -> float:
    return round(37.0 + 2.8 * math.sin(index / 6.0), 1)
