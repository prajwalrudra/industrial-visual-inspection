from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np

from inspectiq.image_utils import heatmap_overlay, smooth_map, to_gray_float, to_rgb_array
from inspectiq.quality import inspection_decision, quality_score, severity_label
from inspectiq.types import InspectionResult


class StatisticalAnomalyDetector:
    """Pixel-statistics baseline for aligned industrial inspection images."""

    def __init__(self, image_size: int = 256, pixel_z_threshold: float = 4.0) -> None:
        self.image_size = image_size
        self.pixel_z_threshold = pixel_z_threshold
        self.mean_map: np.ndarray | None = None
        self.std_map: np.ndarray | None = None
        self.raw_threshold: float | None = None

    @property
    def is_fitted(self) -> bool:
        return self.mean_map is not None and self.std_map is not None and self.raw_threshold is not None

    def fit(self, normal_images: Iterable[object]) -> "StatisticalAnomalyDetector":
        gray_images = [self._prepare(image) for image in normal_images]
        if len(gray_images) < 3:
            raise ValueError("At least three defect-free images are required to fit the baseline.")

        stack = np.stack(gray_images, axis=0)
        self.mean_map = np.mean(stack, axis=0).astype(np.float32)
        self.std_map = np.maximum(np.std(stack, axis=0), 0.025).astype(np.float32)

        leave_in_scores = [self._raw_score(self._z_map(image)) for image in gray_images]
        threshold = float(np.quantile(leave_in_scores, 0.995))
        self.raw_threshold = max(threshold * 1.35, 4.2)
        return self

    def predict(
        self,
        image: object,
        decision_threshold: float = 0.5,
        area_threshold_pct: float = 1.5,
    ) -> InspectionResult:
        self._check_fitted()
        started = perf_counter()
        rgb = to_rgb_array(image, (self.image_size, self.image_size))
        gray = to_gray_float(rgb)
        z_map = self._z_map(gray)
        raw_score = self._raw_score(z_map)
        relative_score = raw_score / float(self.raw_threshold)
        anomaly_score = float(1.0 / (1.0 + np.exp(-5.0 * (relative_score - 1.0))))

        mask = z_map >= self.pixel_z_threshold
        defect_area_pct = float(np.mean(mask) * 100.0)
        evidence = np.maximum(z_map - 1.5, 0.0)
        heatmap = smooth_map(evidence, radius=3.2)
        overlay = heatmap_overlay(rgb, heatmap)
        decision = inspection_decision(
            anomaly_score,
            defect_area_pct,
            decision_threshold=decision_threshold,
            area_threshold_pct=area_threshold_pct,
        )
        latency_ms = (perf_counter() - started) * 1000.0

        return InspectionResult(
            anomaly_score=round(anomaly_score, 4),
            raw_score=round(raw_score, 4),
            defect_area_pct=round(defect_area_pct, 3),
            quality_score=quality_score(anomaly_score, defect_area_pct),
            decision=decision,
            severity=severity_label(anomaly_score, defect_area_pct),
            latency_ms=round(latency_ms, 2),
            heatmap=heatmap,
            mask=mask,
            overlay=overlay,
        )

    def save(self, path: str | Path) -> Path:
        self._check_fitted()
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            mean_map=self.mean_map,
            std_map=self.std_map,
            raw_threshold=np.array([self.raw_threshold], dtype=np.float32),
            image_size=np.array([self.image_size], dtype=np.int32),
            pixel_z_threshold=np.array([self.pixel_z_threshold], dtype=np.float32),
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "StatisticalAnomalyDetector":
        payload = np.load(Path(path))
        detector = cls(
            image_size=int(payload["image_size"][0]),
            pixel_z_threshold=float(payload["pixel_z_threshold"][0]),
        )
        detector.mean_map = payload["mean_map"].astype(np.float32)
        detector.std_map = payload["std_map"].astype(np.float32)
        detector.raw_threshold = float(payload["raw_threshold"][0])
        return detector

    def _prepare(self, image: object) -> np.ndarray:
        rgb = to_rgb_array(image, (self.image_size, self.image_size))
        return to_gray_float(rgb)

    def _z_map(self, gray: np.ndarray) -> np.ndarray:
        if self.mean_map is None or self.std_map is None:
            raise RuntimeError("Normal reference has not been calculated.")
        return np.abs(gray - self.mean_map) / self.std_map

    @staticmethod
    def _raw_score(z_map: np.ndarray) -> float:
        return float(np.percentile(z_map, 99.7))

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Detector has not been fitted. Call fit() or load() first.")
