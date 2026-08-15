from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import numpy as np

from inspectiq.image_utils import heatmap_overlay, to_rgb_array
from inspectiq.quality import quality_score, severity_label
from inspectiq.types import InspectionResult


class PatchCoreAnomalyDetector:
    """Live CPU inference adapter for a locally exported Anomalib PatchCore model."""

    def __init__(
        self,
        model_path: str | Path,
        image_threshold: float,
        pixel_threshold: float,
        image_size: int = 256,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Exported PatchCore model not found: {model_path}")

        previous_trust = os.environ.get("TRUST_REMOTE_CODE")
        os.environ["TRUST_REMOTE_CODE"] = "1"
        try:
            from anomalib.deploy import TorchInferencer

            self.inferencer = TorchInferencer(model_path, device="cpu")
        finally:
            if previous_trust is None:
                os.environ.pop("TRUST_REMOTE_CODE", None)
            else:
                os.environ["TRUST_REMOTE_CODE"] = previous_trust

        self.image_threshold = float(image_threshold)
        self.pixel_threshold = float(pixel_threshold)
        self.image_size = image_size

    def predict(self, image: object, decision_threshold: float = 0.5) -> InspectionResult:
        started = perf_counter()
        prediction = self.inferencer.predict(image)
        raw_score = float(prediction.pred_score.detach().cpu().reshape(-1)[0])
        raw_map = prediction.anomaly_map.detach().cpu().numpy().squeeze().astype(np.float32)

        relative_score = raw_score / self.image_threshold
        logit = float(np.clip(5.0 * (relative_score - 1.0), -60.0, 60.0))
        anomaly_score = float(1.0 / (1.0 + np.exp(-logit)))
        mask = raw_map >= self.pixel_threshold
        defect_area_pct = float(mask.mean() * 100.0)
        heatmap = np.clip(raw_map / max(self.pixel_threshold * 2.0, 1e-6), 0.0, 1.0)
        rgb = to_rgb_array(image, (self.image_size, self.image_size))
        overlay = heatmap_overlay(rgb, heatmap)
        decision = "REJECT" if anomaly_score >= decision_threshold else "ACCEPT"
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
