from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from inspectiq.patchcore import PatchCoreAnomalyDetector
from scripts.evaluate_patchcore_pixels import safe_ratio


class FakeInferencer:
    def __init__(self, score: float, anomaly_map: np.ndarray) -> None:
        self.score = score
        self.anomaly_map = anomaly_map

    def predict(self, image):
        del image
        return SimpleNamespace(
            pred_score=torch.tensor([self.score]),
            anomaly_map=torch.from_numpy(self.anomaly_map).unsqueeze(0),
        )


def detector_with_fake_output(score: float, anomaly_map: np.ndarray) -> PatchCoreAnomalyDetector:
    detector = PatchCoreAnomalyDetector.__new__(PatchCoreAnomalyDetector)
    detector.inferencer = FakeInferencer(score, anomaly_map)
    detector.image_threshold = 10.0
    detector.pixel_threshold = 4.0
    detector.image_size = 4
    return detector


def test_live_patchcore_result_uses_image_and_pixel_thresholds() -> None:
    anomaly_map = np.array(
        [
            [0.0, 0.0, 5.0, 5.0],
            [0.0, 0.0, 5.0, 5.0],
            [0.0, 0.0, 5.0, 5.0],
            [0.0, 0.0, 5.0, 5.0],
        ],
        dtype=np.float32,
    )
    detector = detector_with_fake_output(score=20.0, anomaly_map=anomaly_map)

    result = detector.predict(Image.new("RGB", (4, 4), "white"), decision_threshold=0.5)

    assert result.decision == "REJECT"
    assert result.anomaly_score > 0.99
    assert result.defect_area_pct == 50.0
    assert result.mask.shape == (4, 4)
    assert result.overlay.shape == (4, 4, 3)


def test_safe_ratio_handles_empty_denominator() -> None:
    assert safe_ratio(0, 0) == 0.0
    assert safe_ratio(3, 4) == 0.75
