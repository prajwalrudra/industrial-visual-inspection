from pathlib import Path

from inspectiq.demo_data import generate_panel, normal_training_images
from inspectiq.detector import StatisticalAnomalyDetector


def fitted_detector() -> StatisticalAnomalyDetector:
    return StatisticalAnomalyDetector(image_size=128).fit(normal_training_images(12))


def test_detector_separates_normal_and_scratch() -> None:
    detector = fitted_detector()
    normal = detector.predict(generate_panel("Normal", seed=500))
    scratch = detector.predict(generate_panel("Scratch", seed=501))
    assert scratch.anomaly_score > normal.anomaly_score
    assert scratch.defect_area_pct > normal.defect_area_pct


def test_detector_returns_localization_arrays() -> None:
    result = fitted_detector().predict(generate_panel("Crack", seed=600))
    assert result.heatmap.shape == (128, 128)
    assert result.mask.shape == (128, 128)
    assert result.overlay.shape == (128, 128, 3)


def test_model_round_trip(tmp_path: Path) -> None:
    detector = fitted_detector()
    path = detector.save(tmp_path / "baseline.npz")
    restored = StatisticalAnomalyDetector.load(path)
    before = detector.predict(generate_panel("Surface stain", seed=601))
    after = restored.predict(generate_panel("Surface stain", seed=601))
    assert before.anomaly_score == after.anomaly_score
    assert before.decision == after.decision
