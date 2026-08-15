from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from inspectiq.demo_data import demo_batch_labels, generate_panel, inspection_hour, simulated_line_speed
from inspectiq.detector import StatisticalAnomalyDetector


def build_demo_batch(
    detector: StatisticalAnomalyDetector,
    count: int = 64,
    decision_threshold: float = 0.5,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, defect_type in enumerate(demo_batch_labels(count)):
        image = generate_panel(defect_type, seed=3000 + index)
        result = detector.predict(image, decision_threshold=decision_threshold)
        rows.append(
            {
                "inspection_id": f"IQ-{index + 1:04d}",
                "time": inspection_hour(index),
                "actual_type": defect_type,
                "actual_label": "Normal" if defect_type == "Normal" else "Anomaly",
                "decision": result.decision,
                "anomaly_score": result.anomaly_score,
                "defect_area_pct": result.defect_area_pct,
                "quality_score": result.quality_score,
                "severity": result.severity,
                "latency_ms": result.latency_ms,
                "line_speed": simulated_line_speed(index),
            }
        )
    return pd.DataFrame(rows)


def classification_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    actual_positive = frame["actual_label"].eq("Anomaly")
    predicted_positive = frame["decision"].eq("REJECT")
    tp = int((actual_positive & predicted_positive).sum())
    tn = int((~actual_positive & ~predicted_positive).sum())
    fp = int((~actual_positive & predicted_positive).sum())
    fn = int((actual_positive & ~predicted_positive).sum())

    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    specificity = _safe_ratio(tn, tn + fp)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    accuracy = _safe_ratio(tp + tn, tp + tn + fp + fn)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def score_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Dependency-free binary ROC-AUC using pairwise ranking."""
    positive = [score for label, score in zip(labels, scores, strict=True) if label == 1]
    negative = [score for label, score in zip(labels, scores, strict=True) if label == 0]
    if not positive or not negative:
        return 0.0
    wins = 0.0
    for pos_score in positive:
        for neg_score in negative:
            wins += 1.0 if pos_score > neg_score else 0.5 if pos_score == neg_score else 0.0
    return wins / (len(positive) * len(negative))


def add_roc_auc(metrics: dict[str, float | int], frame: pd.DataFrame) -> dict[str, float | int]:
    labels = frame["actual_label"].eq("Anomaly").astype(int).tolist()
    scores = frame["anomaly_score"].astype(float).tolist()
    return {**metrics, "roc_auc": score_roc_auc(labels, scores)}


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0
