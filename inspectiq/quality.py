from __future__ import annotations


def quality_score(anomaly_score: float, defect_area_pct: float) -> float:
    """Convert model evidence into an interpretable 0-100 quality score."""
    score_penalty = 72.0 * _clip(anomaly_score, 0.0, 1.0)
    area_penalty = min(defect_area_pct, 20.0) * 1.4
    return round(_clip(100.0 - score_penalty - area_penalty, 0.0, 100.0), 1)


def inspection_decision(
    anomaly_score: float,
    defect_area_pct: float,
    decision_threshold: float = 0.5,
    area_threshold_pct: float = 1.5,
) -> str:
    reject = anomaly_score >= decision_threshold or defect_area_pct >= area_threshold_pct
    return "REJECT" if reject else "ACCEPT"


def severity_label(anomaly_score: float, defect_area_pct: float) -> str:
    evidence = max(anomaly_score, min(defect_area_pct / 8.0, 1.0))
    if evidence >= 0.78:
        return "High"
    if evidence >= 0.48:
        return "Medium"
    if evidence >= 0.25:
        return "Low"
    return "None"


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))
