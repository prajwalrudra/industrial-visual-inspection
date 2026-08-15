from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InspectionResult:
    anomaly_score: float
    raw_score: float
    defect_area_pct: float
    quality_score: float
    decision: str
    severity: str
    latency_ms: float
    heatmap: np.ndarray
    mask: np.ndarray
    overlay: np.ndarray
