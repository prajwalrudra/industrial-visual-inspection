import pandas as pd

from scripts.analyze_thresholds import analyze_thresholds


def test_lower_threshold_increases_or_preserves_recall() -> None:
    frame = pd.DataFrame(
        {
            "actual_label": ["Normal", "Normal", "Anomaly", "Anomaly"],
            "anomaly_score": [0.1, 0.3, 0.4, 0.8],
            "defect_area_pct": [0.0, 0.0, 0.0, 0.0],
        }
    )
    analysis = analyze_thresholds(frame, area_threshold=1.5).set_index("threshold")
    assert analysis.loc[0.2, "recall"] >= analysis.loc[0.5, "recall"]
