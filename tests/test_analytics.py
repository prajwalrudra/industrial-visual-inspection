import pandas as pd

from inspectiq.analytics import classification_metrics, score_roc_auc


def test_classification_metrics() -> None:
    frame = pd.DataFrame(
        {
            "actual_label": ["Normal", "Normal", "Anomaly", "Anomaly"],
            "decision": ["ACCEPT", "REJECT", "REJECT", "REJECT"],
        }
    )
    metrics = classification_metrics(frame)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 1
    assert metrics["recall"] == 1.0


def test_roc_auc_for_perfect_ranking() -> None:
    assert score_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
