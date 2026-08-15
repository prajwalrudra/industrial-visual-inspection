from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.train_patchcore import add_baseline_comparison, zero_false_positive_threshold


def test_zero_false_positive_threshold_excludes_highest_good_score() -> None:
    scores = np.array([0.10, 0.25, 0.40, 0.80])
    labels = np.array([0, 0, 1, 1])

    threshold = zero_false_positive_threshold(scores, labels)
    predictions = scores >= threshold

    assert predictions[labels == 0].sum() == 0
    assert predictions[labels == 1].sum() == 2


def test_baseline_comparison_uses_score_or_defect_area(tmp_path) -> None:
    baseline_path = tmp_path / "baseline.csv"
    pd.DataFrame(
        [
            {
                "image_path": "data/mvtec/bottle/test/broken/000.png",
                "anomaly_score": 0.10,
                "defect_area_pct": 2.0,
            },
            {
                "image_path": "data/mvtec/bottle/test/broken/001.png",
                "anomaly_score": 0.10,
                "defect_area_pct": 0.5,
            },
        ]
    ).to_csv(baseline_path, index=False)
    patchcore = pd.DataFrame(
        [
            {"path_key": "broken/000.png", "actual": 1, "predicted": 1},
            {"path_key": "broken/001.png", "actual": 1, "predicted": 1},
        ]
    )

    compared, summary = add_baseline_comparison(patchcore, baseline_path, 0.20, 1.5)

    assert compared["baseline_missed"].tolist() == [False, True]
    assert summary["baseline_missed_defects"] == 1
    assert summary["patchcore_recovered"] == 1
