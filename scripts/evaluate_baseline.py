from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from inspectiq.analytics import add_roc_auc, classification_metrics
from inspectiq.detector import StatisticalAnomalyDetector
from inspectiq.mvtec import test_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved baseline on an MVTec category.")
    parser.add_argument("--category-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/baseline_predictions.csv"))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = StatisticalAnomalyDetector.load(args.model)
    rows = []
    for sample in test_samples(args.category_root):
        result = detector.predict(sample.image_path, decision_threshold=args.threshold)
        rows.append(
            {
                "image_path": str(sample.image_path),
                "actual_label": "Anomaly" if sample.label else "Normal",
                "defect_type": sample.defect_type,
                "decision": result.decision,
                "anomaly_score": result.anomaly_score,
                "defect_area_pct": result.defect_area_pct,
                "quality_score": result.quality_score,
                "latency_ms": result.latency_ms,
            }
        )

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    metrics = add_roc_auc(classification_metrics(frame), frame)
    print(json.dumps(metrics, indent=2))
    print(f"Predictions saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
