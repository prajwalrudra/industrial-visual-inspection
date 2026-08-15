from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from inspectiq.analytics import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare quality decision thresholds on saved predictions.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/threshold_analysis.csv"))
    parser.add_argument("--area-threshold", type=float, default=1.5)
    return parser.parse_args()


def analyze_thresholds(frame: pd.DataFrame, area_threshold: float) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for threshold in [0.20, 0.25, 0.30, 0.35, 0.38, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]:
        candidate = frame.copy()
        rejected = (candidate["anomaly_score"] >= threshold) | (
            candidate["defect_area_pct"] >= area_threshold
        )
        candidate["decision"] = rejected.map({True: "REJECT", False: "ACCEPT"})
        metrics = classification_metrics(candidate)
        rows.append({"threshold": threshold, **metrics})
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    predictions = pd.read_csv(args.predictions)
    analysis = analyze_thresholds(predictions, args.area_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    analysis.to_csv(args.output, index=False)
    print(analysis.to_string(index=False))
    print(f"Threshold analysis saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
