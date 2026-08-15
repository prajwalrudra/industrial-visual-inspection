from __future__ import annotations

import argparse
from pathlib import Path

from inspectiq.detector import StatisticalAnomalyDetector
from inspectiq.mvtec import training_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the aligned-image statistical anomaly baseline.")
    parser.add_argument("--category-root", type=Path, required=True, help="Path such as data/mvtec/bottle")
    parser.add_argument("--output", type=Path, default=Path("models/baseline_bottle.npz"))
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = training_images(args.category_root)
    detector = StatisticalAnomalyDetector(image_size=args.image_size).fit(images)
    output = detector.save(args.output)
    print(f"Trained on {len(images)} defect-free images")
    print(f"Calibration raw threshold: {detector.raw_threshold:.4f}")
    print(f"Saved model: {output.resolve()}")


if __name__ == "__main__":
    main()
