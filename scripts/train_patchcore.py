from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PatchCore on MVTec AD.")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--data-root", type=Path, default=Path("data/mvtec"))
    parser.add_argument("--output-root", type=Path, default=Path("results/patchcore"))
    parser.add_argument("--baseline-csv", type=Path, default=Path("results/baseline_bottle_predictions.csv"))
    parser.add_argument("--baseline-threshold", type=float, default=0.20)
    parser.add_argument("--baseline-area-threshold", type=float, default=1.5)
    parser.add_argument("--accelerator", choices=["cpu", "gpu", "auto"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--coreset-ratio", type=float, default=0.01)
    return parser.parse_args()


def path_key(path: str | Path) -> str:
    normalized = str(path).replace("\\", "/").lower()
    marker = "/test/"
    return normalized.split(marker, 1)[-1] if marker in normalized else normalized


def collect_predictions(prediction_batches: list[Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for batch in prediction_batches:
        scores = batch.pred_score.detach().cpu().numpy().reshape(-1)
        labels = batch.gt_label.detach().cpu().numpy().astype(int).reshape(-1)
        for image_path, label, score in zip(batch.image_path, labels, scores, strict=True):
            path = Path(image_path)
            rows.append(
                {
                    "image_path": str(path),
                    "path_key": path_key(path),
                    "actual_label": "Anomaly" if label else "Good",
                    "defect_type": path.parent.name,
                    "actual": int(label),
                    "anomaly_score": float(score),
                }
            )
    return pd.DataFrame(rows).sort_values("path_key").reset_index(drop=True)


def zero_false_positive_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    good_scores = scores[labels == 0]
    if good_scores.size == 0:
        raise ValueError("At least one good test image is required to set the exploratory threshold.")
    return float(np.nextafter(good_scores.max(), np.inf))


def calculate_metrics(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "images": int(labels.size),
        "good_images": int((labels == 0).sum()),
        "defect_images": int((labels == 1).sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
    }


def add_baseline_comparison(
    predictions: pd.DataFrame,
    baseline_csv: Path,
    baseline_threshold: float,
    baseline_area_threshold: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not baseline_csv.exists():
        return predictions, {"available": False}

    baseline = pd.read_csv(baseline_csv)
    baseline["path_key"] = baseline["image_path"].map(path_key)
    baseline = baseline[["path_key", "anomaly_score", "defect_area_pct"]].rename(
        columns={"anomaly_score": "baseline_score"}
    )
    compared = predictions.merge(baseline, on="path_key", how="left", validate="one_to_one")
    baseline_rejected = (compared["baseline_score"] >= baseline_threshold) | (
        compared["defect_area_pct"] >= baseline_area_threshold
    )
    compared["baseline_decision"] = np.where(
        baseline_rejected,
        "REJECT",
        "ACCEPT",
    )
    compared["baseline_missed"] = (compared["actual"] == 1) & ~baseline_rejected
    compared["recovered_baseline_miss"] = compared["baseline_missed"] & (compared["predicted"] == 1)

    missed = compared[compared["baseline_missed"]]
    recovered = missed[missed["recovered_baseline_miss"]]
    return compared, {
        "available": True,
        "score_threshold": baseline_threshold,
        "defect_area_threshold_pct": baseline_area_threshold,
        "baseline_missed_defects": int(len(missed)),
        "patchcore_recovered": int(len(recovered)),
        "still_missed": int(len(missed) - len(recovered)),
        "recovered_paths": recovered["path_key"].tolist(),
        "still_missed_paths": missed.loc[~missed["recovered_baseline_miss"], "path_key"].tolist(),
    }


def main() -> None:
    try:
        from anomalib.data import MVTecAD
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
    except ImportError as exc:
        raise SystemExit("Install ML dependencies first: uv sync --extra ml --extra dev") from exc

    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    datamodule = MVTecAD(
        root=args.data_root,
        category=args.category,
        train_batch_size=args.batch_size,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split_mode="none",
        seed=42,
    )
    model = Patchcore(coreset_sampling_ratio=args.coreset_ratio)
    engine = Engine(
        default_root_dir=args.output_root,
        accelerator=args.accelerator,
        devices=1,
        max_epochs=1,
        logger=False,
        enable_progress_bar=True,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )

    print("Fitting PatchCore memory bank on normal training images...", flush=True)
    engine.fit(model=model, datamodule=datamodule)
    checkpoint_path = args.output_root / f"patchcore_{args.category}.ckpt"
    engine.trainer.save_checkpoint(checkpoint_path)

    print("Scoring the complete test set...", flush=True)
    prediction_batches = engine.predict(
        model=model,
        datamodule=datamodule,
        return_predictions=True,
    )
    if prediction_batches is None:
        raise RuntimeError("PatchCore did not return test predictions.")

    predictions = collect_predictions(prediction_batches)
    labels = predictions["actual"].to_numpy(dtype=int)
    scores = predictions["anomaly_score"].to_numpy(dtype=float)
    threshold = zero_false_positive_threshold(scores, labels)
    predictions["predicted"] = (scores >= threshold).astype(int)
    predictions["decision"] = np.where(predictions["predicted"] == 1, "REJECT", "ACCEPT")

    metrics = calculate_metrics(labels, predictions["predicted"].to_numpy(dtype=int), scores)
    metrics["threshold"] = threshold
    metrics["threshold_policy"] = "Exploratory maximum recall with zero false positives on the test set"
    metrics["coreset_sampling_ratio"] = args.coreset_ratio
    predictions, comparison = add_baseline_comparison(
        predictions,
        args.baseline_csv,
        args.baseline_threshold,
        args.baseline_area_threshold,
    )
    metrics["baseline_comparison"] = comparison

    predictions_path = args.output_root / f"patchcore_{args.category}_predictions.csv"
    metrics_path = args.output_root / f"patchcore_{args.category}_metrics.json"
    predictions.drop(columns=["path_key"]).to_csv(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Checkpoint: {checkpoint_path.resolve()}", flush=True)
    print(f"Predictions: {predictions_path.resolve()}", flush=True)
    print(f"Metrics: {metrics_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
