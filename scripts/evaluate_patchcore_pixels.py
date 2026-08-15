from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from inspectiq.mvtec import test_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore pixel localization on MVTec AD masks.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/patchcore/weights/torch/patchcore_bottle.pt"),
    )
    parser.add_argument(
        "--category-root",
        type=Path,
        default=Path("data/mvtec/bottle"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("results/patchcore/pixel"),
    )
    return parser.parse_args()


def load_mask(mask_path: Path | None, size: tuple[int, int]) -> np.ndarray:
    if mask_path is None:
        return np.zeros(size, dtype=bool)
    mask = Image.open(mask_path).convert("L").resize((size[1], size[0]), Image.Resampling.NEAREST)
    return np.asarray(mask, dtype=np.uint8) > 0


def safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Exported PatchCore model not found: {args.model}")

    previous_trust = os.environ.get("TRUST_REMOTE_CODE")
    os.environ["TRUST_REMOTE_CODE"] = "1"
    try:
        from anomalib.data import ImageBatch
        from anomalib.deploy import TorchInferencer
        from anomalib.metrics import AUPRO, F1Max

        inferencer = TorchInferencer(args.model, device="cpu")
    finally:
        if previous_trust is None:
            os.environ.pop("TRUST_REMOTE_CODE", None)
        else:
            os.environ["TRUST_REMOTE_CODE"] = previous_trust

    pixel_aupro = AUPRO(fields=["anomaly_map", "gt_mask"])
    pixel_f1_max = F1Max(fields=["anomaly_map", "gt_mask"])

    maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    rows: list[dict[str, object]] = []
    started = perf_counter()

    samples = test_samples(args.category_root)
    for index, sample in enumerate(samples, start=1):
        prediction_started = perf_counter()
        prediction = inferencer.predict(sample.image_path)
        anomaly_map = prediction.anomaly_map.detach().cpu().float()
        if anomaly_map.ndim == 2:
            anomaly_map = anomaly_map.unsqueeze(0)
        height, width = anomaly_map.shape[-2:]
        ground_truth = load_mask(sample.mask_path, (height, width))
        ground_truth_tensor = torch.from_numpy(ground_truth).unsqueeze(0)
        metric_batch = ImageBatch(
            image=prediction.image.detach().cpu(),
            anomaly_map=anomaly_map,
            gt_mask=ground_truth_tensor,
        )
        pixel_aupro.update(metric_batch)
        pixel_f1_max.update(metric_batch)

        maps.append(anomaly_map.squeeze(0).numpy())
        masks.append(ground_truth)
        rows.append(
            {
                "image_path": str(sample.image_path),
                "defect_type": sample.defect_type,
                "actual_label": "Anomaly" if sample.label else "Good",
                "mask_pixels": int(ground_truth.sum()),
                "anomaly_score": float(prediction.pred_score.detach().cpu().reshape(-1)[0]),
                "latency_ms": round((perf_counter() - prediction_started) * 1000.0, 2),
            }
        )
        print(f"Scored {index:02d}/{len(samples)}: {sample.defect_type}/{sample.image_path.name}", flush=True)

    aupro = float(pixel_aupro.compute().detach().cpu())
    f1_max = float(pixel_f1_max.compute().detach().cpu())
    pixel_threshold = float(pixel_f1_max.threshold.detach().cpu())
    flattened_maps = np.concatenate([anomaly_map.reshape(-1) for anomaly_map in maps])
    flattened_masks = np.concatenate([ground_truth.reshape(-1) for ground_truth in masks]).astype(np.uint8)
    global_auroc = float(roc_auc_score(flattened_masks, flattened_maps))
    live_labels = np.array([1 if row["actual_label"] == "Anomaly" else 0 for row in rows], dtype=int)
    live_scores = np.array([float(row["anomaly_score"]) for row in rows], dtype=float)
    live_image_threshold = float(np.nextafter(live_scores[live_labels == 0].max(), np.inf))
    live_predictions = (live_scores >= live_image_threshold).astype(int)

    aggregate_tp = aggregate_tn = aggregate_fp = aggregate_fn = 0
    for row, anomaly_map, ground_truth in zip(rows, maps, masks, strict=True):
        predicted_mask = anomaly_map >= pixel_threshold
        tp = int(np.logical_and(predicted_mask, ground_truth).sum())
        tn = int(np.logical_and(~predicted_mask, ~ground_truth).sum())
        fp = int(np.logical_and(predicted_mask, ~ground_truth).sum())
        fn = int(np.logical_and(~predicted_mask, ground_truth).sum())
        aggregate_tp += tp
        aggregate_tn += tn
        aggregate_fp += fp
        aggregate_fn += fn
        row.update(
            {
                "pixel_iou": safe_ratio(tp, tp + fp + fn),
                "pixel_precision": safe_ratio(tp, tp + fp),
                "pixel_recall": safe_ratio(tp, tp + fn),
                "predicted_defect_area_pct": float(predicted_mask.mean() * 100.0),
            }
        )

    total_seconds = perf_counter() - started
    metrics = {
        "images": len(samples),
        "defect_masks": sum(sample.mask_path is not None for sample in samples),
        "map_height": int(maps[0].shape[0]),
        "map_width": int(maps[0].shape[1]),
        "pixel_auroc": global_auroc,
        "pixel_auroc_method": "Global ROC-AUC over all 5,439,488 pixel scores and binary mask labels",
        "pixel_aupro": aupro,
        "pixel_f1_max": f1_max,
        "pixel_threshold": pixel_threshold,
        "pixel_threshold_policy": "Exploratory maximum F1 on the test masks",
        "pixel_precision": safe_ratio(aggregate_tp, aggregate_tp + aggregate_fp),
        "pixel_recall": safe_ratio(aggregate_tp, aggregate_tp + aggregate_fn),
        "pixel_iou": safe_ratio(aggregate_tp, aggregate_tp + aggregate_fp + aggregate_fn),
        "true_positive_pixels": aggregate_tp,
        "true_negative_pixels": aggregate_tn,
        "false_positive_pixels": aggregate_fp,
        "false_negative_pixels": aggregate_fn,
        "total_inference_seconds": total_seconds,
        "mean_inference_ms": float(np.mean([float(row["latency_ms"]) for row in rows])),
        "live_image_threshold": live_image_threshold,
        "live_image_roc_auc": float(roc_auc_score(live_labels, live_scores)),
        "live_true_positive": int(np.logical_and(live_predictions == 1, live_labels == 1).sum()),
        "live_true_negative": int(np.logical_and(live_predictions == 0, live_labels == 0).sum()),
        "live_false_positive": int(np.logical_and(live_predictions == 1, live_labels == 0).sum()),
        "live_false_negative": int(np.logical_and(live_predictions == 0, live_labels == 1).sum()),
        "live_threshold_policy": "Exploratory zero-false-positive threshold for the exported inference artifact",
        "evaluation_note": (
            "Pixel AUROC and AUPRO are threshold-independent. Pixel F1, precision, recall, and IoU use a "
            "test-selected threshold and require independent validation before production use."
        ),
    }

    args.output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_root / "patchcore_bottle_pixel_metrics.json"
    predictions_path = args.output_root / "patchcore_bottle_pixel_predictions.csv"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(predictions_path, index=False)

    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Pixel metrics: {metrics_path.resolve()}", flush=True)
    print(f"Per-image localization results: {predictions_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
