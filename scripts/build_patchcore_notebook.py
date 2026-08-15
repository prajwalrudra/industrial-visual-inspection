from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf
from nbclient import NotebookClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "notebooks" / "02_patchcore_bottle_evaluation.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source: str):
    return nbf.v4.new_code_cell(dedent(source).strip())


def build_notebook():
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    notebook["cells"] = [
        markdown(
            """
            # PatchCore Bottle Defect Evaluation

            This executed notebook evaluates the deep anomaly-detection stage of **InspectIQ** on MVTec AD Bottle.
            PatchCore is trained only on 209 defect-free images and evaluated on 83 test images containing 20 good
            products and 63 defects.

            The objective is specific: improve the statistical baseline's 16 missed defects while preserving zero
            false rejects at the exploratory operating point.
            """
        ),
        markdown(
            """
            ## Method

            - Backbone: pretrained Wide ResNet-50-2
            - Features: local embeddings from `layer2` and `layer3`
            - Memory bank: 1% greedy coreset, 2,139 representative normal patches
            - Training labels: normal images only; defect labels are not used for fitting
            - Comparison policy: baseline score >= 0.20 or defect area >= 1.5%
            - PatchCore threshold: highest-recall test operating point with zero false positives
            - Localization metrics: global pixel AUROC and Anomalib AUPRO over 63 defect masks
            - Live serving: locally exported Anomalib model with an artifact-specific image threshold

            The operating thresholds are exploratory test analysis, not independent production calibration.
            """
        ),
        code(
            """
            import json
            from pathlib import Path

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            from PIL import Image
            from sklearn.metrics import ConfusionMatrixDisplay, auc, confusion_matrix, roc_curve

            PROJECT_ROOT = Path.cwd()
            if not (PROJECT_ROOT / "results").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent

            baseline = pd.read_csv(PROJECT_ROOT / "results" / "baseline_bottle_predictions.csv")
            patchcore = pd.read_csv(PROJECT_ROOT / "results" / "patchcore" / "patchcore_bottle_predictions.csv")
            metrics = json.loads(
                (PROJECT_ROOT / "results" / "patchcore" / "patchcore_bottle_metrics.json").read_text(encoding="utf-8")
            )
            pixel_metrics = json.loads(
                (PROJECT_ROOT / "results" / "patchcore" / "pixel" / "patchcore_bottle_pixel_metrics.json").read_text(
                    encoding="utf-8"
                )
            )

            print(f"Baseline rows: {len(baseline)}")
            print(f"PatchCore rows: {len(patchcore)}")
            print(f"PatchCore checkpoint: {(PROJECT_ROOT / 'results' / 'patchcore' / 'patchcore_bottle.ckpt').exists()}")
            """
        ),
        markdown("## Measured Result"),
        code(
            """
            comparison = pd.DataFrame(
                [
                    {
                        "Model": "Statistical baseline",
                        "ROC-AUC": 0.9492,
                        "Accuracy": 0.8072,
                        "Precision": 1.0,
                        "Recall": 0.7460,
                        "F1": 0.8545,
                        "False positives": 0,
                        "False negatives": 16,
                    },
                    {
                        "Model": "PatchCore (1% coreset)",
                        "ROC-AUC": metrics["roc_auc"],
                        "Accuracy": metrics["accuracy"],
                        "Precision": metrics["precision"],
                        "Recall": metrics["recall"],
                        "F1": metrics["f1"],
                        "False positives": metrics["false_positive"],
                        "False negatives": metrics["false_negative"],
                    },
                ]
            )
            comparison.style.format(
                {"ROC-AUC": "{:.3f}", "Accuracy": "{:.1%}", "Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}"}
            )
            """
        ),
        markdown("## ROC Analysis"),
        code(
            """
            baseline_y = baseline["actual_label"].eq("Anomaly").astype(int).to_numpy()
            patchcore_y = patchcore["actual"].astype(int).to_numpy()

            baseline_fpr, baseline_tpr, _ = roc_curve(baseline_y, baseline["anomaly_score"])
            patchcore_fpr, patchcore_tpr, _ = roc_curve(patchcore_y, patchcore["anomaly_score"])

            fig, ax = plt.subplots(figsize=(7.5, 5.2))
            ax.plot(baseline_fpr, baseline_tpr, linewidth=2.2, label=f"Baseline AUC = {auc(baseline_fpr, baseline_tpr):.3f}")
            ax.plot(patchcore_fpr, patchcore_tpr, linewidth=2.2, label=f"PatchCore AUC = {auc(patchcore_fpr, patchcore_tpr):.3f}")
            ax.plot([0, 1], [0, 1], linestyle="--", color="#7a8584", label="Random ranking")
            ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Image-level ROC comparison")
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right")
            plt.show()
            """
        ),
        markdown("## Confusion Matrices"),
        code(
            """
            baseline_rejected = (baseline["anomaly_score"] >= 0.20) | (baseline["defect_area_pct"] >= 1.5)
            patchcore_pred = patchcore["predicted"].astype(int).to_numpy()

            fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
            ConfusionMatrixDisplay(
                confusion_matrix(baseline_y, baseline_rejected.astype(int), labels=[0, 1]),
                display_labels=["Good", "Defect"],
            ).plot(ax=axes[0], colorbar=False, cmap="Blues")
            axes[0].set_title("Statistical baseline")
            ConfusionMatrixDisplay(
                confusion_matrix(patchcore_y, patchcore_pred, labels=[0, 1]),
                display_labels=["Good", "Defect"],
            ).plot(ax=axes[1], colorbar=False, cmap="Greens")
            axes[1].set_title("PatchCore")
            plt.tight_layout()
            plt.show()
            """
        ),
        markdown("## Score Separation"),
        code(
            """
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for label, color in [("Good", "#137b73"), ("Anomaly", "#d8931a")]:
                values = patchcore.loc[patchcore["actual_label"].eq(label), "anomaly_score"]
                ax.hist(values, bins=16, alpha=0.7, label=label, color=color)
            ax.axvline(metrics["threshold"], color="#b42318", linestyle="--", label="Exploratory threshold")
            ax.set(xlabel="PatchCore anomaly score", ylabel="Images", title="PatchCore score separation")
            ax.legend()
            plt.show()

            patchcore.groupby("actual_label")["anomaly_score"].agg(["min", "median", "max"]).round(3)
            """
        ),
        markdown("## Baseline Misses Recovered by PatchCore"),
        code(
            """
            recovered = patchcore.loc[
                patchcore["recovered_baseline_miss"],
                ["defect_type", "image_path", "baseline_score", "defect_area_pct", "anomaly_score", "decision"],
            ].copy()
            recovered["image"] = recovered["image_path"].map(lambda value: Path(value).name)
            recovered = recovered.drop(columns="image_path").sort_values(["defect_type", "image"])

            print(f"Recovered: {len(recovered)} of {metrics['baseline_comparison']['baseline_missed_defects']}")
            recovered
            """
        ),
        code(
            """
            recovery_by_type = recovered.groupby("defect_type").size().sort_values()
            ax = recovery_by_type.plot.barh(figsize=(7.2, 3.6), color=["#4a6473", "#137b73", "#d8931a"])
            ax.set(xlabel="Recovered images", ylabel="Defect type", title="Recovered baseline misses by defect type")
            ax.grid(axis="x", alpha=0.25)
            plt.show()
            """
        ),
        markdown("## Pixel-Level Localization Evaluation"),
        code(
            """
            localization_summary = pd.DataFrame(
                [
                    ("Pixel AUROC", pixel_metrics["pixel_auroc"]),
                    ("AUPRO", pixel_metrics["pixel_aupro"]),
                    ("Exploratory pixel F1", pixel_metrics["pixel_f1_max"]),
                    ("Exploratory pixel precision", pixel_metrics["pixel_precision"]),
                    ("Exploratory pixel recall", pixel_metrics["pixel_recall"]),
                    ("Exploratory pixel IoU", pixel_metrics["pixel_iou"]),
                ],
                columns=["Metric", "Value"],
            )
            print(f"Evaluated masks: {pixel_metrics['defect_masks']}")
            print(f"Anomaly-map resolution: {pixel_metrics['map_width']} x {pixel_metrics['map_height']}")
            localization_summary.style.format({"Value": "{:.3f}"})
            """
        ),
        markdown("## Live PatchCore Localization Example"),
        code(
            """
            from inspectiq.patchcore import PatchCoreAnomalyDetector

            live_detector = PatchCoreAnomalyDetector(
                model_path=PROJECT_ROOT / "models" / "patchcore" / "weights" / "torch" / "patchcore_bottle.pt",
                image_threshold=pixel_metrics["live_image_threshold"],
                pixel_threshold=pixel_metrics["pixel_threshold"],
            )
            sample_path = PROJECT_ROOT / "data" / "mvtec" / "bottle" / "test" / "broken_small" / "005.png"
            mask_path = PROJECT_ROOT / "data" / "mvtec" / "bottle" / "ground_truth" / "broken_small" / "005_mask.png"
            sample_image = Image.open(sample_path).convert("RGB")
            ground_truth_mask = Image.open(mask_path).convert("L")
            live_result = live_detector.predict(sample_image, decision_threshold=0.50)

            fig, axes = plt.subplots(1, 4, figsize=(14, 4))
            axes[0].imshow(sample_image)
            axes[0].set_title("Input")
            axes[1].imshow(ground_truth_mask, cmap="gray")
            axes[1].set_title("Ground-truth mask")
            axes[2].imshow(live_result.heatmap, cmap="inferno")
            axes[2].set_title("PatchCore map")
            axes[3].imshow(live_result.overlay)
            axes[3].set_title("Live overlay")
            for axis in axes:
                axis.axis("off")
            plt.tight_layout()
            plt.show()

            print(
                {
                    "decision": live_result.decision,
                    "normalized_score": live_result.anomaly_score,
                    "raw_score": live_result.raw_score,
                    "defect_area_pct": live_result.defect_area_pct,
                    "latency_ms": live_result.latency_ms,
                }
            )
            """
        ),
        markdown(
            """
            ## Interpretation

            **PatchCore is a strong improvement on this benchmark.** Its anomaly scores perfectly rank the 20 good and
            63 defective test images, producing `1.000` image-level ROC-AUC. At the exploratory zero-false-positive
            operating point, it detects all 63 defects and recovers all 16 images missed by the statistical baseline.

            Localization is also strong, with `0.983` global pixel AUROC and `0.939` AUPRO. At the exploratory pixel-F1
            threshold, recall is `73.7%` and IoU is `54.2%`, so the heatmaps are useful but not perfect segmentations.
            Live CPU inference averages about `540 ms/image` in the full evaluation run.

            These results do not establish production readiness. The next controlled work is separate validation-set
            calibration, throughput optimization, and testing on images from the target factory camera and product line.
            """
        ),
        markdown(
            """
            ## Reproducibility Map

            | Purpose | File |
            |---|---|
            | PatchCore training and scoring | `scripts/train_patchcore.py` |
            | Reproducible Windows CPU run | `scripts/run_patchcore_pipeline.ps1` |
            | Inference export | `scripts/export_patchcore.py` |
            | Pixel evaluation | `scripts/evaluate_patchcore_pixels.py` |
            | Saved checkpoint | `results/patchcore/patchcore_bottle.ckpt` |
            | Live model | `models/patchcore/weights/torch/patchcore_bottle.pt` |
            | Per-image evidence | `results/patchcore/patchcore_bottle_predictions.csv` |
            | Aggregate report | `results/patchcore/patchcore_bottle_metrics.json` |
            | Pixel report | `results/patchcore/pixel/patchcore_bottle_pixel_metrics.json` |
            | Interactive comparison | `app.py` |
            """
        ),
    ]
    return notebook


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    client = NotebookClient(notebook, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(PROJECT_ROOT)}})
    executed = client.execute()
    nbf.write(executed, OUTPUT_PATH)
    print(f"Executed notebook saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
