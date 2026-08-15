# InspectIQ

Industrial visual anomaly detection and quality analytics for manufacturing inspection.

## Project status

The repository contains a complete statistical baseline, a trained PatchCore deep anomaly detector, and a Streamlit comparison dashboard. Both models use the MVTec Bottle split: 209 defect-free training images and 83 test images.

Measured baseline results at the exploratory high-recall operating point:

- Image-level ROC-AUC: 0.949
- Accuracy: 80.7%
- Precision: 100.0%
- Recall: 74.6%
- F1-score: 85.5%
- Confusion counts: 47 true positives, 20 true negatives, 0 false positives, 16 false negatives

The threshold was compared on the test set and must not be described as production calibration. The ROC-AUC is threshold-independent; the other metrics describe the selected exploratory operating point.

Measured PatchCore results with a pretrained Wide ResNet-50-2 backbone and 1% coreset:

- Image-level ROC-AUC: 1.000
- Accuracy, precision, recall, and F1-score: 100.0%
- Confusion counts: 63 true positives, 20 true negatives, 0 false positives, 0 false negatives
- Baseline defects recovered: 16 of 16

Measured PatchCore localization results on 63 defect masks:

- Global pixel AUROC: 0.983
- AUPRO: 0.939
- Maximum pixel F1: 70.3%
- Pixel recall: 73.7%
- Pixel IoU: 54.2%
- Mean exported-model CPU inference: approximately 540 ms/image

The PatchCore operating threshold is also exploratory because it was selected on the test scores to maximize recall with zero false positives. Independent validation is required before production use.

## What the application does

- Learns a normal visual reference from defect-free images.
- Produces an image-level anomaly score and spatial heatmap.
- Estimates the percentage of the image affected by anomalous pixels.
- Converts model evidence into a quality score and accept/reject decision.
- Shows inspection logs, yield, score distributions, confusion matrix, and latency.
- Supports policy thresholds for high recall, balanced, or high precision inspection.
- Runs the exported PatchCore model live for selected or uploaded images, with the statistical baseline retained for comparison.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline training and evaluation"]
        A["MVTec AD Bottle<br/>209 normal training images"] --> B["Resize and normalize<br/>256 x 256"]
        B --> C["Wide ResNet-50-2<br/>layer2 and layer3 features"]
        C --> D["Patch embeddings"]
        D --> E["1% coreset<br/>normal memory bank"]
        E --> F["PatchCore checkpoint"]
        F --> G["Exported PyTorch model"]
        H["83 test images<br/>63 defect masks"] --> I["Image and pixel evaluation"]
        G --> I
        I --> J["ROC-AUC, AUPRO,<br/>F1, IoU and latency"]
    end

    subgraph Live["Live inspection"]
        K["Selected or uploaded image"] --> L["Cached TorchInferencer<br/>CPU inference"]
        G --> L
        L --> M["Image anomaly score"]
        L --> N["Pixel anomaly map"]
        M --> O["Inspection policy<br/>ACCEPT or REJECT"]
        N --> P["Defect mask, area<br/>and heatmap overlay"]
        O --> Q["Streamlit dashboard"]
        P --> Q
        J --> Q
    end

    R["Statistical baseline"] -.->|comparison| Q
```

### Component responsibilities

| Layer | Responsibility | Implementation |
|---|---|---|
| Data | Loads normal training images, test images, defect labels, and ground-truth masks | MVTec AD Bottle through Anomalib |
| Baseline | Learns aligned per-pixel normal statistics and provides an explainable reference model | `inspectiq/detector.py` |
| Feature extraction | Converts local image regions into pretrained semantic features | Wide ResNet-50-2, `layer2` and `layer3` |
| Anomaly model | Stores a compact 1% coreset of normal patch embeddings and scores nearest-neighbour distance | Anomalib PatchCore |
| Evaluation | Measures image classification, defect recovery, pixel localization, and CPU latency | `scripts/train_patchcore.py` and `scripts/evaluate_patchcore_pixels.py` |
| Model serving | Loads the exported model once, performs CPU inference, and converts outputs into a shared inspection result | `inspectiq/patchcore.py` |
| Product interface | Supports sample selection, image upload, policy thresholds, localization, analytics, and model comparison | `app.py` with Streamlit |

### Data flow

During training, PatchCore sees only defect-free images. It extracts local deep features and retains a representative 1% memory bank rather than training a defect classifier. During inference, each test patch is compared with its nearest normal memory-bank feature. Large distances form the pixel anomaly map; the strongest evidence becomes the image score. The dashboard applies an inspection-policy threshold, calculates defect area and quality severity, and presents the decision with a visual overlay.

The statistical baseline follows the same `InspectionResult` output contract, which allows the dashboard to switch models without changing the presentation layer.

## Quick start

Use Python 3.11 or 3.12. The machine-wide Python 3.14 environment is intentionally not used because the optional PyTorch stack may not support it consistently.

```powershell
uv python install 3.12
uv sync --extra dev --extra ml --extra notebook
uv run pytest
uv run streamlit run app.py
```

Open `http://localhost:8501`.

## Real MVTec AD workflow

Install the optional ML dependencies:

```powershell
uv sync --extra dev --extra ml
```

Download one official MVTec AD category through Anomalib:

```powershell
uv run python scripts/download_mvtec.py --category bottle
```

Train and evaluate the lightweight aligned-image baseline:

```powershell
uv run python scripts/train_baseline.py --category-root data/mvtec/bottle --output models/baseline_bottle.npz
uv run python scripts/evaluate_baseline.py --category-root data/mvtec/bottle --model models/baseline_bottle.npz
uv run python scripts/analyze_thresholds.py --predictions results/baseline_bottle_predictions.csv
```

Train, export, and evaluate PatchCore:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_patchcore_pipeline.ps1
```

The CPU-friendly run uses a 1% coreset and writes a checkpoint, dashboard-ready model, image and pixel predictions, metrics, and a persistent log under `results/patchcore/`. The compact CSV and JSON evidence files are source-control friendly; the large model artifacts remain local generated files.

To repeat only the export and pixel-evaluation stages:

```powershell
uv run python scripts/export_patchcore.py
uv run python scripts/evaluate_patchcore_pixels.py
```

The exported model is loaded once and cached by Streamlit. The live artifact uses its own exploratory image threshold because packaged inference preprocessing shifts raw scores slightly while preserving ranking.

The MVTec AD dataset is released for non-commercial use. Review its license before redistribution or commercial use. A Hugging Face mirror can also be inspected with `hf datasets info Voxel51/mvtec-ad`.

## Evaluation

The project reports:

- Accuracy, precision, recall, specificity, and F1-score.
- Image-level ROC-AUC.
- Confusion matrix and anomaly-score distributions.
- Defect-area estimate and inference latency.
- False-positive and false-negative inspection records.

Pixel AUROC and AUPRO are measured, but the maximum-F1 pixel threshold was selected on the test masks. Independent threshold calibration and factory-specific validation remain required.

## Repository map

```text
app.py                         Streamlit inspection dashboard
notebooks/01_mvtec_bottle_baseline.ipynb
                               Executed EDA, evaluation, ROC, and error analysis
notebooks/02_patchcore_bottle_evaluation.ipynb
                               PatchCore comparison and recovered-miss analysis
inspectiq/detector.py          Statistical anomaly baseline
inspectiq/analytics.py         Metrics and inspection analytics
inspectiq/mvtec.py             MVTec folder parsing
scripts/download_mvtec.py      Dataset preparation
scripts/train_baseline.py      Baseline training
scripts/evaluate_baseline.py   Real-data baseline evaluation
scripts/analyze_thresholds.py  Precision-recall operating-point analysis
scripts/train_patchcore.py     PatchCore training, scoring, and comparison
scripts/run_patchcore_pipeline.ps1
                               Reproducible CPU pipeline with persistent logging
scripts/export_patchcore.py    Dashboard-ready Anomalib model export
scripts/evaluate_patchcore_pixels.py
                               Pixel AUROC, AUPRO, F1, IoU, and latency evaluation
inspectiq/patchcore.py         Cached live PatchCore inference adapter
tests/                         Unit and behavioral tests
docs/INTERVIEW_GUIDE.md        Interview explanation and limitations
docs/RECRUITER_DEMO.md         Code walkthrough and recruiter answers
RESUME.md                      Truthful resume wording
```

## Notebook

Install the analysis dependencies and open the executed experiment notebook:

```powershell
uv sync --extra dev --extra notebook
uv run jupyter lab
```

The notebook is the experiment record. Reusable model logic remains in `inspectiq/`, while repeatable command-line workflows remain in `scripts/`.

## Honest portfolio use

Do not present MVTec benchmark performance as factory performance. The committed image and pixel reports support the portfolio metrics, and the exported PatchCore model supports live local inference. Independent calibration data, factory-domain validation, throughput optimization, monitoring, and production deployment remain future work.
