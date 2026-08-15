# Interview Guide

## 60-second explanation

InspectIQ automates visual quality inspection for manufacturing images. I first built a statistical baseline that reached 0.949 image-level ROC-AUC but missed 16 defects. I then trained PatchCore with pretrained local features and a compact 1% memory bank; it reached 1.000 image-level ROC-AUC and recovered all 16 baseline misses on the 83-image MVTec Bottle test set. Localization evaluation reached 0.983 pixel AUROC and 0.939 AUPRO on 63 defect masks. I exported that model and integrated cached live CPU inference into the dashboard for selected and uploaded images.

## Why anomaly detection?

Factories usually collect many normal samples but relatively few examples of every possible defect. Anomaly detection learns the normal appearance and can flag deviations without requiring a large labelled dataset for each defect type.

## Why PatchCore?

PatchCore extracts pretrained visual features from local image patches and compares test patches with a memory bank of normal examples. It is suitable for industrial inspection because it supports both image-level decisions and spatial localization.

## Architecture explanation

Use this answer when asked to explain the system design:

> The architecture has separate offline and live paths. Offline, I load the MVTec Bottle data, extract local features from layers 2 and 3 of a pretrained Wide ResNet-50-2, and retain a representative 1% coreset of normal patch embeddings. I evaluate the resulting PatchCore model at image and pixel level, then export it as a PyTorch inference artifact. Live, Streamlit sends a selected or uploaded image through a cached CPU inferencer. The adapter converts the image score and anomaly map into an accept/reject decision, defect area, severity, heatmap, and latency. A statistical detector implements the same result interface so both models can be compared in the dashboard.

The main boundaries are:

- **Experiment layer:** executed notebooks preserve analysis, plots, and evidence.
- **Pipeline layer:** scripts make training, export, and evaluation reproducible.
- **Model layer:** `inspectiq/` contains reusable baseline and PatchCore inference logic.
- **Application layer:** Streamlit presents decisions, localization, analytics, and model comparison.
- **Evidence layer:** CSV and JSON reports store measured results independently of the UI.

## Key design decisions

- Begin with a simple, explainable baseline before the deep model.
- Keep calibration data separate from the final test data.
- Report precision and recall together because missed defects and false rejects have different business costs.
- Show localization maps so quality engineers can review model evidence.
- Measure inference latency because factory inspection can be throughput-sensitive.

## Limitations to state honestly

- The statistical baseline expects aligned images from a fixed camera.
- The reported operating thresholds were selected through exploratory test-set analysis, not independent production calibration.
- The perfect PatchCore separation is measured on one small public benchmark category, not factory data.
- MVTec performance does not prove generalization to a new factory without domain-specific validation.
- A rejection threshold must be selected with actual quality and cost requirements.
- Pixel F1, precision, recall, and IoU use a test-selected threshold; they are analysis metrics, not production calibration.
- Mean exported-model CPU inference is about 540 ms/image, so target-line throughput must be benchmarked.
