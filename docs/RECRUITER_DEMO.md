# Recruiter and Interview Demo Guide

## When they ask: "Where did you implement this?"

Use this answer:

> I separated experimentation from reusable implementation. I used executed Jupyter notebooks for dataset analysis, baseline error investigation, PatchCore evaluation, ROC analysis, and model comparison. I kept repeatable training and scoring in scripts, reusable baseline logic in a Python package, automated the behavioral tests, and connected the measured results to a Streamlit dashboard for inspection and quality analytics.

Then show these files in order:

1. `README.md` - end-to-end architecture and measured outcomes.
2. `notebooks/01_mvtec_bottle_baseline.ipynb` - experiment and evidence.
3. `notebooks/02_patchcore_bottle_evaluation.ipynb` - deep-model comparison and recovered misses.
4. `scripts/train_patchcore.py` and `scripts/evaluate_patchcore_pixels.py` - image and pixel evaluation.
5. `inspectiq/patchcore.py` - live exported-model inference adapter.
6. `inspectiq/detector.py` - reusable statistical baseline.
7. `app.py` - product-facing implementation.
8. `tests/` - verification.

## Five-minute demonstration

1. Open the README architecture diagram and explain the offline training and live inspection paths.
2. Open the notebook and explain the business problem and dataset split.
3. Show the model methodology, ROC curve, confusion matrix, and threshold chart.
4. Show the 16 baseline false negatives and how PatchCore recovers each one.
5. Show the pixel AUROC/AUPRO section and one input-mask-heatmap-overlay example.
6. Open the Streamlit dashboard, switch between PatchCore and the baseline, and inspect one normal and one defective bottle live.
7. Explain the remaining work: independent calibration, throughput optimization, and factory-domain validation.

## When they ask: "Are these results good?"

Use this answer:

> The baseline was useful because its 0.949 ROC-AUC proved the end-to-end approach, but 74.6% recall meant 16 defective images were still accepted. PatchCore improved image-level ranking to 1.000 ROC-AUC and recovered all 16 misses. I also measured localization at 0.983 pixel AUROC and 0.939 AUPRO, then integrated the exported model for live CPU inference. This is a strong benchmark result, but not production performance: thresholds used test data, the category is small, and factory-specific validation is still required.

## What not to claim

- Do not say the threshold is production-calibrated; it was explored on the test set.
- Do not say the model is deployed in a factory; it is a portfolio prototype.
- Do not describe the statistical baseline as PatchCore or deep learning.
- Do not describe the heatmap as perfect segmentation; exploratory pixel IoU is 54.2%.
- Do not claim that 100% on MVTec Bottle guarantees factory generalization.
- Do show the original false negatives and the controlled improvement; that error analysis is one of the strongest parts of the project.
