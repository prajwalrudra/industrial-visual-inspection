# Resume Entry

## Current version

**Industrial Visual Defect Detection and Quality Analytics**

*Python | PyTorch | OpenCV | PatchCore | Anomalib | Streamlit | MVTec AD*

- Developed an end-to-end computer vision system to detect and localize manufacturing defects using the MVTec AD industrial image dataset.
- Implemented and evaluated an explainable statistical anomaly-detection baseline trained on 209 defect-free Bottle images, achieving 0.949 image-level ROC-AUC on 83 held-out test images.
- Trained a PatchCore model with pretrained Wide ResNet-50-2 features and a 1% coreset, achieving 1.000 image-level ROC-AUC and recovering all 16 baseline misses on the 83-image MVTec Bottle test set.
- Achieved 100% precision, recall, and F1 at an exploratory zero-false-positive operating point; documented the need for independent threshold calibration before production use.
- Evaluated localization against 63 defect masks, achieving 0.983 global pixel AUROC and 0.939 AUPRO, with 73.7% pixel recall and 54.2% IoU at an exploratory maximum-F1 threshold.
- Integrated cached PatchCore CPU inference into a Streamlit dashboard with live anomaly maps, quality decisions, model comparison, inspection logs, and latency reporting (~540 ms/image on the benchmark run).
