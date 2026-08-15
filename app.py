from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from inspectiq.analytics import add_roc_auc, build_demo_batch, classification_metrics
from inspectiq.demo_data import DEFECT_TYPES, generate_panel, normal_training_images
from inspectiq.detector import StatisticalAnomalyDetector
from inspectiq.mvtec import MVTecSample, test_samples


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "baseline_bottle.npz"
PREDICTIONS_PATH = PROJECT_ROOT / "results" / "baseline_bottle_predictions.csv"
THRESHOLDS_PATH = PROJECT_ROOT / "results" / "baseline_bottle_thresholds.csv"
PATCHCORE_PREDICTIONS_PATH = PROJECT_ROOT / "results" / "patchcore" / "patchcore_bottle_predictions.csv"
PATCHCORE_METRICS_PATH = PROJECT_ROOT / "results" / "patchcore" / "patchcore_bottle_metrics.json"
PATCHCORE_PIXEL_METRICS_PATH = (
    PROJECT_ROOT / "results" / "patchcore" / "pixel" / "patchcore_bottle_pixel_metrics.json"
)
PATCHCORE_INFERENCE_PATH = PROJECT_ROOT / "models" / "patchcore" / "weights" / "torch" / "patchcore_bottle.pt"
MVTEC_ROOT = PROJECT_ROOT / "data" / "mvtec" / "bottle"
REAL_MODEL_READY = MODEL_PATH.exists() and PREDICTIONS_PATH.exists() and MVTEC_ROOT.exists()
PATCHCORE_READY = PATCHCORE_PREDICTIONS_PATH.exists() and PATCHCORE_METRICS_PATH.exists()
PATCHCORE_LIVE_READY = PATCHCORE_READY and PATCHCORE_PIXEL_METRICS_PATH.exists() and PATCHCORE_INFERENCE_PATH.exists()

st.set_page_config(page_title="InspectIQ", page_icon="IQ", layout="wide")


@st.cache_resource
def load_synthetic_detector() -> StatisticalAnomalyDetector:
    return StatisticalAnomalyDetector(image_size=256).fit(normal_training_images())


@st.cache_resource
def load_real_detector(model_path: str, modified_at: float) -> StatisticalAnomalyDetector:
    del modified_at
    return StatisticalAnomalyDetector.load(model_path)


@st.cache_resource
def load_patchcore_detector(
    model_path: str,
    modified_at: float,
    image_threshold: float,
    pixel_threshold: float,
):
    del modified_at
    from inspectiq.patchcore import PatchCoreAnomalyDetector

    return PatchCoreAnomalyDetector(
        model_path=model_path,
        image_threshold=image_threshold,
        pixel_threshold=pixel_threshold,
    )


@st.cache_data
def load_real_predictions(path: str, modified_at: float) -> pd.DataFrame:
    del modified_at
    return pd.read_csv(path)


@st.cache_data
def load_json(path: str, modified_at: float) -> dict:
    del modified_at
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data
def demo_batch(decision_threshold: float) -> pd.DataFrame:
    detector = StatisticalAnomalyDetector(image_size=256).fit(normal_training_images())
    return build_demo_batch(detector, count=64, decision_threshold=decision_threshold)


def metric_percentage(value: float) -> str:
    return f"{value * 100:.1f}%"


def decision_color(decision: str) -> str:
    return "#B42318" if decision == "REJECT" else "#137B73"


def apply_policy(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    updated = frame.copy()
    rejected = (updated["anomaly_score"] >= threshold) | (updated["defect_area_pct"] >= 1.5)
    updated["decision"] = rejected.map({True: "REJECT", False: "ACCEPT"})
    return updated


def real_frame(threshold: float) -> pd.DataFrame:
    frame = load_real_predictions(str(PREDICTIONS_PATH), PREDICTIONS_PATH.stat().st_mtime)
    frame = apply_policy(frame, threshold)
    frame["actual_type"] = frame["defect_type"].str.replace("_", " ").str.title()
    frame["inspection_id"] = [f"MV-{index + 1:04d}" for index in range(len(frame))]
    frame["severity"] = pd.cut(
        frame["anomaly_score"],
        bins=[-0.01, 0.20, 0.50, 0.78, 1.01],
        labels=["None", "Low", "Medium", "High"],
    ).astype(str)
    return frame


def patchcore_frame() -> pd.DataFrame:
    frame = load_real_predictions(
        str(PATCHCORE_PREDICTIONS_PATH),
        PATCHCORE_PREDICTIONS_PATH.stat().st_mtime,
    ).copy()
    frame["actual_type"] = frame["defect_type"].str.replace("_", " ").str.title()
    frame["inspection_id"] = [f"PC-{index + 1:04d}" for index in range(len(frame))]
    return frame


def sample_label(sample: MVTecSample) -> str:
    defect = sample.defect_type.replace("_", " ").title()
    return f"{defect} / {sample.image_path.name}"


st.markdown(
    """
    <style>
      .stApp { background: #f7f8f8; }
      .block-container { padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1500px; }
      h1, h2, h3 { letter-spacing: 0; color: #172221; }
      [data-testid="stMetric"] { background: #ffffff; border: 1px solid #d9e0df; border-radius: 6px; padding: 14px; }
      [data-testid="stMetricLabel"] { color: #536260; }
      .mode-note { border-left: 4px solid #d8931a; background: #fff8e8; padding: 10px 12px; color: #6b4b0a; }
      .real-note { border-left: 4px solid #137b73; background: #edf7f5; padding: 10px 12px; color: #174e49; }
      .status { padding: 11px 14px; border: 1px solid #d9e0df; border-radius: 6px; background: #ffffff; font-weight: 700; }
      button[kind="primary"] { border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

header_left, header_right = st.columns([4, 1])
with header_left:
    st.title("InspectIQ")
    st.caption("Industrial visual anomaly detection and quality analytics")
with header_right:
    st.markdown("**MODEL STATUS**")
    if PATCHCORE_LIVE_READY:
        st.markdown("PatchCore live | Pixel metrics ready")
    elif PATCHCORE_READY:
        st.markdown("PatchCore evaluated | Baseline live")
    else:
        st.markdown("MVTec baseline - Ready" if REAL_MODEL_READY else "Synthetic baseline - Ready")

if REAL_MODEL_READY:
    st.markdown(
        '<div class="real-note"><strong>Real-data evaluation available:</strong> the baseline was trained on '
        "209 defect-free MVTec Bottle images and evaluated on 83 held-out test images. PatchCore is available for live "
        "inspection and offline comparison. Thresholds shown below are "
        "test-set operating points, not production calibration.</div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="mode-note"><strong>Portfolio demo mode:</strong> images and validation results are synthetic. '
        "Train and evaluate the MVTec baseline to enable real-data mode.</div>",
        unsafe_allow_html=True,
    )

inspect_tab, analytics_tab, evaluation_tab, model_tab = st.tabs(
    ["Inspection", "Quality analytics", "Model evaluation", "Model card"]
)

with inspect_tab:
    sources = ["MVTec Bottle test set", "Synthetic demonstration"] if REAL_MODEL_READY else ["Synthetic demonstration"]
    toolbar_source, toolbar_model, toolbar_policy, toolbar_sample, toolbar_upload = st.columns([1.1, 1.2, 1.0, 1.5, 1.8])
    with toolbar_source:
        data_source = st.selectbox("Data source", sources)
    is_real = data_source == "MVTec Bottle test set"
    with toolbar_model:
        inspection_models = ["Statistical baseline"]
        if is_real and PATCHCORE_LIVE_READY:
            inspection_models.insert(0, "PatchCore")
        inspection_model = st.selectbox("Inspection model", inspection_models)
    with toolbar_policy:
        sensitivity = st.selectbox("Inspection policy", ["High recall", "Balanced", "High precision"])

    if is_real:
        if inspection_model == "PatchCore":
            patchcore_metrics = load_json(str(PATCHCORE_METRICS_PATH), PATCHCORE_METRICS_PATH.stat().st_mtime)
            pixel_metrics = load_json(
                str(PATCHCORE_PIXEL_METRICS_PATH),
                PATCHCORE_PIXEL_METRICS_PATH.stat().st_mtime,
            )
            policy_thresholds = {"High recall": 0.50, "Balanced": 0.65, "High precision": 0.80}
            with st.spinner("Loading PatchCore inference model..."):
                detector = load_patchcore_detector(
                    str(PATCHCORE_INFERENCE_PATH),
                    PATCHCORE_INFERENCE_PATH.stat().st_mtime,
                    float(pixel_metrics["live_image_threshold"]),
                    float(pixel_metrics["pixel_threshold"]),
                )
        else:
            policy_thresholds = {"High recall": 0.20, "Balanced": 0.35, "High precision": 0.50}
            detector = load_real_detector(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
        samples = test_samples(MVTEC_ROOT)
        sample_options = {sample_label(sample): sample for sample in samples}
        with toolbar_sample:
            selected_label = st.selectbox("Test image", list(sample_options))
        selected_sample = sample_options[selected_label]
        source_image = Image.open(selected_sample.image_path).convert("RGB")
        ground_truth = "Normal" if selected_sample.label == 0 else selected_sample.defect_type.replace("_", " ").title()
    else:
        policy_thresholds = {"High recall": 0.38, "Balanced": 0.50, "High precision": 0.66}
        detector = load_synthetic_detector()
        with toolbar_sample:
            sample_kind = st.selectbox("Demo sample", DEFECT_TYPES)
        source_image = generate_panel(sample_kind)
        ground_truth = sample_kind

    with toolbar_upload:
        uploaded = st.file_uploader("Or upload an aligned inspection image", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded:
        source_image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
        ground_truth = "Unknown uploaded image"

    threshold = policy_thresholds[sensitivity]
    result = detector.predict(source_image, decision_threshold=threshold)

    st.markdown("### Inspection result")
    status_left, status_right = st.columns([3, 1])
    with status_left:
        st.markdown(
            f'<div class="status" style="border-left: 5px solid {decision_color(result.decision)}">'
            f"Decision: {result.decision} &nbsp;&nbsp; | &nbsp;&nbsp; Severity: {result.severity}</div>",
            unsafe_allow_html=True,
        )
    with status_right:
        st.caption(f"Model: {inspection_model} | Threshold: {threshold:.2f} | Label: {ground_truth}")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Anomaly score", f"{result.anomaly_score:.3f}")
    metric_cols[1].metric("Defect area", f"{result.defect_area_pct:.2f}%")
    metric_cols[2].metric("Quality score", f"{result.quality_score:.1f}/100")
    metric_cols[3].metric("Inference latency", f"{result.latency_ms:.1f} ms")

    image_cols = st.columns(3)
    image_cols[0].image(source_image, caption="Input image", width="stretch")
    image_cols[1].image(result.overlay, caption="Anomaly localization", width="stretch")
    image_cols[2].image(result.heatmap, caption="Normalized anomaly map", clamp=True, width="stretch")
    if inspection_model == "PatchCore":
        st.caption(
            f"Live PatchCore CPU inference | Raw image score: {result.raw_score:.3f} | "
            "The high-recall threshold matches the exploratory 83-image evaluation."
        )
    else:
        st.caption("The statistical baseline expects a fixed camera and aligned products.")

with analytics_tab:
    frame = real_frame(0.20) if REAL_MODEL_READY else demo_batch(0.38)
    rejected = int(frame["decision"].eq("REJECT").sum())
    total = len(frame)
    summary_cols = st.columns(4)
    summary_cols[0].metric("Parts inspected", f"{total}")
    summary_cols[1].metric("Accepted", f"{total - rejected}")
    summary_cols[2].metric("Rejected", f"{rejected}")
    summary_cols[3].metric("First-pass yield", f"{(total - rejected) / total * 100:.1f}%")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        counts = frame.groupby(["actual_type", "decision"]).size().reset_index(name="count")
        figure = px.bar(
            counts,
            x="actual_type",
            y="count",
            color="decision",
            barmode="group",
            color_discrete_map={"ACCEPT": "#137B73", "REJECT": "#B42318"},
            labels={"actual_type": "Sample type", "count": "Inspections"},
            title="Inspection decisions by sample type",
        )
        figure.update_layout(legend_title_text="Decision")
        st.plotly_chart(figure, width="stretch")
    with chart_right:
        figure = px.scatter(
            frame,
            x="defect_area_pct",
            y="anomaly_score",
            color="decision",
            hover_data=["inspection_id", "actual_type", "quality_score"],
            color_discrete_map={"ACCEPT": "#137B73", "REJECT": "#B42318"},
            labels={"defect_area_pct": "Defect area (%)", "anomaly_score": "Anomaly score"},
            title="Decision evidence at high-recall operating point",
        )
        st.plotly_chart(figure, width="stretch")

    st.markdown("### Inspection log")
    table_columns = [
        "inspection_id",
        "actual_type",
        "decision",
        "severity",
        "anomaly_score",
        "defect_area_pct",
        "quality_score",
        "latency_ms",
    ]
    st.dataframe(frame[table_columns], hide_index=True, width="stretch")

with evaluation_tab:
    evaluation_options = ["Statistical baseline"]
    if PATCHCORE_READY:
        evaluation_options.insert(0, "PatchCore (deep features)")
    evaluation_model = st.segmented_control(
        "Evaluation model",
        evaluation_options,
        default=evaluation_options[0],
    )

    is_patchcore = evaluation_model == "PatchCore (deep features)"
    if is_patchcore:
        frame = patchcore_frame()
        metrics = load_json(str(PATCHCORE_METRICS_PATH), PATCHCORE_METRICS_PATH.stat().st_mtime)
        threshold = float(metrics["threshold"])
        confusion = [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
        caption = (
            "PatchCore with a 1% coreset, trained on 209 normal images and scored on all 83 test images. "
            "The zero-false-positive threshold is exploratory test analysis, not production calibration."
        )
    else:
        threshold = 0.20 if REAL_MODEL_READY else 0.38
        frame = real_frame(threshold) if REAL_MODEL_READY else demo_batch(threshold)
        metrics = add_roc_auc(classification_metrics(frame), frame)
        confusion = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
        caption = (
            "Measured on 83 held-out MVTec Bottle test images at threshold 0.20. The threshold comparison is exploratory test analysis."
            if REAL_MODEL_READY
            else "Measured on a deterministic synthetic holdout batch."
        )

    st.caption(caption)
    metric_cols = st.columns(5)
    metric_cols[0].metric("Accuracy", metric_percentage(float(metrics["accuracy"])))
    metric_cols[1].metric("Precision", metric_percentage(float(metrics["precision"])))
    metric_cols[2].metric("Recall", metric_percentage(float(metrics["recall"])))
    metric_cols[3].metric("F1-score", metric_percentage(float(metrics["f1"])))
    metric_cols[4].metric("ROC-AUC", f"{float(metrics['roc_auc']):.3f}")

    chart_left, chart_right = st.columns([1, 1.4])
    with chart_left:
        heatmap = go.Figure(
            data=go.Heatmap(
                z=confusion,
                x=["Predicted normal", "Predicted anomaly"],
                y=["Actual normal", "Actual anomaly"],
                text=confusion,
                texttemplate="%{text}",
                colorscale=[[0, "#edf3f2"], [1, "#137B73"]],
                showscale=False,
            )
        )
        heatmap.update_layout(title="Confusion matrix", yaxis_autorange="reversed")
        st.plotly_chart(heatmap, width="stretch")
    with chart_right:
        histogram = px.histogram(
            frame,
            x="anomaly_score",
            color="actual_label",
            nbins=20,
            barmode="overlay",
            color_discrete_map={"Normal": "#137B73", "Good": "#137B73", "Anomaly": "#D8931A"},
            labels={"anomaly_score": "Anomaly score", "actual_label": "Actual class"},
            title="Score separation",
        )
        histogram.add_vline(x=threshold, line_dash="dash", line_color="#B42318")
        st.plotly_chart(histogram, width="stretch")

    if is_patchcore:
        comparison = metrics["baseline_comparison"]
        comparison_cols = st.columns(3)
        comparison_cols[0].metric("Baseline defects missed", comparison["baseline_missed_defects"])
        comparison_cols[1].metric("Recovered by PatchCore", comparison["patchcore_recovered"])
        comparison_cols[2].metric("Still missed", comparison["still_missed"])
        recovered = frame[frame["recovered_baseline_miss"]].copy()
        recovered["image"] = recovered["image_path"].map(lambda value: Path(value).name)
        st.markdown("### Recovered baseline misses")
        st.dataframe(
            recovered[["actual_type", "image", "baseline_score", "anomaly_score", "decision"]],
            hide_index=True,
            width="stretch",
        )
        if PATCHCORE_PIXEL_METRICS_PATH.exists():
            pixel_metrics = load_json(
                str(PATCHCORE_PIXEL_METRICS_PATH),
                PATCHCORE_PIXEL_METRICS_PATH.stat().st_mtime,
            )
            st.markdown("### Pixel localization evaluation")
            localization_cols = st.columns(4)
            localization_cols[0].metric("Pixel AUROC", f"{pixel_metrics['pixel_auroc']:.3f}")
            localization_cols[1].metric("AUPRO", f"{pixel_metrics['pixel_aupro']:.3f}")
            localization_cols[2].metric("Pixel F1", metric_percentage(pixel_metrics["pixel_f1_max"]))
            localization_cols[3].metric("Pixel IoU", metric_percentage(pixel_metrics["pixel_iou"]))
            st.caption(
                "AUROC and AUPRO are threshold-independent. Pixel F1 and IoU use an exploratory threshold selected "
                "from the 63 test masks and require independent calibration."
            )
    elif REAL_MODEL_READY and THRESHOLDS_PATH.exists():
        threshold_frame = pd.read_csv(THRESHOLDS_PATH)
        threshold_chart = px.line(
            threshold_frame,
            x="threshold",
            y=["precision", "recall", "f1"],
            markers=True,
            color_discrete_sequence=["#137B73", "#D8931A", "#4A6473"],
            labels={"value": "Metric", "variable": "Metric", "threshold": "Decision threshold"},
            title="Exploratory operating-point comparison",
        )
        st.plotly_chart(threshold_chart, width="stretch")

with model_tab:
    if PATCHCORE_READY:
        patchcore_metrics = load_json(str(PATCHCORE_METRICS_PATH), PATCHCORE_METRICS_PATH.stat().st_mtime)
        st.markdown("### PatchCore candidate")
        st.write(
            "PatchCore extracts local features with a pretrained Wide ResNet-50-2 backbone and compares them with a compact "
            "memory bank built only from defect-free products. It detects unfamiliar defects without requiring defect labels."
        )
        patchcore_details = pd.DataFrame(
            [
                ("Training data", "209 MVTec Bottle train/good images"),
                ("Test data", "83 images: 20 good and 63 defective"),
                ("Backbone", "Pretrained Wide ResNet-50-2"),
                ("Feature layers", "layer2 and layer3 patch embeddings"),
                ("Memory bank", "1% greedy coreset (2,139 representatives)"),
                ("Image-level ROC-AUC", f"{patchcore_metrics['roc_auc']:.3f}"),
                ("Exploratory recall", metric_percentage(patchcore_metrics["recall"])),
                ("Baseline misses recovered", "16 of 16"),
                ("Checkpoint", "results/patchcore/patchcore_bottle.ckpt"),
                ("Deployment state", "Live CPU inference integrated" if PATCHCORE_LIVE_READY else "Offline evaluation"),
            ],
            columns=["Field", "Value"],
        )
        st.dataframe(patchcore_details, hide_index=True, width="stretch")
        st.caption(
            "Perfect separation was measured on this small public benchmark. The operating threshold used test labels and "
            "must be recalibrated on a separate validation set before production use."
        )
        if PATCHCORE_PIXEL_METRICS_PATH.exists():
            pixel_metrics = load_json(
                str(PATCHCORE_PIXEL_METRICS_PATH),
                PATCHCORE_PIXEL_METRICS_PATH.stat().st_mtime,
            )
            st.markdown("### Localization card")
            localization_details = pd.DataFrame(
                [
                    ("Ground-truth masks", f"{pixel_metrics['defect_masks']} defective test images"),
                    ("Anomaly-map resolution", f"{pixel_metrics['map_width']} x {pixel_metrics['map_height']}"),
                    ("Pixel AUROC", f"{pixel_metrics['pixel_auroc']:.3f}"),
                    ("AUPRO", f"{pixel_metrics['pixel_aupro']:.3f}"),
                    ("Exploratory pixel F1", metric_percentage(pixel_metrics["pixel_f1_max"])),
                    ("Exploratory pixel IoU", metric_percentage(pixel_metrics["pixel_iou"])),
                    ("Mean CPU inference", f"{pixel_metrics['mean_inference_ms']:.0f} ms/image"),
                ],
                columns=["Field", "Value"],
            )
            st.dataframe(localization_details, hide_index=True, width="stretch")

    st.markdown("### Statistical baseline")
    st.write(
        "The baseline learns a per-pixel mean and standard deviation from aligned defect-free images. A new image is "
        "standardized against that reference, producing a spatial anomaly map and an image-level score."
    )
    training_description = "209 real MVTec Bottle train/good images" if REAL_MODEL_READY else "28 synthetic panels"
    details = pd.DataFrame(
        [
            ("Training data", training_description),
            ("Test data", "83 MVTec Bottle images" if REAL_MODEL_READY else "64 synthetic holdout images"),
            ("Image resolution", "256 x 256 RGB, converted to luminance"),
            ("Image score", "99.7th percentile of the standardized residual map"),
            ("Localization", "Smoothed standardized residual map"),
            ("Calibration", "Upper-tail score from normal training samples"),
            ("Known limitation", "Sensitive to camera movement and geometric misalignment"),
            ("Deep-feature comparison", "PatchCore evaluation complete" if PATCHCORE_READY else "PatchCore pending"),
        ],
        columns=["Field", "Value"],
    )
    st.dataframe(details, hide_index=True, width="stretch")
    st.markdown("### Decision policy")
    st.write(
        "A part is rejected when its calibrated anomaly score crosses the selected threshold or when its estimated defect "
        "area exceeds 1.5%. The real test analysis shows the simple baseline ranks anomalies well, but its recall remains "
        "insufficient for production inspection. PatchCore closes the benchmark misses, but still requires independent "
        "validation, pixel-level metrics, and live inference testing before any production claim."
    )
