import os
import sys
import altair as alt
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

# Page Config
st.set_page_config(
    page_title="AI Blood Cancer Detection System",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Compact medical workstation layout & clear typographic hierarchy)
st.markdown("""
<style>
    .block-container {
        padding-top: 1.4rem !important;
        padding-bottom: 1.5rem !important;
    }
    .main-title {
        font-size: 2.3rem !important;
        font-weight: 800 !important;
        color: #990000 !important;
        line-height: 1.2 !important;
        margin-top: 0px !important;
        margin-bottom: 4px !important;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #555;
        margin-bottom: 14px;
        padding-bottom: 10px;
        border-bottom: 2px solid #f0e6e6;
    }
    .section-heading {
        font-size: 1.32rem !important;
        font-weight: 700 !important;
        color: #222 !important;
        margin-top: 2px !important;
        margin-bottom: 10px !important;
    }
    .pred-class-card {
        padding: 14px 18px;
        border-radius: 10px;
        background-color: #f8f9fa;
        border: 1px solid #e2e6ea;
        margin-bottom: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .pred-class-title {
        font-size: 1.95rem !important;
        font-weight: 800 !important;
        margin: 0 !important;
        line-height: 1.15 !important;
    }
    .pred-confidence {
        font-size: 1.1rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 6px;
    }
    .info-panel {
        padding: 12px 14px;
        border-radius: 8px;
        background-color: #f8f9fa;
        border: 1px solid #e6e9ef;
        font-size: 0.9rem;
        line-height: 1.55;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from src.predict import BloodCellPredictor

DISPLAY_LABELS = {
    "Benign": "Benign",
    "Early_Pre_B": "Early Pre-B",
    "Pre_B": "Pre-B",
    "Pro_B": "Pro-B",
}


@st.cache_resource
def load_predictor():
    """Load and cache the trained MobileNetV3 BloodCellPredictor."""
    return BloodCellPredictor(base_dir=BASE_DIR)


def format_subtype_name(subtype: str) -> str:
    """Convert raw subtype key (e.g., Early_Pre_B) into a clean display label."""
    return DISPLAY_LABELS.get(subtype, subtype.replace("_", " "))


def get_clinical_profile(is_cancer: bool, subtype: str) -> dict:
    """Return structured clinical severity details for a predicted cell subtype."""
    if not is_cancer or subtype == "Benign":
        return {
            "category": "Benign (Normal Non-Cancerous Cell)",
            "risk_label": "Low Risk",
            "stage_note": "Normal Lymphocyte / Hematogone",
            "details": "Healthy cell morphology with balanced nucleus-to-cytoplasm ratio and no malignant blasts observed.",
            "next_action": "No malignant indicators detected. Continue routine medical care as advised."
        }

    stage_map = {
        "Early_Pre_B": (
            "Early Stage ALL",
            "Early immature B-cell lymphoblasts with emerging nuclear irregularity and mild chromatin dispersion."
        ),
        "Pre_B": (
            "Intermediate Stage ALL",
            "Active leukemic lymphoblast proliferation showing an enlarged nucleus-to-cytoplasm ratio."
        ),
        "Pro_B": (
            "Primitive / Aggressive Stage ALL",
            "Undifferentiated primitive blasts with dense immature chromatin requiring urgent hematology review."
        ),
    }
    stage_note, details = stage_map.get(
        subtype,
        ("Malignant Leukemia Subtype", "Abnormal lymphoblast morphology consistent with Acute Lymphoblastic Leukemia.")
    )
    return {
        "category": "Malignant (Blood Cancer / Leukemia Blast)",
        "risk_label": "High Risk",
        "stage_note": stage_note,
        "details": details,
        "next_action": "Recommend Complete Blood Count (CBC) and Flow Cytometry confirmation with a Hematologist/Pathologist."
    }


def load_demo_sample(demo_key: str):
    """Load a built-in unseen test-set demo image and return (PIL.Image, source_label)."""
    if demo_key == "normal":
        candidates = [
            os.path.join(BASE_DIR, "samples", "sample_normal.jpg"),
            os.path.join(BASE_DIR, "data", "split", "test", "Benign", "Sap_013 (10).jpg"),
        ]
        label = "Test Sample (Benign Normal Cell)"
    else:
        candidates = [
            os.path.join(BASE_DIR, "samples", "sample_cancer.jpg"),
            os.path.join(BASE_DIR, "data", "split", "test", "Malignant_Pre_B", "Snap_002 - Copy.jpg"),
        ]
        label = "Test Sample (Leukemia Blast)"

    for path in candidates:
        if os.path.exists(path):
            return Image.open(path).convert("RGB"), label
    return None, ""


def render_probability_chart(clean_probs: dict):
    """Render a crisp 0-100% horizontal probability chart with color-coded bars and exact labels."""
    class_order = list(clean_probs.keys())
    chart_df = pd.DataFrame({
        "Class": class_order,
        "Probability (%)": [float(v) for v in clean_probs.values()],
        "Type": ["Benign" if c == "Benign" else "Malignant" for c in class_order],
        "Label": [f"{v:.2f}%" for v in clean_probs.values()],
    })

    base = alt.Chart(chart_df).encode(
        y=alt.Y("Class:N", sort=class_order, title=None, axis=alt.Axis(labelFontSize=12, labelFontWeight="bold")),
        x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 118]), title="Confidence Probability (%)"),
    )

    bars = base.mark_bar(cornerRadiusEnd=4, size=22).encode(
        color=alt.Color(
            "Type:N",
            scale=alt.Scale(domain=["Benign", "Malignant"], range=["#28a745", "#c82333"]),
            legend=None
        ),
        tooltip=["Class", alt.Tooltip("Probability (%):Q", format=".2f")]
    )

    text = base.mark_text(align="left", baseline="middle", dx=6, fontSize=12, fontWeight="bold").encode(
        text="Label:N"
    )

    chart = (bars + text).properties(height=165).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


# Sidebar Navigation & Model Information
st.sidebar.title("🔬 Clinical System Menu")
page = st.sidebar.radio(
    "Navigation",
    [
        "1. Blood-Cell Image Diagnostic & Grad-CAM",
        "2. Microscopic Dataset Audit & Exploration",
        "3. Deep Learning Benchmark & Performance",
        "4. Explainable AI (Grad-CAM Analysis)",
        "5. Responsible Medical Use Guidelines"
    ]
)

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Model Information")
st.sidebar.markdown("""
- **Model:** MobileNetV3-Small *(Transfer Learning)*
- **Classes (4):** Benign, Early Pre-B, Pre-B, Pro-B
- **Dataset:** 3,242 images *(512 + 979 + 955 + 796)*
- **Image Size:** `128 × 128` px
- **Test Performance:** Accuracy **98.56%** | Macro F1-Score **0.982**
- **Explainability:** Grad-CAM
""")

# -----------------------------------------------------------------------------
# PAGE 1: LIVE IMAGE DIAGNOSTIC & GRAD-CAM
# -----------------------------------------------------------------------------
if page == "1. Blood-Cell Image Diagnostic & Grad-CAM":
    st.markdown('<h1 class="main-title">Microscopic Blood-Cell Cancer Detection</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Deep Learning Inference & Explainable AI (Grad-CAM) Visual Decision Support</p>', unsafe_allow_html=True)

    col1, col2 = st.columns([1.15, 1.85], gap="large")
    with col1:
        st.markdown('<h3 class="section-heading">1. Upload Blood Cell Image</h3>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Upload Microscopic Image (JPG / PNG):", type=["jpg", "jpeg", "png"])

        st.markdown("**Or Click to Test a Sample Image:**")
        dcol1, dcol2 = st.columns(2)
        btn_normal = dcol1.button("🟢 Normal Sample", width="stretch")
        btn_cancer = dcol2.button("🔴 Cancer Sample", width="stretch")
        st.caption("ℹ️ Demo samples above are taken from the unseen clinical test set.")

    if "selected_demo" not in st.session_state:
        st.session_state["selected_demo"] = None

    if btn_normal:
        st.session_state["selected_demo"] = "normal"
    elif btn_cancer:
        st.session_state["selected_demo"] = "cancer"

    img_to_eval = None
    sample_source = ""
    if uploaded_file is not None:
        img_to_eval = Image.open(uploaded_file).convert("RGB")
        sample_source = uploaded_file.name
        st.session_state["selected_demo"] = None
    elif st.session_state["selected_demo"] in ("normal", "cancer"):
        img_to_eval, sample_source = load_demo_sample(st.session_state["selected_demo"])

    # Run prediction if image is present so both columns can show balanced info
    res = None
    profile = None
    display_class = ""
    if img_to_eval is not None:
        predictor = load_predictor()
        with st.spinner("Analyzing image..."):
            res = predictor.predict(img_to_eval)
        display_class = format_subtype_name(res["subtype_label"])
        profile = get_clinical_profile(res["is_cancer"], res["subtype_label"])

    # Fill left column cleanly below buttons so there is no blank column void
    with col1:
        if img_to_eval is not None and profile is not None:
            w, h = img_to_eval.size
            st.markdown(f"""
            <div class="info-panel">
                <b>📄 Input & Clinical Notes</b><br>
                • <b>Source:</b> {sample_source}<br>
                • <b>Resolution:</b> {w} × {h} px<br>
                • <b>Model:</b> MobileNetV3-Small<br>
                • <b>Morphology:</b> {profile['details']}<br>
                • <b>Next Step:</b> {profile['next_action']}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-panel">
            <b>🧬 Classification Reference (ALL Stages)</b><br>
            🟢 <b>Benign:</b> Normal / Low Risk<br>
            🔴 <b>Early Pre-B:</b> Early Malignant Stage<br>
            🔴 <b>Pre-B:</b> Intermediate Malignant Blast<br>
            🔴 <b>Pro-B:</b> Primitive / Aggressive Blast
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<h3 class="section-heading">2. Real-Time AI Diagnosis & Risk Analysis</h3>', unsafe_allow_html=True)
        if img_to_eval is not None and res is not None:
            is_cancer = res["is_cancer"]
            conf = res["confidence_percentage"]

            # 1. Predicted class in large font + category, and 2. Confidence below it
            accent_color = "#dc3545" if is_cancer else "#28a745"
            st.markdown(f"""
            <div class="pred-class-card" style="border-left: 6px solid {accent_color};">
                <p class="pred-class-title" style="color: {accent_color};">{display_class}</p>
                <div style="font-size: 0.96rem; color: #444; margin-top: 4px;">
                    <b>Category:</b> {profile['category']} &bull; <b>Stage:</b> {profile['stage_note']}
                </div>
                <div class="pred-confidence">Confidence: <b>{conf:.2f}%</b></div>
            </div>
            """, unsafe_allow_html=True)

            if conf < 60.0:
                st.warning("⚠️ Low confidence (< 60%), expert review recommended.")

            # 3. Color-coded Risk Level (Green = Low Risk for Benign, Red = High Risk for ALL subtypes)
            if not is_cancer:
                st.success(f"🟢 **Risk Level: {profile['risk_label']}** — Non-cancerous normal blood cell morphology.")
            else:
                st.error(f"🔴 **Risk Level: {profile['risk_label']}** — Malignant Acute Lymphoblastic Leukemia ({display_class}) detected.")

            # 4. Probability Bar Chart across all 4 classes (clean 0-100% horizontal scale)
            st.markdown("**Class Probability Distribution (%):**")
            clean_probs = {format_subtype_name(k): v for k, v in res["probabilities"].items()}
            render_probability_chart(clean_probs)

            # 5. Side-by-side Original Image and Grad-CAM Heatmap Overlay with captions
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.image(img_to_eval, caption="Original Microscopic Blood Cell Image", width="stretch")
            with img_c2:
                st.image(res["overlay"], caption="Grad-CAM Heatmap Overlay", width="stretch")

            # 6. Short 1-line heatmap explanation
            st.caption("🔴 Red / warm areas highlight the cellular regions on which the model based its decision.")
        else:
            st.info("Upload a blood cell image or try a sample below to see the AI diagnosis.")

    st.markdown("---")
    st.warning("⚠️ **Medical Disclaimer:** This tool is strictly a Decision Support System. Final diagnosis must always be performed by a qualified pathologist or physician.")

# -----------------------------------------------------------------------------
# PAGE 2: DATASET AUDIT & EXPLORATION
# -----------------------------------------------------------------------------
elif page == "2. Microscopic Dataset Audit & Exploration":
    st.markdown('<h1 class="main-title">Blood Cells Cancer (ALL) Dataset Audit</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Detailed Analysis of 3,242 High-Magnification Microscopic Images</p>', unsafe_allow_html=True)

    st.markdown("""
    | Diagnostic Class | Image Count | Percentage (%) | Biological / Clinical Significance |
    | :--- | :---: | :---: | :--- |
    | **Benign** | **512** | 15.79% | Non-cancerous normal blood cells & benign hematogones |
    | **Early Pre-B ALL** | **979** | 30.20% | Early immature B-lymphoblasts in peripheral blood |
    | **Pre-B ALL** | **955** | 29.46% | Intermediate malignant B-cell lymphoblast stage |
    | **Pro-B ALL** | **796** | 24.55% | Primitive uncommitted malignant B-cell blasts |
    | **Total Cohort** | **3,242** | **100.0%** | Microscopic Zeiss 100x magnification blood smear images |
    """)

    st.markdown('<h3 class="section-heading">Class Distribution Chart</h3>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Benign", "Early Pre-B", "Pre-B", "Pro-B"], [512, 979, 955, 796], color=['#2E8B57', '#B22222', '#DC143C', '#8B0000'])
    ax.set_ylabel("Number of Images")
    plt.tight_layout()
    st.pyplot(fig)

# -----------------------------------------------------------------------------
# PAGE 3: DEEP LEARNING BENCHMARK
# -----------------------------------------------------------------------------
elif page == "3. Deep Learning Benchmark & Performance":
    st.markdown('<h1 class="main-title">Deep Learning Benchmark Evaluation</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Evaluated on Unseen Test Cohort (487 Microscopic Images)</p>', unsafe_allow_html=True)

    metrics_csv = os.path.join(BASE_DIR, "results", "model_benchmark_metrics.csv")
    if os.path.exists(metrics_csv):
        df_bench = pd.read_csv(metrics_csv)
        st.dataframe(df_bench, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        cm_mn = os.path.join(BASE_DIR, "results", "cm_mobilenetv3_transfer_learning.png")
        if os.path.exists(cm_mn):
            st.image(cm_mn, caption="MobileNetV3 Confusion Matrix", width="stretch")
    with c2:
        cm_cnn = os.path.join(BASE_DIR, "results", "cm_custom_cnn.png")
        if os.path.exists(cm_cnn):
            st.image(cm_cnn, caption="Custom CNN Confusion Matrix", width="stretch")

# -----------------------------------------------------------------------------
# PAGE 4: EXPLAINABLE AI (GRAD-CAM ANALYSIS)
# -----------------------------------------------------------------------------
elif page == "4. Explainable AI (Grad-CAM Analysis)":
    st.markdown('<h1 class="main-title">Explainable AI (Grad-CAM Framework)</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Gradient-Weighted Class Activation Mapping for Transparent Pathology AI</p>', unsafe_allow_html=True)

    st.write("""
    Grad-CAM highlights the exact pixel regions in the microscopic blood cell that triggered the deep learning model's classification.
    This enables pathologists to verify that the model is focusing on the cell nucleus, chromatin structure, and cytoplasmic boundaries
    rather than background staining artifacts.
    """)

    gradcam_dir = os.path.join(BASE_DIR, "results", "gradcam_samples")
    if os.path.exists(gradcam_dir):
        files = [f for f in os.listdir(gradcam_dir) if f.endswith(".png")]
        for f in files:
            st.image(os.path.join(gradcam_dir, f), caption=f"Grad-CAM Case: {f}", width="stretch")

# -----------------------------------------------------------------------------
# PAGE 5: RESPONSIBLE USE GUIDELINES
# -----------------------------------------------------------------------------
elif page == "5. Responsible Medical Use Guidelines":
    st.markdown('<h1 class="main-title">Clinical Limitations & Responsible Use</h1>', unsafe_allow_html=True)
    st.warning("""
    ### ⚠️ Medical Disclaimer
    This software is an AI Decision Support System prototype. It is NOT an autonomous medical diagnostic device.
    Definitive confirmation of Acute Lymphoblastic Leukemia (ALL) requires flow cytometry immunophenotyping, cytogenetic testing,
    and bone marrow aspiration evaluation by qualified pathologists.
    """)
