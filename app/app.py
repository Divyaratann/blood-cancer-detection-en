import os
import sys
import json
import pandas as pd
import numpy as np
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

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #990000;
        margin-bottom: 0px;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 25px;
    }
    .diagnostic-card {
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #990000;
        background-color: #f9f9f9;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from src.predict import BloodCellPredictor

@st.cache_resource
def load_predictor():
    return BloodCellPredictor(base_dir=BASE_DIR)

# Sidebar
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
st.sidebar.info("Target: **Acute Lymphoblastic Leukemia (ALL)** Detection from Microscopic Peripheral Blood Smear (PBS) Images.")

# -----------------------------------------------------------------------------
# PAGE 1: LIVE IMAGE DIAGNOSTIC & GRAD-CAM
# -----------------------------------------------------------------------------
if page == "1. Blood-Cell Image Diagnostic & Grad-CAM":
    st.markdown('<p class="main-title">Microscopic Blood-Cell Cancer Detection</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Deep Learning Inference & Explainable AI (Grad-CAM) Visual Decision Support</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1.2, 1.8])
    with col1:
        st.subheader("1. Upload Blood Cell Image")
        uploaded_file = st.file_uploader("Upload Microscopic Image (JPG / PNG):", type=["jpg", "jpeg", "png"])
        
        st.markdown("**Or Click to Test a Sample Image:**")
        dcol1, dcol2 = st.columns(2)
        btn_normal = dcol1.button("🟢 Normal Sample", use_container_width=True)
        btn_cancer = dcol2.button("🔴 Cancer Sample", use_container_width=True)
        
    if "selected_demo" not in st.session_state:
        st.session_state["selected_demo"] = None
        
    if btn_normal:
        st.session_state["selected_demo"] = "normal"
    elif btn_cancer:
        st.session_state["selected_demo"] = "cancer"
        
    img_to_eval = None
    sample_name = ""
    
    if uploaded_file is not None:
        img_to_eval = Image.open(uploaded_file).convert('RGB')
        sample_name = uploaded_file.name
        st.session_state["selected_demo"] = None
    elif st.session_state["selected_demo"] == "normal":
        sample_p = os.path.join(BASE_DIR, "samples", "sample_normal.jpg")
        if not os.path.exists(sample_p):
            sample_p = r"D:\blood cancer detection\data\split\test\Benign\Sap_013 (10).jpg"
        if os.path.exists(sample_p):
            img_to_eval = Image.open(sample_p).convert('RGB')
            sample_name = "Sample: Normal Blood Cell (Benign)"
    elif st.session_state["selected_demo"] == "cancer":
        sample_p = os.path.join(BASE_DIR, "samples", "sample_cancer.jpg")
        if not os.path.exists(sample_p):
            sample_p = r"D:\blood cancer detection\data\split\test\Malignant_Pre_B\Snap_002 - Copy.jpg"
        if os.path.exists(sample_p):
            img_to_eval = Image.open(sample_p).convert('RGB')
            sample_name = "Sample: Leukemia Cancer Blast"
            
    with col2:
        st.subheader("2. Real-Time AI Diagnosis & Risk Analysis")
        if img_to_eval is not None:
            predictor = load_predictor()
            with st.spinner("Analyzing Cellular Morphology & Computing Grad-CAM Activation..."):
                res = predictor.predict(img_to_eval)
                
            is_cancer = res["is_cancer"]
            subtype = res["subtype_label"]
            conf = res["confidence_percentage"]
            
            # Determine Risk Level & Clinical Severity
            if not is_cancer or subtype == "Benign":
                status_title = "✅ NO BLOOD CANCER DETECTED (BENIGN)"
                risk_level = "🟢 ZERO RISK / NORMAL"
                severity_desc = "Safe - Normal healthy blood cell (non-cancerous hematogone/lymphocyte). No malignant leukemic blasts observed."
                alert_type = "success"
                risk_score = 5
            elif subtype == "Early_Pre_B":
                status_title = "🚨 BLOOD CANCER DETECTED: EARLY STAGE (MALIGNANT)"
                risk_level = "🟡 LOW TO MILD STAGE (Early Pre-B Leukemia)"
                severity_desc = "Early Stage - Cancerous changes have just initiated in B-cell lymphoblasts. Early intervention typically yields high treatment response."
                alert_type = "warning"
                risk_score = 35
            elif subtype == "Pre_B":
                status_title = "🚨 BLOOD CANCER DETECTED: INTERMEDIATE STAGE (MALIGNANT)"
                risk_level = "🟠 MODERATE RISK (Pre-B Leukemia Blast)"
                severity_desc = "Intermediate Stage - Active leukemic lymphoblast proliferation observed with elevated Nucleus-to-Cytoplasm ratio."
                alert_type = "error"
                risk_score = 70
            else: # Pro_B
                status_title = "🚨 BLOOD CANCER DETECTED: HIGH SEVERITY (MALIGNANT)"
                risk_level = "🔴 HIGH / AGGRESSIVE STAGE (Pro-B Primitive Blast)"
                severity_desc = "Critical - Highly primitive, undifferentiated blasts with aggressive expansion profile. Immediate hematology consultation required."
                alert_type = "error"
                risk_score = 95
            
            # Big Clear Diagnostic Banner
            if alert_type == "success":
                st.success(f"### {status_title}\n**Severity / Risk Level:** {risk_level}  \n**Model Confidence:** **{conf}%**")
            elif alert_type == "warning":
                st.warning(f"### {status_title}\n**Severity / Risk Level:** {risk_level}  \n**Model Confidence:** **{conf}%**")
            else:
                st.error(f"### {status_title}\n**Severity / Risk Level:** {risk_level}  \n**Model Confidence:** **{conf}%**")
            
            # Plain-Language Summary Box
            status_text = "POSITIVE (Blood Cancer Detected)" if is_cancer else "NEGATIVE (No Blood Cancer Detected - Safe)"
            next_action = "Routine health checkup / Normal" if not is_cancer else "Recommend Complete Blood Count (CBC) and Flow Cytometry confirmation with a Hematologist/Oncologist."
            
            st.markdown(f"""
            <div style="background-color: #f8f9fa; border-left: 5px solid {'#28a745' if not is_cancer else ('#ffc107' if subtype=='Early_Pre_B' else '#dc3545')}; padding: 12px 18px; border-radius: 6px; margin: 12px 0;">
                <h4 style="margin-top:0; color: #222;">📋 Diagnostic Assessment Summary:</h4>
                <p style="margin-bottom: 6px; font-size: 15px; color: #333;">
                    • <b>Blood Cancer Status:</b> <b>{status_text}</b><br>
                    • <b>Risk / Severity Level:</b> {risk_level}<br>
                    • <b>Biological Details:</b> {severity_desc}<br>
                    • <b>Recommended Action:</b> {next_action}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Visual Risk Meter
            st.write("**Disease Severity / Risk Meter:**")
            st.progress(risk_score / 100.0)
            
            st.write("**Subtype Probability Distribution:**")
            prob_cols = st.columns(4)
            for i, (k, v) in enumerate(res["probabilities"].items()):
                prob_cols[i].metric(k, f"{v}%")
                
            st.markdown("---")
            img_c1, img_c2 = st.columns(2)
            with img_c1:
                st.write("**Original Microscopic View**")
                st.image(img_to_eval, use_container_width=True)
            with img_c2:
                st.write("**Grad-CAM AI Attention Overlay**")
                st.image(res["overlay"], caption="Warm colors (red/orange) highlight cellular regions influencing the diagnosis", use_container_width=True)
        else:
            st.info("👈 Please upload a blood cell image or choose one of your uploaded samples to see the real-time AI diagnosis.")

# -----------------------------------------------------------------------------
# PAGE 2: DATASET AUDIT & EXPLORATION
# -----------------------------------------------------------------------------
elif page == "2. Microscopic Dataset Audit & Exploration":
    st.markdown('<p class="main-title">Blood Cells Cancer (ALL) Dataset Audit</p>', unsafe_allow_html=True)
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
    
    st.subheader("Class Distribution Chart")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Benign", "Early Pre-B", "Pre-B", "Pro-B"], [512, 979, 955, 796], color=['#2E8B57', '#B22222', '#DC143C', '#8B0000'])
    ax.set_ylabel("Number of Images")
    plt.tight_layout()
    st.pyplot(fig)

# -----------------------------------------------------------------------------
# PAGE 3: DEEP LEARNING BENCHMARK
# -----------------------------------------------------------------------------
elif page == "3. Deep Learning Benchmark & Performance":
    st.markdown('<p class="main-title">Deep Learning Benchmark Evaluation</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Evaluated on Unseen Test Cohort (487 Microscopic Images)</p>', unsafe_allow_html=True)
    
    metrics_csv = os.path.join(BASE_DIR, "results", "model_benchmark_metrics.csv")
    if os.path.exists(metrics_csv):
        df_bench = pd.read_csv(metrics_csv)
        st.dataframe(df_bench, use_container_width=True)
        
    c1, c2 = st.columns(2)
    with c1:
        cm_mn = os.path.join(BASE_DIR, "results", "cm_mobilenetv3_transfer_learning.png")
        if os.path.exists(cm_mn):
            st.image(cm_mn, caption="MobileNetV3 Confusion Matrix", use_container_width=True)
    with c2:
        cm_cnn = os.path.join(BASE_DIR, "results", "cm_custom_cnn.png")
        if os.path.exists(cm_cnn):
            st.image(cm_cnn, caption="Custom CNN Confusion Matrix", use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 4: EXPLAINABLE AI (GRAD-CAM ANALYSIS)
# -----------------------------------------------------------------------------
elif page == "4. Explainable AI (Grad-CAM Analysis)":
    st.markdown('<p class="main-title">Explainable AI (Grad-CAM Framework)</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Gradient-Weighted Class Activation Mapping for Transparent Pathology AI</p>', unsafe_allow_html=True)
    
    st.write("""
    Grad-CAM highlights the exact pixel regions in the microscopic blood cell that triggered the deep learning model's classification. 
    This enables pathologists to verify that the model is looking at the cell nucleus, chromatin structure, and cytoplasmic irregularities 
    rather than background staining artifacts.
    """)
    
    gradcam_dir = os.path.join(BASE_DIR, "results", "gradcam_samples")
    if os.path.exists(gradcam_dir):
        files = [f for f in os.listdir(gradcam_dir) if f.endswith(".png")]
        for f in files:
            st.image(os.path.join(gradcam_dir, f), caption=f"Grad-CAM Case: {f}", use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 5: RESPONSIBLE USE GUIDELINES
# -----------------------------------------------------------------------------
elif page == "5. Responsible Medical Use Guidelines":
    st.markdown('<p class="main-title">Clinical Limitations & Responsible Use</p>', unsafe_allow_html=True)
    st.warning("""
    ### ⚠️ Medical Disclaimer
    This software is an AI research decision-support prototype. It is NOT an autonomous medical diagnostic device. 
    Definitive confirmation of Acute Lymphoblastic Leukemia (ALL) requires flow cytometry immunophenotyping, cytogenetic testing, 
    and bone marrow aspiration evaluation by board-certified hematopathologists.
    """)
