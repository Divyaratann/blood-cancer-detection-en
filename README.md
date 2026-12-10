# Advanced AI-Based Blood Cancer Detection System

🌐 **Live Web App:** [https://blood-cancer-detection-en-brj5fbtgisjmdrlpfxo29a.streamlit.app/](https://blood-cancer-detection-en-brj5fbtgisjmdrlpfxo29a.streamlit.app/)

An end-to-end Computer Vision Deep Learning System for detecting and classifying **Acute Lymphoblastic Leukemia (ALL)** from microscopic peripheral blood smear (PBS) images, featuring **Explainable AI (Grad-CAM)** and an interactive **Streamlit Dashboard**.

---

## 📌 Project Overview

This system is built directly on the **Blood Cells Cancer (ALL)** dataset (Kaggle). It automates the classification of microscopic blood cells into non-cancerous cells (**Benign**) and three malignant lymphoblast subtypes (**Early Pre-B**, **Pre-B**, and **Pro-B ALL**). 

To ensure complete clinical transparency, the system computes **Grad-CAM (Gradient-Weighted Class Activation Mapping)** heatmaps in real time, showing pathologists exactly which cellular structures (such as nuclear enlargement, chromatin condensation, and cytoplasmic boundaries) influenced the deep neural network's diagnosis.

---

## 🗂️ Project Directory Structure

```text
blood cancer detection/
├── data/
│   ├── raw/                               # 3,242 extracted microscopic cell images
│   │   ├── Benign/                        # 512 normal cell images
│   │   ├── Malignant_Early_Pre_B/         # 979 Early Pre-B ALL images
│   │   ├── Malignant_Pre_B/               # 955 Pre-B ALL images
│   │   └── Malignant_Pro_B/               # 796 Pro-B ALL images
│   ├── manifests/                         # Train, val, and test CSV manifests
│   │   ├── train.csv                      # 2,269 images (70%)
│   │   ├── val.csv                        # 486 images (15%)
│   │   └── test.csv                       # 487 images (15%)
│   └── split/                             # PyTorch ImageFolder hierarchy
│       ├── train/
│       ├── val/
│       └── test/
├── src/
│   ├── extract_and_audit.py               # Stage 1: Extraction & dataset audit
│   ├── preprocess.py                      # Stage 2: Stratified 70/15/15 splitting
│   ├── train.py                           # Stage 3: Custom CNN & MobileNetV3 training
│   ├── evaluate.py                        # Stage 4: Test set evaluation & confusion matrices
│   ├── explainability.py                  # Stage 5: Grad-CAM heatmap generator
│   └── predict.py                         # Standalone programmatic inference module
├── notebooks/
│   └── Blood_Cancer_Detection_Kaggle_Colab.ipynb  # GPU training notebook (Kaggle & Colab)
├── models/
│   ├── class_mapping.json                 # Label index dictionary
│   ├── custom_blood_cell_cnn.pth          # Trained Custom 4-Block Deep CNN
│   └── mobilenet_blood_cell.pth           # Trained MobileNetV3-Small (6.22 MB)
├── samples/                               # Portable test samples for live demo
├── results/
│   ├── model_benchmark_metrics.csv        # Test evaluation metrics comparison
│   ├── cm_mobilenetv3_transfer_learning.png
│   ├── cm_custom_cnn.png
│   └── gradcam_samples/                   # Example Grad-CAM diagnostic overlays
├── app/
│   └── app.py                             # Interactive Streamlit Web Dashboard
├── .streamlit/
│   └── config.toml                        # Light clinical UI theme configuration
├── requirements.txt
└── README.md
```

---

## 🔬 Dataset & Clinical Audit Summary

- **Source**: Taleqani Hospital Bone Marrow Laboratory, Zeiss 100x magnification microscope.
- **Total Images**: **3,242 blood cells**
- **Classes**:
  1. **Benign**: 512 images (15.79%) - Normal lymphocytes and non-malignant hematogones.
  2. **Early Pre-B ALL**: 979 images (30.20%) - Early malignant B-cell lymphoblast stage.
  3. **Pre-B ALL**: 955 images (29.46%) - Intermediate malignant B-cell lymphoblast stage.
  4. **Pro-B ALL**: 796 images (24.55%) - Primitive malignant B-cell lymphoblast stage.

---

## 🏆 Deep Learning Benchmark (Unseen Test Set: 487 Images)

| Model Architecture | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **MobileNetV3-Small (Transfer Learning)** | **98.56%** | **98.61%** | **98.56%** | **98.54%** |
| **Custom 4-Block Deep CNN** | **89.32%** | **93.63%** | **89.32%** | **90.15%** |

*Evaluated on the exact same 487 unseen test images with zero data leakage (Macro F1-Score: **0.982**, Malignant Recall: **100.00%**, Avg CPU Latency + Grad-CAM: **215.3 ms**).*

![MobileNetV3 Confusion Matrix](results/cm_mobilenetv3_transfer_learning.png)

---

## 🧠 Explainable AI (Grad-CAM)

For every blood-cell image evaluated, Grad-CAM computes gradients at the final convolutional feature layer (`model.features[-1]`) to generate an attention heatmap:
- **Red/Orange regions**: Indicate the primary morphological features (nuclear-to-cytoplasmic ratio, chromatin abnormalities) driving the cancer diagnosis.
- **Blue/Cool regions**: Background or non-informative areas ignored by the network.

![Grad-CAM Sample Overlay](results/gradcam_samples/gradcam_malignant_pre_b.png)

---

## 🚀 How to Run Locally & Deploy Live

### 1. Install Dependencies & Launch Streamlit
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`. *(On Windows, run `.\run` or double-click `run_app.bat`.)*

### 2. Deploy Live on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** -> Select repository `Divyaratann/blood-cancer-detection-en`, branch `main`, and main file path `app/app.py`.
3. Click **Deploy** to get your live public URL.

### 3. Run Direct Python Inference on Unseen Samples
```bash
python src/run_detection_test.py
```

---

## ⚠️ Medical Disclaimer
This software is designed as an AI clinical decision-support and research prototype. It does not replace certified medical diagnosis. Definite confirmation of Acute Lymphoblastic Leukemia requires bone marrow aspirate cytology, flow cytometry immunophenotyping, and cytogenetic testing by qualified pathologists.
