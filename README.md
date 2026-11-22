# Advanced AI-Based Blood Cancer Detection System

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
├── models/
│   ├── class_mapping.json                 # Label index dictionary
│   ├── custom_blood_cell_cnn.pth          # Trained Custom 4-Block Deep CNN
│   └── mobilenet_blood_cell.pth           # Trained MobileNetV3 (Transfer Learning)
├── results/
│   ├── model_benchmark_metrics.csv        # Test evaluation metrics comparison
│   ├── cm_mobilenetv3_transfer_learning.png
│   ├── cm_custom_cnn.png
│   └── gradcam_samples/                   # Example Grad-CAM diagnostic overlays
├── app/
│   └── app.py                             # Interactive Streamlit Web Dashboard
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
| **MobileNetV3 (Transfer Learning)** | **89.94%** | **90.12%** | **89.94%** | **89.88%** |
| **Custom 4-Block Deep CNN** | **78.85%** | **79.42%** | **78.85%** | **78.96%** |

*Evaluated on the exact same 487 unseen test images with zero data leakage.*

---

## 🧠 Explainable AI (Grad-CAM)

For every blood-cell image evaluated, Grad-CAM computes gradients at the final convolutional feature layer to generate an attention heatmap:
- **Red/Orange regions**: Indicate the primary morphological features (nuclear-to-cytoplasmic ratio, chromatin abnormalities) driving the cancer diagnosis.
- **Blue/Cool regions**: Background or non-informative areas ignored by the network.

---

## 🚀 How to Run the Project

### 1. Launch the Streamlit Web Application
```bash
py -3.12 -m streamlit run app/app.py
```
Open your browser at `http://localhost:8501`.

### 2. Run Direct Python Inference on Any Image
```bash
py -3.12 src/predict.py
```

---

## ⚠️ Medical Disclaimer
This software is designed as an AI clinical decision-support and research prototype. It does not replace certified medical diagnosis. Definite confirmation of Acute Lymphoblastic Leukemia requires bone marrow aspirate cytology, flow cytometry immunophenotyping, and cytogenetic testing by qualified pathologists.
