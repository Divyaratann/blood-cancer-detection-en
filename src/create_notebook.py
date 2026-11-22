import json
import os

def generate_jupyter_notebook():
    notebook_path = r"D:\blood cancer detection\notebooks\Blood_Cancer_Detection_Kaggle_Colab.ipynb"
    os.makedirs(os.path.dirname(notebook_path), exist_ok=True)
    
    cells = []
    
    def add_md(text):
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        })
        
    def add_code(code):
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.strip().split("\n")]
        })
        
    # Title & Introduction
    add_md("""# 🩸 Advanced AI-Based Blood Cancer Detection System (ALL)
### Using Deep Learning, Transfer Learning, and Explainable AI (Grad-CAM)
**Optimized for Kaggle GPU (T4 x 2) & Google Colab**

This notebook is an end-to-end medical computer vision pipeline for detecting **Acute Lymphoblastic Leukemia (ALL)** from microscopic blood cell images.
It classifies blood cells into **4 categories**:
1. **Benign**: Normal, non-cancerous cells / hematogones
2. **Early Pre-B ALL**: Early malignant B-cell lymphoblast stage
3. **Pre-B ALL**: Intermediate malignant B-cell lymphoblast stage
4. **Pro-B ALL**: Primitive malignant B-cell lymphoblast stage

---
### 🛠️ Hardware Requirements:
Make sure **GPU acceleration** is enabled:
- **On Kaggle**: Right sidebar -> *Settings* -> *Accelerator* -> Choose **GPU T4 x 2** or **P100**.
- **On Google Colab**: *Runtime* -> *Change runtime type* -> Choose **T4 GPU**.""")

    # Cell 1: Environment & GPU Setup
    add_md("## 1. Environment & GPU Verification")
    add_code("""import os
import glob
import time
import json
import shutil
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# Set random seeds for exact reproducibility
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(42)

# Check Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using Device: {device}")
if torch.cuda.is_available():
    print(f"🔥 GPU Device Name: {torch.cuda.get_device_name(0)}")
    print(f"💾 Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("⚠️ Warning: Running on CPU. Please enable GPU in notebook settings for 10x faster training!")""")

    # Cell 2: Dataset Path Auto-Detection
    add_md("## 2. Dataset Path Auto-Detection (Kaggle & Colab)")
    add_code("""# Automatically find the dataset whether running on Kaggle, Google Colab, or Local
def detect_dataset_path():
    kaggle_paths = [
        "/kaggle/input/blood-cell-cancer-all-4class",
        "/kaggle/input/blood-cells-cancer-all",
        "/kaggle/input/blood-cells-cancer"
    ]
    for p in kaggle_paths:
        if os.path.exists(p):
            return p
            
    # Check current directory or subdirectories
    for root, dirs, files in os.walk("."):
        if any("Benign" in d for d in dirs):
            return root
            
    # Default for Kaggle
    if os.path.exists("/kaggle/input"):
        inputs = os.listdir("/kaggle/input")
        if inputs:
            return os.path.join("/kaggle/input", inputs[0])
            
    return "./data"

DATA_ROOT = detect_dataset_path()
print(f"📁 Dataset Root Directory: {DATA_ROOT}")
print(f"Contents: {os.listdir(DATA_ROOT) if os.path.exists(DATA_ROOT) else 'Directory not found'}")""")

    # Cell 3: Dataset Inspection & EDA
    add_md("## 3. Dataset Inspection & Exploratory Visualization")
    add_code("""# Scan and catalog all images
all_image_paths = []
all_labels = []

# Support both raw subfolders and nested subfolders
for root, dirs, files in os.walk(DATA_ROOT):
    for file in files:
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            parent_folder = os.path.basename(root)
            # Map clean class names
            if "benign" in parent_folder.lower():
                clean_cls = "Benign"
            elif "early" in parent_folder.lower():
                clean_cls = "Early_Pre_B"
            elif "pro" in parent_folder.lower():
                clean_cls = "Pro_B"
            elif "pre" in parent_folder.lower():
                clean_cls = "Pre_B"
            else:
                clean_cls = parent_folder
                
            all_image_paths.append(os.path.join(root, file))
            all_labels.append(clean_cls)

df_all = pd.DataFrame({"filepath": all_image_paths, "label": all_labels})
print(f"Total Images Found: {len(df_all)}")
print("Class Distribution:")
print(df_all['label'].value_counts())

# Plot Distribution
plt.figure(figsize=(7, 3.5))
sns.countplot(data=df_all, x='label', palette='viridis', order=sorted(df_all['label'].unique()))
plt.title("Blood Cell Class Distribution", fontsize=12, fontweight='bold')
plt.xlabel("Diagnostic Class")
plt.ylabel("Image Count")
plt.grid(True, alpha=0.3)
plt.show()""")

    # Cell 4: Sample Gallery
    add_md("## 4. Visualizing Sample Microscopic Blood Cells")
    add_code("""# Display representative samples of each blood cell category
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
classes = sorted(df_all['label'].unique())

for i, cls in enumerate(classes):
    sample_row = df_all[df_all['label'] == cls].iloc[0]
    img = Image.open(sample_row['filepath']).convert('RGB')
    axes[i].imshow(img)
    axes[i].set_title(f"Class: {cls}\\n{img.size[0]}x{img.size[1]} px", fontsize=11, fontweight='bold')
    axes[i].axis('off')

plt.tight_layout()
plt.show()""")

    # Cell 5: Stratified Train / Val / Test Split
    add_md("## 5. Stratified Data Splitting (70% Train, 15% Val, 15% Test)")
    add_code("""# 1. Stratified Split (Zero Data Leakage)
train_df, temp_df = train_test_split(df_all, test_size=0.30, random_state=42, stratify=df_all['label'])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df['label'])

print(f"Train Set: {len(train_df)} images ({len(train_df)/len(df_all)*100:.1f}%)")
print(f"Val Set:   {len(val_df)} images ({len(val_df)/len(df_all)*100:.1f}%)")
print(f"Test Set:  {len(test_df)} images ({len(test_df)/len(df_all)*100:.1f}%)")

# Label Encoding
class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
print(f"Class Mapping: {class_to_idx}")

# PyTorch Custom Dataset
class BloodCellDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['filepath']).convert('RGB')
        label = class_to_idx[row['label']]
        
        if self.transform:
            img = self.transform(img)
            
        return img, label

# Data Augmentation & Normalization
IMG_SIZE = 128
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=25),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_test_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# DataLoaders (Optimized with pin_memory on GPU)
BATCH_SIZE = 32
train_loader = DataLoader(BloodCellDataset(train_df, train_transforms), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_loader = DataLoader(BloodCellDataset(val_df, val_test_transforms), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
test_loader = DataLoader(BloodCellDataset(test_df, val_test_transforms), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
print("DataLoaders successfully configured!")""")

    # Cell 6: Model Architectures (Custom CNN & ResNet50 / MobileNetV3)
    add_md("## 6. Model Architectures: Custom CNN & Pretrained MobileNetV3")
    add_code("""# Architecture 1: Custom Deep CNN
class BloodCellCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(BloodCellCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2, 2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.ReLU(True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

# Architecture 2: Pretrained Transfer Learning (MobileNetV3)
def build_mobilenet(num_classes=4):
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model

print("Architectures defined successfully.")""")

    # Cell 7: Training Engine with GPU Acceleration
    add_md("## 7. High-Performance GPU Training Engine")
    add_code("""def train_model(model, model_name, train_loader, val_loader, epochs=6, lr=0.0005):
    print(f"\\n{'='*60}\\n🚀 Training {model_name} on {device}...\\n{'='*60}")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    start_time = time.time()
    
    for epoch in range(epochs):
        # Training Phase
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += preds.eq(labels).sum().item()
            
        train_loss = running_loss / total
        train_acc = correct / total * 100
        
        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                val_total += labels.size(0)
                val_correct += preds.eq(labels).sum().item()
                
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total * 100
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch [{epoch+1:02d}/{epochs:02d}] - Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
    total_time = time.time() - start_time
    print(f"✅ Training completed in {total_time:.2f} seconds!")
    return model, history

# Train Custom CNN
custom_cnn, custom_hist = train_model(BloodCellCNN(num_classes=len(classes)), "Custom CNN", train_loader, val_loader, epochs=6, lr=0.001)

# Train MobileNetV3 (Transfer Learning)
mobilenet_model, mobilenet_hist = train_model(build_mobilenet(num_classes=len(classes)), "MobileNetV3 (Transfer Learning)", train_loader, val_loader, epochs=6, lr=0.0004)""")

    # Cell 8: Learning Curves
    add_md("## 8. Learning Curves & Training Dynamics")
    add_code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# Accuracy curves
axes[0].plot(custom_hist['val_acc'], label='Custom CNN (Val Acc)', lw=2)
axes[0].plot(mobilenet_hist['val_acc'], label='MobileNetV3 (Val Acc)', lw=2)
axes[0].set_title("Validation Accuracy per Epoch", fontsize=12, fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss curves
axes[1].plot(custom_hist['val_loss'], label='Custom CNN (Val Loss)', lw=2)
axes[1].plot(mobilenet_hist['val_loss'], label='MobileNetV3 (Val Loss)', lw=2)
axes[1].set_title("Validation Loss per Epoch", fontsize=12, fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()""")

    # Cell 9: Evaluation on Unseen Test Cohort
    add_md("## 9. Advanced Model Evaluation on Unseen Test Cohort")
    add_code("""def evaluate_on_test(model, name, loader):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            
    acc = accuracy_score(all_targets, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
    
    print(f"\\n{'='*60}\\n📊 {name} Test Set Evaluation Results:\\n{'='*60}")
    print(f"Accuracy:           {acc * 100:.2f}%")
    print(f"Weighted Precision: {prec * 100:.2f}%")
    print(f"Weighted Recall:    {rec * 100:.2f}%")
    print(f"Weighted F1-Score:  {f1 * 100:.2f}%")
    print(\"\\nClassification Report:\\n\", classification_report(all_targets, all_preds, target_names=classes))
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix: {name}", fontsize=11, fontweight='bold')
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.show()
    return acc, prec, rec, f1

cnn_acc, cnn_p, cnn_r, cnn_f1 = evaluate_on_test(custom_cnn, "Custom CNN", test_loader)
mn_acc, mn_p, mn_r, mn_f1 = evaluate_on_test(mobilenet_model, "MobileNetV3", test_loader)""")

    # Cell 10: Explainable AI with Grad-CAM
    add_md("## 10. Explainable AI: Grad-CAM Cellular Attention Heatmaps")
    add_code("""class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(lambda m, i, o: setattr(self, 'activations', o))
        self.target_layer.register_full_backward_hook(lambda m, gi, go: setattr(self, 'gradients', go[0]))
        
    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(torch.argmax(output, dim=1).item())
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0]
        for i in range(activations.size(0)):
            activations[i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(activations, dim=0).squeeze().detach().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return heatmap, class_idx, probs

# Instantiate Grad-CAM on MobileNetV3's final feature extraction block
gradcam = GradCAM(mobilenet_model, mobilenet_model.features[-1])

# Visualize Grad-CAM on one sample of each test category
fig, axes = plt.subplots(len(classes), 3, figsize=(12, 3.8 * len(classes)))

for idx, cls in enumerate(classes):
    sample_file = test_df[test_df['label'] == cls].iloc[0]['filepath']
    pil_img = Image.open(sample_file).convert('RGB')
    input_t = val_test_transforms(pil_img).unsqueeze(0).to(device)
    
    heatmap, pred_idx, probs = gradcam.generate(input_t)
    
    # Overlay heatmap onto cell image
    img_cv = np.array(pil_img)
    h, w, _ = img_cv.shape
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.45 * heatmap_colored + 0.55 * img_cv)
    
    axes[idx, 0].imshow(pil_img)
    axes[idx, 0].set_title(f"True: {cls}", fontsize=10, fontweight='bold')
    axes[idx, 0].axis('off')
    
    axes[idx, 1].imshow(heatmap, cmap='jet')
    axes[idx, 1].set_title("Grad-CAM Attention", fontsize=10, fontweight='bold')
    axes[idx, 1].axis('off')
    
    axes[idx, 2].imshow(overlay)
    axes[idx, 2].set_title(f"Predicted: {idx_to_class[pred_idx]} ({probs[pred_idx]*100:.1f}%)", fontsize=10, fontweight='bold')
    axes[idx, 2].axis('off')

plt.tight_layout()
plt.show()""")

    # Cell 11: Export Model Weights
    add_md("## 11. Save Trained Model Weights for Local Streamlit Dashboard")
    add_code("""# Save the model weights so you can download them and run them in your local Streamlit app
os.makedirs("saved_models", exist_ok=True)
torch.save(mobilenet_model.state_dict(), "saved_models/mobilenet_blood_cell.pth")
torch.save(custom_cnn.state_dict(), "saved_models/custom_blood_cell_cnn.pth")

with open("saved_models/class_mapping.json", "w") as f:
    json.dump(class_to_idx, f, indent=4)

print("🎉 Model weights successfully exported to 'saved_models/' folder!")
print("Files ready for download:")
for f in os.listdir("saved_models"):
    print(f"  * saved_models/{f}")""")

    notebook_data = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.12.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(notebook_data, f, indent=2)
        
    print(f"[SUCCESS] Notebook successfully generated at: {notebook_path}")

if __name__ == "__main__":
    generate_jupyter_notebook()
