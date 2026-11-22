import os
import sys
import json
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import BloodCellCNN

def evaluate():
    print("=" * 70)
    print("STAGE 4: ADVANCED FAIR EVALUATION ON UNSEEN TEST COHORT (487 IMAGES)")
    print("=" * 70)
    
    split_dir = r"D:\blood cancer detection\data\split"
    models_dir = r"D:\blood cancer detection\models"
    results_dir = r"D:\blood cancer detection\results"
    os.makedirs(results_dir, exist_ok=True)
    
    device = torch.device("cpu")
    
    test_tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_ds = datasets.ImageFolder(os.path.join(split_dir, "test"), transform=test_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    classes = test_ds.classes
    
    # 1. Custom CNN
    custom_cnn = BloodCellCNN(num_classes=len(classes)).to(device)
    custom_cnn.load_state_dict(torch.load(os.path.join(models_dir, "custom_blood_cell_cnn.pth"), map_location=device))
    custom_cnn.eval()
    
    # 2. MobileNetV3
    mobilenet = models.mobilenet_v3_small(weights=None)
    in_feat = mobilenet.classifier[3].in_features
    mobilenet.classifier[3] = nn.Linear(in_feat, len(classes))
    mobilenet.load_state_dict(torch.load(os.path.join(models_dir, "mobilenet_blood_cell.pth"), map_location=device))
    mobilenet = mobilenet.to(device)
    mobilenet.eval()
    
    models_dict = {
        "Custom CNN": custom_cnn,
        "MobileNetV3 (Transfer Learning)": mobilenet
    }
    
    results = []
    
    for name, model in models_dict.items():
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for imgs, lbls in test_loader:
                imgs = imgs.to(device)
                out = model(imgs)
                _, preds = torch.max(out, 1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(lbls.numpy())
                
        acc = accuracy_score(all_targets, all_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted', zero_division=0)
        
        results.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "Weighted Precision": round(prec * 100, 2),
            "Weighted Recall": round(rec * 100, 2),
            "Weighted F1-Score": round(f1 * 100, 2)
        })
        
        print(f"\n--> {name} Test Set Evaluation:")
        print(f"    Accuracy:  {acc*100:.2f}%")
        print(f"    Precision: {prec*100:.2f}%")
        print(f"    Recall:    {rec*100:.2f}%")
        print(f"    F1-Score:  {f1*100:.2f}%")
        
        # Confusion Matrix
        cm = confusion_matrix(all_targets, all_preds)
        plt.figure(figsize=(7, 6))
        clean_labels = [c.replace("Malignant_", "") for c in classes]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clean_labels, yticklabels=clean_labels)
        plt.title(f"Confusion Matrix: {name} (Test Set)", fontsize=12, fontweight='bold')
        plt.xlabel("Predicted Class")
        plt.ylabel("True Pathologist Ground Truth")
        plt.tight_layout()
        cm_filename = f"cm_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png"
        cm_save_path = os.path.join(results_dir, cm_filename)
        plt.savefig(cm_save_path, dpi=300)
        plt.close()
        print(f"    Saved confusion matrix to {cm_save_path}")
        
    df_metrics = pd.DataFrame(results)
    csv_path = os.path.join(results_dir, "model_benchmark_metrics.csv")
    df_metrics.to_csv(csv_path, index=False)
    print(f"\n[SUCCESS] Benchmark summary saved to {csv_path}")
    print("=" * 70)

if __name__ == "__main__":
    evaluate()
