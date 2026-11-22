import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# 1. Custom Deep Convolutional Neural Network
class BloodCellCNN(nn.Module):
    def __init__(self, num_classes=4):
        super(BloodCellCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def get_loaders(split_dir, batch_size=32, img_size=128):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_ds = datasets.ImageFolder(os.path.join(split_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(split_dir, "val"), transform=val_test_tf)
    test_ds = datasets.ImageFolder(os.path.join(split_dir, "test"), transform=val_test_tf)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, test_loader, train_ds.classes

def train_models():
    print("=" * 70)
    print("STAGE 3: DEEP LEARNING MODEL TRAINING (CUSTOM CNN & MOBILENETV3)")
    print("=" * 70)
    
    split_dir = r"D:\blood cancer detection\data\split"
    models_dir = r"D:\blood cancer detection\models"
    os.makedirs(models_dir, exist_ok=True)
    
    device = torch.device("cpu")
    print(f"Hardware Compute Device: {device}")
    
    train_loader, val_loader, test_loader, classes = get_loaders(split_dir, batch_size=32, img_size=128)
    print(f"Classes ({len(classes)}): {classes}")
    
    # Save class mapping
    class_map = {cls: idx for idx, cls in enumerate(classes)}
    with open(os.path.join(models_dir, "class_mapping.json"), "w") as f:
        json.dump(class_map, f, indent=4)
        
    criterion = nn.CrossEntropyLoss()
    epochs = 4
    
    # --- MODEL 1: Custom Deep CNN ---
    print("\n--> Training Model 1: Custom Deep CNN...")
    custom_model = BloodCellCNN(num_classes=len(classes)).to(device)
    opt_cnn = optim.AdamW(custom_model.parameters(), lr=0.001, weight_decay=1e-4)
    
    for epoch in range(epochs):
        custom_model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            opt_cnn.zero_grad()
            out = custom_model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            opt_cnn.step()
            
            running_loss += loss.item() * imgs.size(0)
            _, preds = out.max(1)
            total += lbls.size(0)
            correct += preds.eq(lbls).sum().item()
            
        train_acc = correct / total * 100
        
        # Validation
        custom_model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                out = custom_model(imgs)
                val_loss += criterion(out, lbls).item() * imgs.size(0)
                _, preds = out.max(1)
                val_total += lbls.size(0)
                val_correct += preds.eq(lbls).sum().item()
                
        val_acc = val_correct / val_total * 100
        print(f"  Epoch {epoch+1}/{epochs} - Train Loss: {running_loss/total:.4f}, Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
    torch.save(custom_model.state_dict(), os.path.join(models_dir, "custom_blood_cell_cnn.pth"))
    print(f"[SUCCESS] Custom CNN saved to models/custom_blood_cell_cnn.pth")
    
    # --- MODEL 2: MobileNetV3 (Transfer Learning) ---
    print("\n--> Training Model 2: MobileNetV3 (Transfer Learning)...")
    mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    in_feat = mobilenet.classifier[3].in_features
    mobilenet.classifier[3] = nn.Linear(in_feat, len(classes))
    mobilenet = mobilenet.to(device)
    
    opt_mn = optim.AdamW(mobilenet.parameters(), lr=0.0005, weight_decay=1e-4)
    for epoch in range(epochs):
        mobilenet.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            opt_mn.zero_grad()
            out = mobilenet(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            opt_mn.step()
            
            running_loss += loss.item() * imgs.size(0)
            _, preds = out.max(1)
            total += lbls.size(0)
            correct += preds.eq(lbls).sum().item()
            
        print(f"  Epoch {epoch+1}/{epochs} - Train Loss: {running_loss/total:.4f}, Acc: {correct/total*100:.2f}%")
        
    torch.save(mobilenet.state_dict(), os.path.join(models_dir, "mobilenet_blood_cell.pth"))
    print(f"[SUCCESS] MobileNetV3 saved to models/mobilenet_blood_cell.pth")
    print("=" * 70)

if __name__ == "__main__":
    train_models()
