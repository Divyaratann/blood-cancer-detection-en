import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
        
    def _save_activation(self, module, input, output):
        self.activations = output
        
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = int(torch.argmax(output, dim=1).item())
            
        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward()
        
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0]
        
        for i in range(activations.size(0)):
            activations[i, :, :] *= pooled_gradients[i]
            
        heatmap = torch.mean(activations, dim=0).squeeze().detach().cpu().numpy()
        heatmap = np.maximum(heatmap, 0) # ReLU
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        return heatmap, class_idx, probs

def overlay_heatmap(pil_image, heatmap, alpha=0.45):
    img_cv = np.array(pil_image.convert('RGB'))
    h, w, _ = img_cv.shape
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(alpha * heatmap_colored + (1 - alpha) * img_cv)
    return overlay

def generate_benchmark_gradcams():
    print("=" * 70)
    print("STAGE 5: EXPLAINABLE AI (GRAD-CAM) GENERATION")
    print("=" * 70)
    
    device = torch.device("cpu")
    models_dir = r"D:\blood cancer detection\models"
    output_dir = r"D:\blood cancer detection\results\gradcam_samples"
    test_dir = r"D:\blood cancer detection\data\split\test"
    os.makedirs(output_dir, exist_ok=True)
    
    classes = ["Benign", "Malignant_Early_Pre_B", "Malignant_Pre_B", "Malignant_Pro_B"]
    
    mobilenet = models.mobilenet_v3_small(weights=None)
    in_feat = mobilenet.classifier[3].in_features
    mobilenet.classifier[3] = nn.Linear(in_feat, len(classes))
    mobilenet.load_state_dict(torch.load(os.path.join(models_dir, "mobilenet_blood_cell.pth"), map_location=device))
    mobilenet.to(device)
    
    gradcam = GradCAM(mobilenet, mobilenet.features[-1])
    
    tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    for cls in classes:
        cls_folder = os.path.join(test_dir, cls)
        img_name = os.listdir(cls_folder)[0]
        img_path = os.path.join(cls_folder, img_name)
        
        pil_img = Image.open(img_path).convert('RGB')
        input_t = tf(pil_img).unsqueeze(0).to(device)
        
        heatmap, pred_idx, probs = gradcam.generate(input_t)
        overlay = overlay_heatmap(pil_img, heatmap)
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(pil_img)
        axes[0].set_title(f"Original Cell Image\nGround Truth: {cls.replace('Malignant_', '')}", fontsize=10, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title("Grad-CAM Activation Map", fontsize=10, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(overlay)
        axes[2].set_title(f"Clinical AI Overlay\nPredicted: {classes[pred_idx].replace('Malignant_', '')} ({probs[pred_idx]*100:.1f}%)", fontsize=10, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        save_p = os.path.join(output_dir, f"gradcam_{cls.lower()}.png")
        plt.savefig(save_p, dpi=300)
        plt.close()
        print(f"[SUCCESS] Saved Grad-CAM for {cls} to {save_p}")
        
    print("=" * 70)

if __name__ == "__main__":
    generate_benchmark_gradcams()
