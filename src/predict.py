import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, models
import numpy as np
from PIL import Image
import cv2

class BloodCellPredictor:
    def __init__(self, base_dir=None):
        if base_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.base_dir = base_dir
        self.models_dir = os.path.join(base_dir, "models")
        self.device = torch.device("cpu")
        
        with open(os.path.join(self.models_dir, "class_mapping.json"), "r") as f:
            self.class_map = json.load(f)
        self.classes = [cls for cls, _ in sorted(self.class_map.items(), key=lambda x: x[1])]
        
        self.model = models.mobilenet_v3_small(weights=None)
        in_feat = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_feat, len(self.classes))
        self.model.load_state_dict(torch.load(os.path.join(self.models_dir, "mobilenet_blood_cell.pth"), map_location=self.device))
        self.model.eval()
        
        self.target_layer = self.model.features[-1]
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)
        
        self.tf = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def _save_activation(self, module, input, output):
        self.activations = output
        
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def predict(self, image_path_or_pil):
        if isinstance(image_path_or_pil, str):
            pil_img = Image.open(image_path_or_pil).convert('RGB')
        else:
            pil_img = image_path_or_pil.convert('RGB')
            
        input_t = self.tf(pil_img).unsqueeze(0).to(self.device)
        
        # Forward
        output = self.model(input_t)
        probs = torch.softmax(output, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])
        
        # Backward for Grad-CAM
        self.model.zero_grad()
        loss = output[0, pred_idx]
        loss.backward()
        
        pooled_gradients = torch.mean(self.gradients.detach(), dim=[0, 2, 3])
        activations = self.activations[0].detach().clone()
        activations = activations * pooled_gradients[:, None, None]
            
        heatmap = torch.mean(activations, dim=0).squeeze().cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
            
        # Overlay
        img_cv = np.array(pil_img)
        h, w, _ = img_cv.shape
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.45 * heatmap_colored + 0.55 * img_cv)
        
        is_cancer = "Malignant" in pred_class
        prob_dict = {self.classes[i].replace("Malignant_", ""): round(float(probs[i]) * 100, 2) for i in range(len(self.classes))}
        
        return {
            "predicted_class": pred_class,
            "subtype_label": pred_class.replace("Malignant_", ""),
            "clinical_diagnosis": "Malignant (Leukemia Blast Detected)" if is_cancer else "Benign (Normal Non-Cancerous Cell)",
            "is_cancer": is_cancer,
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": prob_dict,
            "heatmap": heatmap,
            "overlay": overlay
        }

if __name__ == "__main__":
    predictor = BloodCellPredictor()
    # Test on desktop uploaded image
    test_p = r"C:\Users\A\Desktop\WBC.jpg"
    if os.path.exists(test_p):
        res = predictor.predict(test_p)
        print("\nPrediction Test:")
        print(f"  Diagnosis:  {res['clinical_diagnosis']}")
        print(f"  Subtype:    {res['subtype_label']}")
        print(f"  Confidence: {res['confidence_percentage']}%")
        print(f"  Probabilities: {res['probabilities']}")
