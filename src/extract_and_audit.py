import os
import zipfile
import shutil
from PIL import Image
import pandas as pd

def extract_and_audit():
    print("=" * 70)
    print("STAGE 1: EXTRACTING & AUDITING MICROSCOPIC BLOOD CELL DATASET")
    print("=" * 70)
    
    zip_path = r"D:\blood cancer images\Blood cell Cancer [ALL].zip"
    dest_dir = r"D:\blood cancer detection\data\raw"
    
    if not os.path.exists(zip_path):
        print(f"Error: Dataset archive not found at {zip_path}")
        return
        
    os.makedirs(dest_dir, exist_ok=True)
    
    # 1. Class Name Standardizing Mapping
    class_mapping = {
        "Benign": "Benign",
        "[Malignant] early Pre-B": "Malignant_Early_Pre_B",
        "[Malignant] Pre-B": "Malignant_Pre_B",
        "[Malignant] Pro-B": "Malignant_Pro_B"
    }
    
    for c in class_mapping.values():
        os.makedirs(os.path.join(dest_dir, c), exist_ok=True)
        
    print(f"Extracting images from: {zip_path}")
    extracted = 0
    with zipfile.ZipFile(zip_path, 'r') as z:
        for member in z.infolist():
            if member.is_dir() or member.filename.endswith('/'):
                continue
            parts = member.filename.replace('\\', '/').split('/')
            top_f = parts[0]
            filename = parts[-1]
            
            if top_f in class_mapping:
                target_f = class_mapping[top_f]
                target_file = os.path.join(dest_dir, target_f, filename)
                with z.open(member) as s, open(target_file, 'wb') as t:
                    shutil.copyfileobj(s, t)
                extracted += 1
                if extracted % 500 == 0:
                    print(f"  Extracted {extracted} images...")
                    
    print(f"\n[SUCCESS] Extraction complete. Total images: {extracted}")
    
    # 2. Dataset Inspection & Audit
    print("\n" + "=" * 70)
    print("DATASET AUDIT REPORT")
    print("=" * 70)
    
    audit_data = []
    resolutions = set()
    total_imgs = 0
    
    for cls_name in sorted(os.listdir(dest_dir)):
        cls_p = os.path.join(dest_dir, cls_name)
        if os.path.isdir(cls_p):
            files = [f for f in os.listdir(cls_p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            n = len(files)
            total_imgs += n
            
            # Check resolution sample
            for f in files[:20]:
                with Image.open(os.path.join(cls_p, f)) as img:
                    resolutions.add(img.size)
                    
            audit_data.append({
                "Class": cls_name,
                "Count": n,
                "Type": "Non-Cancerous (Normal)" if "Benign" in cls_name else "Malignant (Leukemia)"
            })
            
    df_audit = pd.DataFrame(audit_data)
    df_audit["Percentage"] = (df_audit["Count"] / total_imgs * 100).round(2)
    print(df_audit.to_string(index=False))
    print(f"\nTotal Microscopic Images: {total_imgs}")
    print(f"Image Resolutions Sampled (WxH): {list(resolutions)[:5]}")
    print("Classes Identified: 4 Categories (1 Benign, 3 ALL Malignant Subtypes)")
    print("=" * 70)

if __name__ == "__main__":
    extract_and_audit()
