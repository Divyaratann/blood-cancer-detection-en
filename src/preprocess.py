import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

def create_stratified_splits():
    print("=" * 70)
    print("STAGE 2: STRATIFIED SPLITTING (70% TRAIN / 15% VAL / 15% TEST)")
    print("=" * 70)
    
    raw_dir = r"D:\blood cancer detection\data\raw"
    split_dir = r"D:\blood cancer detection\data\split"
    manifests_dir = r"D:\blood cancer detection\data\manifests"
    
    os.makedirs(manifests_dir, exist_ok=True)
    
    records = []
    for cls in sorted(os.listdir(raw_dir)):
        cls_p = os.path.join(raw_dir, cls)
        if os.path.isdir(cls_p):
            files = [f for f in os.listdir(cls_p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            for f in files:
                records.append({
                    "filename": f,
                    "filepath": os.path.join(cls_p, f),
                    "label": cls
                })
                
    df = pd.DataFrame(records)
    print(f"Total Images: {len(df)}")
    
    # Stratified split: Train (70%) and Temp (30%)
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df['label'])
    # Split Temp into Val (15%) and Test (15%)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df['label'])
    
    print(f"Training Cohort:   {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Validation Cohort: {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Testing Cohort:    {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
    
    train_df.to_csv(os.path.join(manifests_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(manifests_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(manifests_dir, "test.csv"), index=False)
    
    # Organize PyTorch directory structure
    for split_name, subset in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for _, row in subset.iterrows():
            dest_folder = os.path.join(split_dir, split_name, row['label'])
            os.makedirs(dest_folder, exist_ok=True)
            dest_file = os.path.join(dest_folder, row['filename'])
            if not os.path.exists(dest_file):
                shutil.copy2(row['filepath'], dest_file)
                
    print(f"[SUCCESS] Dataset prepared in {split_dir}")
    print("=" * 70)

if __name__ == "__main__":
    create_stratified_splits()
