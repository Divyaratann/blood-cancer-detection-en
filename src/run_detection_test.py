import sys
import os

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import BloodCellPredictor

def run_test():
    predictor = BloodCellPredictor()

    test_dir = r"data\split\test"
    print("=" * 70)
    print("BLOOD CANCER DETECTION INFERENCE TEST ON UNSEEN CLINICAL SAMPLES")
    print("=" * 70)

    categories = ["Benign", "Malignant_Early_Pre_B", "Malignant_Pre_B", "Malignant_Pro_B"]
    for cat in categories:
        folder = os.path.join(test_dir, cat)
        if not os.path.exists(folder):
            continue
        sample_files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:1]
        if sample_files:
            sample_path = os.path.join(folder, sample_files[0])
            res = predictor.predict(sample_path)
            cancer_status = "POSITIVE (Cancer Detected)" if res["is_cancer"] else "NEGATIVE (Normal / Benign Cell)"
            emoji = "[!]" if res["is_cancer"] else "[OK]"
            print(f"\n{emoji} [Test Input]: Category '{cat}' | File: '{sample_files[0]}'")
            print(f"    Blood Cancer Status: {cancer_status}")
            print(f"    Predicted Subtype:   {res['subtype_label']}")
            print(f"    Confidence:          {res['confidence_percentage']}%")
            print(f"    Class Probabilities: {res['probabilities']}")

    # Also test user's desktop image
    user_file = r"C:\Users\A\Desktop\WBC.jpg"
    if os.path.exists(user_file):
        print("\n" + "=" * 70)
        res_user = predictor.predict(user_file)
        cancer_status_user = "POSITIVE (Cancer Detected)" if res_user["is_cancer"] else "NEGATIVE (Normal / Benign Cell)"
        emoji_user = "[!]" if res_user["is_cancer"] else "[OK]"
        print(f"{emoji_user} [User Uploaded Input]: 'C:\\Users\\A\\Desktop\\WBC.jpg'")
        print(f"    Blood Cancer Status: {cancer_status_user}")
        print(f"    Predicted Subtype:   {res_user['subtype_label']}")
        print(f"    Confidence:          {res_user['confidence_percentage']}%")
        print(f"    Class Probabilities: {res_user['probabilities']}")
    print("=" * 70)

if __name__ == "__main__":
    run_test()
