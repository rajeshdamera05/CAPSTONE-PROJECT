# %% [markdown]
# # ArecaGrade — Google Colab MobileNetV2 Training & Evaluation Pipeline
#
# Run this notebook/script in Google Colab to:
# 1. Upload your `arecanut_dataset.zip`
# 2. Audit image integrity, duplicates, missing labels, and class imbalance
# 3. Create leakage-free stratified train / validation / test splits
# 4. Train a MobileNetV2 transfer learning classifier (augmentation on training split only)
# 5. Evaluate strictly on the held-out test set (confusion matrix, precision, recall, F1)
# 6. Export `arecagrade_mobilenetv2.keras`, `class_metadata.json`, `training_history.json`, and `evaluation_report.json`

# %%
# Step 1: Install required packages (if running in Google Colab)
# !pip install -q tensorflow opencv-python-headless scikit-learn pandas numpy pillow matplotlib seaborn fastapi uvicorn python-multipart

import json
import os
from pathlib import Path

# %%
# Step 2: Upload your ZIP dataset in Google Colab
# from google.colab import files
# uploaded = files.upload()
# zip_filename = list(uploaded.keys())[0]

ZIP_PATH = "./arecanut_dataset.zip"  # Update to your uploaded ZIP filename
EXTRACT_DIR = "./dataset_raw"
ARTIFACTS_DIR = "./artifacts"

# %%
# Step 3: Inspect & Audit Dataset (Detect duplicates, corrupted images, missing labels, imbalance)
from prepare_dataset import audit_and_prepare_dataset, extract_zip_dataset

if os.path.exists(ZIP_PATH):
    extract_zip_dataset(ZIP_PATH, EXTRACT_DIR)
    audit = audit_and_prepare_dataset(EXTRACT_DIR, ARTIFACTS_DIR, min_samples_per_class=30)
    print("=== DATASET AUDIT REPORT ===")
    print(json.dumps(audit, indent=2))
else:
    print(f"Dataset ZIP not found at {ZIP_PATH}. Upload your ZIP file first.")
    audit = None

# %%
# Step 4: Train MobileNetV2 Transfer Learning Model (Only if sufficient labelled data exists)
from train_model import train_pipeline

if audit and audit.get("can_train_model"):
    train_result = train_pipeline(ARTIFACTS_DIR)
    print("Trained classes:", train_result["class_metadata"]["trained_classes"])
    print("Untrained classes (NOT TRAINED):", train_result["class_metadata"]["untrained_classes"])
else:
    print(
        "TRAINING SKIPPED: Insufficient labelled images.\n"
        "Collect at least 30-50 labelled images per grade (Grade A, Grade B, Grade C, Rejected) "
        "before training to avoid severe overfitting and unreliable predictions."
    )

# %%
# Step 5: Evaluate Strictly on Held-Out Test Set
from evaluate_model import evaluate_on_test_set

if audit and audit.get("can_train_model"):
    eval_report = evaluate_on_test_set(ARTIFACTS_DIR)
    print("=== HELD-OUT TEST EVALUATION ===")
    print(json.dumps(eval_report, indent=2))

# %%
# Step 6: Start FastAPI Inference Server (Optional via ngrok/cloudflared to connect to ArecaGrade Web UI)
# !uvicorn main:app --host 0.0.0.0 --port 8000
