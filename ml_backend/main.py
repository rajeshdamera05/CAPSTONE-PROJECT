"""
ArecaGrade - FastAPI Machine Learning Inference & Dataset Audit Backend
Serves real MobileNetV2 TensorFlow/Keras predictions, OpenCV physical analysis,
dataset ZIP auditing, and held-out test set evaluation metrics.
"""

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from cv_analyzer import analyze_arecanut_opencv
from evaluate_model import evaluate_on_test_set
from prepare_dataset import audit_and_prepare_dataset, extract_zip_dataset
from train_model import IMG_SIZE, train_pipeline

ARTIFACTS_DIR = Path(os.getenv("ARECAGRADE_ARTIFACTS_DIR", "./artifacts"))
DATASET_DIR = Path(os.getenv("ARECAGRADE_DATASET_DIR", "./dataset_raw"))
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
DATASET_DIR.mkdir(parents=True, exist_ok=True)

ALL_GRADES = ["Grade A", "Grade B", "Grade C", "Rejected"]

GRADE_DESCRIPTIONS = {
    "Grade A": "Premium quality, visually sound appearance and minimal visible defects. (Provisional; aligned with expert-labelled training standards.)",
    "Grade B": "Medium quality, with some visible imperfections. (Provisional; aligned with expert-labelled training standards.)",
    "Grade C": "Lower quality, with significant visible defects. (Provisional; aligned with expert-labelled training standards.)",
    "Rejected": "Clearly defective or visibly spoiled. (Provisional; aligned with expert-labelled training standards.)",
}

GRADE_RECOMMENDATIONS = {
    "Grade A": "Suitable for premium market packaging after standard moisture verification.",
    "Grade B": "Suitable for standard commercial grading or secondary sorting.",
    "Grade C": "Segregate for low-grade industrial processing; do not mix with Grade A/B lots.",
    "Rejected": "Remove from edible/commercial batch immediately to prevent contamination.",
}

app = FastAPI(
    title="ArecaGrade ML Backend",
    description="FastAPI + TensorFlow MobileNetV2 + OpenCV Arecanut Grading API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_cache: Optional[tf.keras.Model] = None
_metadata_cache: Optional[Dict] = None


def load_trained_model():
    global _model_cache, _metadata_cache
    model_path = ARTIFACTS_DIR / "arecagrade_mobilenetv2.keras"
    meta_path = ARTIFACTS_DIR / "class_metadata.json"

    if not model_path.exists() or not meta_path.exists():
        return None, None

    if _model_cache is None or _metadata_cache is None:
        _model_cache = tf.keras.models.load_model(model_path)
        _metadata_cache = json.loads(meta_path.read_text(encoding="utf-8"))
    return _model_cache, _metadata_cache


@app.get("/health")
def health_check():
    model, meta = load_trained_model()
    return {
        "status": "ok",
        "service": "ArecaGrade FastAPI ML Backend",
        "tensorflow_version": tf.__version__,
        "model_loaded": model is not None,
        "trained_classes": meta.get("trained_classes", []) if meta else [],
        "untrained_classes": meta.get("untrained_classes", ALL_GRADES) if meta else ALL_GRADES,
    }


@app.get("/model/metrics")
def get_model_metrics():
    audit_path = ARTIFACTS_DIR / "dataset_audit.json"
    history_path = ARTIFACTS_DIR / "training_history.json"
    eval_path = ARTIFACTS_DIR / "evaluation_report.json"
    meta_path = ARTIFACTS_DIR / "class_metadata.json"

    return {
        "model_trained": (ARTIFACTS_DIR / "arecagrade_mobilenetv2.keras").exists(),
        "class_metadata": json.loads(meta_path.read_text()) if meta_path.exists() else None,
        "dataset_audit": json.loads(audit_path.read_text()) if audit_path.exists() else None,
        "training_history": json.loads(history_path.read_text()) if history_path.exists() else None,
        "evaluation_report": json.loads(eval_path.read_text()) if eval_path.exists() else None,
    }


@app.post("/dataset/audit-zip")
async def upload_and_audit_zip(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a valid .zip dataset archive.")

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        if DATASET_DIR.exists():
            shutil.rmtree(DATASET_DIR)
        extract_zip_dataset(tmp_path, str(DATASET_DIR))
        audit = audit_and_prepare_dataset(str(DATASET_DIR), str(ARTIFACTS_DIR))
        return audit
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/model/train")
def trigger_training():
    global _model_cache, _metadata_cache
    try:
        train_res = train_pipeline(str(ARTIFACTS_DIR))
        _model_cache = None
        _metadata_cache = None
        eval_res = evaluate_on_test_set(str(ARTIFACTS_DIR))
        return {
            "status": "trained",
            "class_metadata": train_res["class_metadata"],
            "evaluation_report": eval_res,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    # Step 1: OpenCV suitability & physical analysis
    cv_report = analyze_arecanut_opencv(image_bytes)
    if not cv_report.get("readable"):
        raise HTTPException(status_code=400, detail=cv_report.get("error", "Unreadable image."))

    model, meta = load_trained_model()
    fallback_msg = (
        "Unable to determine quality reliably. Please upload a clearer image or obtain manual inspection."
    )

    # Refuse prediction if image is unsuitable or does not show an arecanut
    if not cv_report["suitable_for_analysis"] or not cv_report["contains_arecanut"]:
        return {
            "filename": file.filename,
            "detected_object": "Arecanut" if cv_report["contains_arecanut"] else "No clear arecanut detected",
            "prediction_status": "REJECTED_PRECHECK",
            "predicted_grade": None,
            "confidence": None,
            "class_probabilities": {},
            "grade_description": None,
            "recommendation": "Capture a well-lit, sharp close-up photograph of a single arecanut against a plain background.",
            "message": fallback_msg,
            "cv_analysis": cv_report,
        }

    # Refuse prediction if model is not trained yet
    if model is None or meta is None:
        return {
            "filename": file.filename,
            "detected_object": "Arecanut (External Visual Profile)",
            "prediction_status": "NOT_TRAINED",
            "predicted_grade": None,
            "confidence": None,
            "class_probabilities": {},
            "grade_description": None,
            "recommendation": "Collect at least 30-50 labelled images per class and run MobileNetV2 training before automated grading.",
            "message": fallback_msg,
            "cv_analysis": cv_report,
        }

    # Step 2: Preprocess exactly as training pipeline (BGR -> RGB -> 224x224)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    batch = np.expand_dims(img_resized, axis=0)

    probs = model.predict(batch, verbose=0)[0]
    trained_classes: List[str] = meta["trained_classes"]
    threshold = float(meta.get("confidence_threshold", 0.70))

    prob_map = {cls: round(float(probs[i]), 4) for i, cls in enumerate(trained_classes)}
    for untrained in meta.get("untrained_classes", []):
        prob_map[untrained] = None  # Explicitly NOT TRAINED

    best_idx = int(np.argmax(probs))
    best_grade = trained_classes[best_idx]
    best_conf = float(probs[best_idx])

    if best_conf < threshold:
        return {
            "filename": file.filename,
            "detected_object": "Arecanut",
            "prediction_status": "LOW_CONFIDENCE",
            "predicted_grade": None,
            "confidence": round(best_conf, 4),
            "class_probabilities": prob_map,
            "grade_description": None,
            "recommendation": "Manual expert inspection recommended due to borderline model confidence.",
            "message": fallback_msg,
            "cv_analysis": cv_report,
        }

    return {
        "filename": file.filename,
        "detected_object": "Arecanut",
        "prediction_status": "PREDICTED",
        "predicted_grade": best_grade,
        "confidence": round(best_conf, 4),
        "class_probabilities": prob_map,
        "grade_description": GRADE_DESCRIPTIONS.get(best_grade),
        "recommendation": GRADE_RECOMMENDATIONS.get(best_grade),
        "message": f"Classified as {best_grade} ({best_conf * 100:.1f}% confidence) by trained MobileNetV2 model.",
        "cv_analysis": cv_report,
    }
