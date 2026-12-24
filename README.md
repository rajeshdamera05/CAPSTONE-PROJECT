# ArecaGrade — AI-Powered Arecanut Quality Detection & Grading System

ArecaGrade is an agricultural computer vision and machine learning platform built to inspect external photographs of arecanuts, audit training datasets for integrity and class imbalance, train a **MobileNetV2** transfer learning classifier in Python (TensorFlow/Keras + OpenCV), and present transparent evaluation metrics and grading reports in a modern React web dashboard.

## Project Structure

- `src/` — React + TypeScript + Tailwind CSS dashboard (`Dashboard`, `Image Analysis`, `Dataset Management`, `Model Performance`, `About Project`)
- `server.ts` — Express full-stack API server handling ZIP dataset inspection, image integrity/duplicate hashing, pixel-level computer vision suitability checks, and optional live proxying to the Python FastAPI ML backend
- `ml_backend/` — Complete Python Machine Learning & FastAPI inference stack:
  - `requirements.txt` — TensorFlow, OpenCV, FastAPI, Uvicorn, NumPy, Pandas, scikit-learn, Pillow
  - `prepare_dataset.py` — ZIP extraction, corruption & SHA-256/dHash duplicate detection, strict label parsing, class imbalance analysis, leakage-free stratified 70/15/15 splitting
  - `train_model.py` — MobileNetV2 transfer learning with training-only augmentation, balanced class weights, and 2-phase fine-tuning
  - `evaluate_model.py` — Held-out test-set evaluation generating confusion matrix, accuracy, macro/weighted precision, recall, and F1-score
  - `cv_analyzer.py` — OpenCV suitability (blur, brightness, resolution) and visible surface metrics (brown husk ratio, dark spots/bruising, pale discoloration, mold hue, crack edge density, circularity)
  - `main.py` — FastAPI server (`/health`, `/dataset/audit-zip`, `/model/train`, `/model/metrics`, `/analyze`)
  - `ArecaGrade_Colab_Pipeline.py` — Step-by-step script for training on Google Colab GPU

## Dataset Limitations & Scientific Safeguards

- **No Label Hallucination**: Unlabelled images are never auto-assigned a grade; they remain `Unlabelled` until manually reviewed.
- **No Fake Data**: Synthetic images are never inserted into the training dataset.
- **No Data Leakage**: Exact (SHA-256) and perceptual (dHash) duplicates are detected and excluded prior to train/validation/test splitting.
- **Honest `NOT TRAINED` Classes**: Any grade lacking sufficient labelled samples (`< 30` minimum, `50+` recommended per class) is marked `NOT TRAINED` and never predicted.
- **Confidence Gate**: Predictions below 70% confidence—or images failing blur/arecanut presence checks—return: *"Unable to determine quality reliably. Please upload a clearer image or obtain manual inspection."*

## Running Locally

### 1. Web Application (Frontend + Express API)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`.

### 2. Python FastAPI + TensorFlow ML Backend

```bash
cd ml_backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Step A: Audit & split dataset
python prepare_dataset.py --zip /path/to/arecanut_dataset.zip --out ./artifacts

# Step B: Train MobileNetV2 (once >=30 labelled images exist in >=2 classes)
python train_model.py --artifacts ./artifacts

# Step C: Evaluate on held-out test set
python evaluate_model.py --artifacts ./artifacts

# Step D: Launch FastAPI inference server
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then enter `http://localhost:8000` (or your Colab tunnel URL) inside **Model Performance → FastAPI Backend Connection** in the ArecaGrade web app to run live MobileNetV2 inference directly from the UI.
