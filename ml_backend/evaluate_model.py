"""
ArecaGrade - Held-Out Test Set Evaluation Script
Evaluates the saved MobileNetV2 model strictly on the unseen test split.
Never reports training accuracy as test accuracy.
"""

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from train_model import load_opencv_image


def evaluate_on_test_set(artifacts_dir: str = "./artifacts") -> Dict:
    out = Path(artifacts_dir)
    model_file = out / "arecagrade_mobilenetv2.keras"
    manifest_file = out / "splits_manifest.csv"
    meta_file = out / "class_metadata.json"

    if not model_file.exists() or not manifest_file.exists() or not meta_file.exists():
        raise FileNotFoundError(
            "Trained model, class_metadata.json, or splits_manifest.csv missing."
        )

    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    trained_classes = metadata["trained_classes"]
    class_to_idx = metadata["class_to_idx"]

    df = pd.read_csv(manifest_file)
    test_df = df[df["split"] == "test"]
    if test_df.empty:
        raise RuntimeError("Test split is empty. Cannot evaluate model.")

    x_test = np.stack([load_opencv_image(p) for p in test_df["filepath"].tolist()], axis=0)
    y_true = np.array([class_to_idx[y] for y in test_df["label"].tolist()], dtype=np.int32)

    model = tf.keras.models.load_model(model_file)
    probs = model.predict(x_test, batch_size=16, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    labels_indices = list(range(len(trained_classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_indices).tolist()
    test_acc = float(accuracy_score(y_true, y_pred))

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    per_class_report = classification_report(
        y_true,
        y_pred,
        labels=labels_indices,
        target_names=trained_classes,
        output_dict=True,
        zero_division=0,
    )

    per_class_metrics = []
    for cls in trained_classes:
        stats = per_class_report.get(cls, {})
        per_class_metrics.append(
            {
                "grade": cls,
                "status": "TRAINED",
                "precision": round(float(stats.get("precision", 0.0)), 4),
                "recall": round(float(stats.get("recall", 0.0)), 4),
                "f1_score": round(float(stats.get("f1-score", 0.0)), 4),
                "support": int(stats.get("support", 0)),
            }
        )

    for cls in metadata.get("untrained_classes", []):
        per_class_metrics.append(
            {
                "grade": cls,
                "status": "NOT TRAINED",
                "precision": None,
                "recall": None,
                "f1_score": None,
                "support": 0,
            }
        )

    evaluation_report = {
        "evaluation_split": "held_out_test_set",
        "test_sample_count": int(len(y_true)),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(float(prec_macro), 4),
        "macro_recall": round(float(rec_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(prec_w), 4),
        "weighted_recall": round(float(rec_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "confusion_matrix": {
            "labels": trained_classes,
            "matrix": cm,
        },
        "per_class": per_class_metrics,
    }

    with open(out / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_report, f, indent=2)

    return evaluation_report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate ArecaGrade model on held-out test set")
    parser.add_argument("--artifacts", type=str, default="./artifacts")
    args = parser.parse_args()
    report = evaluate_on_test_set(args.artifacts)
    print(json.dumps(report, indent=2))
