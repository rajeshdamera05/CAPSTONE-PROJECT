"""
ArecaGrade - MobileNetV2 Transfer Learning Training Pipeline
Trains an arecanut quality classifier strictly on verified, leakage-free
train/val splits with training-only augmentation and balanced class weights.
Refuses to train when labelled samples are insufficient.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 10
ALL_GRADES = ["Grade A", "Grade B", "Grade C", "Rejected"]


def load_opencv_image(filepath: str) -> np.ndarray:
    """Read image via OpenCV, convert BGR->RGB, resize to 224x224, float32 [0, 255]."""
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError(f"Unable to read image: {filepath}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32)


def build_tf_dataset(
    df_split: pd.DataFrame,
    class_to_idx: Dict[str, int],
    augment: bool = False,
    shuffle: bool = False,
) -> tf.data.Dataset:
    images = np.stack([load_opencv_image(p) for p in df_split["filepath"].tolist()], axis=0)
    labels = np.array([class_to_idx[y] for y in df_split["label"].tolist()], dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), seed=42)
    ds = ds.batch(BATCH_SIZE)

    if augment:
        # Applied strictly to training batches only — never validation or test
        augmentation_layer = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal_and_vertical"),
                tf.keras.layers.RandomRotation(0.15),
                tf.keras.layers.RandomZoom(0.12),
                tf.keras.layers.RandomContrast(0.15),
            ],
            name="training_only_augmentation",
        )
        ds = ds.map(
            lambda x, y: (augmentation_layer(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    return ds.prefetch(tf.data.AUTOTUNE)


def build_mobilenetv2_classifier(num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="arecanut_rgb")
    # MobileNetV2 normalization [-1, 1]
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="grade_probs")(x)

    model = tf.keras.Model(inputs, outputs, name="ArecaGrade_MobileNetV2")
    return model, base_model


def train_pipeline(artifacts_dir: str = "./artifacts") -> Dict:
    out = Path(artifacts_dir)
    audit_path = out / "dataset_audit.json"
    manifest_path = out / "splits_manifest.csv"

    if not audit_path.exists():
        raise FileNotFoundError("dataset_audit.json not found. Run prepare_dataset.py first.")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("can_train_model") or not manifest_path.exists():
        raise RuntimeError(
            "Insufficient labelled dataset to train a reliable model. "
            f"Trainable classes: {audit.get('trainable_classes')}. "
            f"Untrained classes: {audit.get('untrained_classes')}."
        )

    df = pd.read_csv(manifest_path)
    trained_classes: List[str] = audit["trainable_classes"]
    class_to_idx = {cls: i for i, cls in enumerate(trained_classes)}

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    train_ds = build_tf_dataset(train_df, class_to_idx, augment=True, shuffle=True)
    val_ds = build_tf_dataset(val_df, class_to_idx, augment=False, shuffle=False)

    # Balanced class weights to mitigate class imbalance
    y_train_indices = np.array([class_to_idx[y] for y in train_df["label"].tolist()])
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(trained_classes)),
        y=y_train_indices,
    )
    class_weight_dict = {i: float(w) for i, w in enumerate(weights)}

    model, base_model = build_mobilenetv2_classifier(num_classes=len(trained_classes))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
        ),
    ]

    # Phase 1: Train classification head
    hist_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Phase 2: Fine-tune top MobileNetV2 layers
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    hist_phase2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Save trained Keras model & metadata
    model_file = out / "arecagrade_mobilenetv2.keras"
    model.save(model_file)

    history_merged = {
        "loss": [float(v) for v in hist_phase1.history["loss"] + hist_phase2.history["loss"]],
        "val_loss": [
            float(v) for v in hist_phase1.history["val_loss"] + hist_phase2.history["val_loss"]
        ],
        "accuracy": [
            float(v) for v in hist_phase1.history["accuracy"] + hist_phase2.history["accuracy"]
        ],
        "val_accuracy": [
            float(v)
            for v in hist_phase1.history["val_accuracy"] + hist_phase2.history["val_accuracy"]
        ],
        "phase1_epochs": len(hist_phase1.history["loss"]),
        "total_epochs": len(hist_phase1.history["loss"]) + len(hist_phase2.history["loss"]),
    }

    with open(out / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history_merged, f, indent=2)

    class_metadata = {
        "trained_classes": trained_classes,
        "untrained_classes": [c for c in ALL_GRADES if c not in trained_classes],
        "class_to_idx": class_to_idx,
        "input_size": list(IMG_SIZE),
        "confidence_threshold": 0.70,
        "architecture": "MobileNetV2 (ImageNet Transfer Learning)",
        "class_weights": {trained_classes[k]: v for k, v in class_weight_dict.items()},
    }
    with open(out / "class_metadata.json", "w", encoding="utf-8") as f:
        json.dump(class_metadata, f, indent=2)

    return {
        "model_path": str(model_file),
        "class_metadata": class_metadata,
        "history": history_merged,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ArecaGrade MobileNetV2 model")
    parser.add_argument("--artifacts", type=str, default="./artifacts")
    args = parser.parse_args()
    result = train_pipeline(args.artifacts)
    print("Training complete:", result["model_path"])
