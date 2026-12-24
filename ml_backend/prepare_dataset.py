"""
ArecaGrade - Dataset Preparation, Integrity Audit, and Leakage-Free Splitting
Inspects uploaded ZIP datasets or folders, validates image readability, detects
exact and perceptual duplicates, audits class imbalance, and builds a leakage-free
train/validation/test manifest without inventing labels for unlabelled images.
"""

import csv
import hashlib
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SUPPORTED_CLASSES = ["Grade A", "Grade B", "Grade C", "Rejected"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MIN_IMAGES_PER_CLASS_TO_TRAIN = 30
RECOMMENDED_IMAGES_PER_CLASS = 50


def infer_label_from_path(rel_path: str) -> Optional[str]:
    """
    Strictly infer grade label ONLY when folder name or filename explicitly
    indicates the grade. Never invent labels for ambiguous or unlabelled files.
    """
    parts = [p.lower() for p in Path(rel_path).parts]
    joined = "/".join(parts)

    # Explicit folder/file patterns
    if re.search(r"(?:^|[/_-])grade[_\s-]?a(?:$|[/_.-])", joined):
        return "Grade A"
    if re.search(r"(?:^|[/_-])grade[_\s-]?b(?:$|[/_.-])", joined):
        return "Grade B"
    if re.search(r"(?:^|[/_-])grade[_\s-]?c(?:$|[/_.-])", joined):
        return "Grade C"
    if re.search(r"(?:^|[/_-])(rejected|reject|defective|spoiled)(?:$|[/_.-])", joined):
        return "Rejected"

    # Explicit folder-level single-letter labels (e.g. /A/img1.jpg)
    for folder in parts[:-1]:
        cleaned = re.sub(r"[^a-z0-9]", "", folder)
        if cleaned in {"gradea", "a", "premium"}:
            return "Grade A"
        if cleaned in {"gradeb", "b", "medium"}:
            return "Grade B"
        if cleaned in {"gradec", "c", "low"}:
            return "Grade C"
        if cleaned in {"rejected", "reject", "damaged", "spoiled"}:
            return "Rejected"

    return None


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) to detect near-duplicate images."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if val else "0" for val in diff.flatten())
    return hex(int(bits, 2))[2:].zfill(16)


def audit_and_prepare_dataset(
    source_dir: str,
    output_dir: str,
    min_samples_per_class: int = MIN_IMAGES_PER_CLASS_TO_TRAIN,
    seed: int = 42,
) -> Dict:
    """
    Scan source_dir (or extract ZIP first), validate images, flag duplicates and
    corrupted files, report class imbalance, and generate stratified leakage-free
    train/val/test CSV splits for classes that meet min_samples_per_class.
    """
    source = Path(source_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    seen_sha256: Dict[str, str] = {}
    seen_dhash: Dict[str, str] = {}

    records: List[Dict] = []
    corrupted_files: List[Dict] = []
    duplicate_files: List[Dict] = []
    unlabelled_files: List[str] = []
    class_counts: Counter = Counter({cls: 0 for cls in SUPPORTED_CLASSES})

    all_files = sorted(
        p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for file_path in all_files:
        rel_path = str(file_path.relative_to(source))
        raw_bytes = file_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        # 1. Verify image integrity with both Pillow and OpenCV
        try:
            with Image.open(file_path) as pil_img:
                pil_img.verify()
            img_bgr = cv2.imread(str(file_path))
            if img_bgr is None or img_bgr.size == 0:
                raise ValueError("OpenCV returned empty image buffer")
            height, width = img_bgr.shape[:2]
            if width < 32 or height < 32:
                raise ValueError(f"Resolution too small ({width}x{height})")
        except Exception as exc:
            corrupted_files.append({"path": rel_path, "reason": str(exc)})
            continue

        # 2. Exact duplicate check (prevents train/test data leakage)
        if sha256 in seen_sha256:
            duplicate_files.append(
                {
                    "path": rel_path,
                    "duplicate_of": seen_sha256[sha256],
                    "type": "exact_sha256",
                }
            )
            continue
        seen_sha256[sha256] = rel_path

        # 3. Near-duplicate check via dHash
        dhash = compute_dhash(img_bgr)
        if dhash in seen_dhash:
            duplicate_files.append(
                {
                    "path": rel_path,
                    "duplicate_of": seen_dhash[dhash],
                    "type": "perceptual_dhash",
                }
            )
            continue
        seen_dhash[dhash] = rel_path

        # 4. Strict label inspection (never invent labels)
        label = infer_label_from_path(rel_path)
        if label is None:
            unlabelled_files.append(rel_path)
            continue

        class_counts[label] += 1
        records.append(
            {
                "filepath": str(file_path.resolve()),
                "rel_path": rel_path,
                "label": label,
                "width": width,
                "height": height,
                "sha256": sha256,
            }
        )

    # Class imbalance & sufficiency analysis
    non_zero_counts = [c for c in class_counts.values() if c > 0]
    imbalance_ratio = (
        round(max(non_zero_counts) / min(non_zero_counts), 2)
        if len(non_zero_counts) >= 2
        else None
    )

    trainable_classes = [
        cls for cls in SUPPORTED_CLASSES if class_counts[cls] >= min_samples_per_class
    ]
    untrained_classes = [
        cls for cls in SUPPORTED_CLASSES if class_counts[cls] < min_samples_per_class
    ]

    can_train = len(trainable_classes) >= 2
    splits_created = False
    split_counts: Dict[str, Dict[str, int]] = {}

    if can_train:
        trainable_records = [r for r in records if r["label"] in trainable_classes]
        paths = [r["filepath"] for r in trainable_records]
        labels = [r["label"] for r in trainable_records]

        # Stratified 70 / 15 / 15 split with zero leakage
        train_x, temp_x, train_y, temp_y = train_test_split(
            paths, labels, test_size=0.30, stratify=labels, random_state=seed
        )
        val_x, test_x, val_y, test_y = train_test_split(
            temp_x, temp_y, test_size=0.50, stratify=temp_y, random_state=seed
        )

        # Assert strict disjointness
        assert set(train_x).isdisjoint(set(val_x))
        assert set(train_x).isdisjoint(set(test_x))
        assert set(val_x).isdisjoint(set(test_x))

        manifest_path = out / "splits_manifest.csv"
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "label", "split"])
            for p, y in zip(train_x, train_y):
                writer.writerow([p, y, "train"])
            for p, y in zip(val_x, val_y):
                writer.writerow([p, y, "val"])
            for p, y in zip(test_x, test_y):
                writer.writerow([p, y, "test"])

        splits_created = True
        split_counts = {
            "train": dict(Counter(train_y)),
            "val": dict(Counter(val_y)),
            "test": dict(Counter(test_y)),
        }

    audit_report = {
        "total_scanned_files": len(all_files),
        "valid_unique_labelled": len(records),
        "unlabelled_count": len(unlabelled_files),
        "unlabelled_files": unlabelled_files,
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "duplicate_count": len(duplicate_files),
        "duplicate_files": duplicate_files,
        "class_counts": dict(class_counts),
        "imbalance_ratio": imbalance_ratio,
        "min_samples_per_class_required": min_samples_per_class,
        "recommended_samples_per_class": RECOMMENDED_IMAGES_PER_CLASS,
        "trainable_classes": trainable_classes,
        "untrained_classes": untrained_classes,
        "can_train_model": can_train,
        "splits_created": splits_created,
        "split_counts": split_counts,
        "limitations": build_limitations_summary(
            class_counts, unlabelled_files, imbalance_ratio, min_samples_per_class
        ),
    }

    with open(out / "dataset_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    return audit_report


def build_limitations_summary(
    class_counts: Counter,
    unlabelled_files: List[str],
    imbalance_ratio: Optional[float],
    min_required: int,
) -> List[str]:
    notes: List[str] = []
    for cls in SUPPORTED_CLASSES:
        count = class_counts[cls]
        if count == 0:
            notes.append(f"{cls}: 0 labelled images (marked NOT TRAINED).")
        elif count < min_required:
            notes.append(
                f"{cls}: only {count} labelled images (below minimum {min_required} required for reliable split & generalization)."
            )
    if unlabelled_files:
        notes.append(
            f"{len(unlabelled_files)} unlabelled image(s) excluded from training to prevent label hallucination."
        )
    if imbalance_ratio and imbalance_ratio >= 3.0:
        notes.append(
            f"Severe class imbalance detected ({imbalance_ratio}:1 max-to-min ratio). Balanced class weights and targeted collection are required."
        )
    return notes


def extract_zip_dataset(zip_path: str, extract_to: str) -> str:
    """Safely extract uploaded ZIP dataset preventing zip-slip path traversal."""
    dest = Path(extract_to).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target_path = (dest / member.filename).resolve()
            if not str(target_path).startswith(str(dest)):
                raise ValueError(f"Unsafe ZIP entry path detected: {member.filename}")
            zf.extract(member, dest)
    return str(dest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare & audit ArecaGrade dataset")
    parser.add_argument("--zip", type=str, help="Path to dataset ZIP archive")
    parser.add_argument("--source", type=str, default="./dataset_raw", help="Extracted dataset directory")
    parser.add_argument("--out", type=str, default="./artifacts", help="Output artifacts directory")
    args = parser.parse_args()

    src_dir = args.source
    if args.zip:
        src_dir = extract_zip_dataset(args.zip, args.source)

    report = audit_and_prepare_dataset(src_dir, args.out)
    print(json.dumps(report, indent=2))
