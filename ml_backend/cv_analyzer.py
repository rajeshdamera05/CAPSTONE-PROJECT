"""
ArecaGrade - OpenCV Computer Vision Image Suitability & Physical Analyzer
Performs deterministic pixel-level verification BEFORE passing images to MobileNetV2:
1. Checks image suitability (resolution, blur via Laplacian variance, exposure).
2. Checks whether an arecanut-like foreground object is present.
3. Measures visible color/discoloration, shape compactness, spots/cracks, and spoilage cues.
Does NOT claim to inspect internal defects from external photographs.
"""

from typing import Dict, List
import cv2
import numpy as np


def analyze_arecanut_opencv(image_bytes: bytes) -> Dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        return {
            "readable": False,
            "suitable_for_analysis": False,
            "contains_arecanut": False,
            "error": "Corrupted or unreadable image file.",
        }

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Suitability metrics
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    blur_ok = laplacian_var >= 35.0
    brightness_ok = 35.0 <= mean_brightness <= 225.0
    resolution_ok = w >= 128 and h >= 128
    suitable = blur_ok and brightness_ok and resolution_ok

    # 2. Foreground object & arecanut color plausibility
    # Healthy/medium/damaged arecanut hues generally fall in warm brown/ochre/russet/dark-umber
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Segment non-background via adaptive/Otsu or saturation+value mask
    blur_gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu_inv = cv2.threshold(blur_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sat_mask = ((sat > 25) & (val > 20) & (val < 245)).astype(np.uint8) * 255
    fg_mask = cv2.bitwise_or(otsu_inv, sat_mask)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    fg_pixels = int(np.count_nonzero(fg_mask))
    fg_ratio = fg_pixels / float(h * w)

    # Chromatic distribution inside foreground
    fg_bool = fg_mask > 0
    if fg_pixels > 50:
        fg_h = hue[fg_bool]
        fg_s = sat[fg_bool]
        fg_v = val[fg_bool]

        # OpenCV hue is [0, 179] -> brown/amber/tan/russet is ~ [4, 28]
        areca_brown_mask = (fg_h >= 3) & (fg_h <= 32) & (fg_s >= 28) & (fg_v >= 35)
        brown_ratio = float(np.mean(areca_brown_mask))
        dark_spot_ratio = float(np.mean(fg_v < 55))
        pale_discolor_ratio = float(np.mean((fg_s < 35) & (fg_v > 140)))
        greenish_mold_ratio = float(np.mean((fg_h >= 35) & (fg_h <= 85) & (fg_s >= 30)))
    else:
        brown_ratio = 0.0
        dark_spot_ratio = 0.0
        pale_discolor_ratio = 0.0
        greenish_mold_ratio = 0.0

    # Contour shape metrics
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    circularity = 0.0
    aspect_ratio = 1.0
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perim = cv2.arcLength(largest, True)
        if perim > 0:
            circularity = float(min(1.0, (4.0 * np.pi * area) / (perim * perim)))
        _, _, bw, bh = cv2.boundingRect(largest)
        if bh > 0:
            aspect_ratio = float(bw / bh)

    # Edge / surface crack density inside foreground
    edges = cv2.Canny(blur_gray, 60, 150)
    crack_edge_ratio = float(np.mean(edges[fg_bool] > 0)) if fg_pixels > 50 else 0.0

    contains_arecanut = bool(
        fg_ratio >= 0.06
        and fg_ratio <= 0.94
        and (brown_ratio >= 0.18 or dark_spot_ratio >= 0.25)
    )

    observations: List[str] = []
    if not resolution_ok:
        observations.append(f"Low resolution ({w}x{h}px); minimum 128x128px recommended.")
    if not blur_ok:
        observations.append(f"Image appears blurry (Laplacian variance {laplacian_var:.1f} < 35.0).")
    if not brightness_ok:
        observations.append(f"Suboptimal lighting (mean brightness {mean_brightness:.1f}/255).")

    if contains_arecanut:
        observations.append(
            f"Foreground arecanut candidate occupies {fg_ratio * 100:.1f}% of frame (circularity {circularity:.2f})."
        )
        observations.append(
            f"Warm brown/ochre husk coloration covers {brown_ratio * 100:.1f}% of detected surface."
        )
        if dark_spot_ratio > 0.18:
            observations.append(
                f"Dark spots/bruising regions detected on {dark_spot_ratio * 100:.1f}% of surface."
            )
        if pale_discolor_ratio > 0.20:
            observations.append(
                f"Pale or sun-bleached surface discoloration observed ({pale_discolor_ratio * 100:.1f}%)."
            )
        if greenish_mold_ratio > 0.08:
            observations.append(
                f"Possible fungal/mold discoloration hue detected ({greenish_mold_ratio * 100:.1f}%)."
            )
        if crack_edge_ratio > 0.12:
            observations.append(
                f"Elevated surface texture/crack edge density ({crack_edge_ratio * 100:.1f}%)."
            )
    else:
        observations.append(
            "No distinct arecanut specimen detected in the foreground color and shape profile."
        )

    observations.append(
        "Scope note: External visual analysis only; internal kernel cavity or moisture cannot be measured from an external photograph."
    )

    return {
        "readable": True,
        "dimensions": {"width": w, "height": h},
        "suitable_for_analysis": suitable,
        "contains_arecanut": contains_arecanut,
        "suitability_metrics": {
            "blur_laplacian_variance": round(laplacian_var, 2),
            "blur_passed": blur_ok,
            "mean_brightness": round(mean_brightness, 2),
            "brightness_passed": brightness_ok,
            "contrast_std": round(contrast_std, 2),
            "resolution_passed": resolution_ok,
        },
        "physical_metrics": {
            "foreground_coverage_pct": round(fg_ratio * 100, 1),
            "circularity": round(circularity, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            "healthy_brown_surface_pct": round(brown_ratio * 100, 1),
            "dark_spots_bruising_pct": round(dark_spot_ratio * 100, 1),
            "pale_discoloration_pct": round(pale_discolor_ratio * 100, 1),
            "mold_hue_pct": round(greenish_mold_ratio * 100, 1),
            "surface_crack_density_pct": round(crack_edge_ratio * 100, 1),
        },
        "observations": observations,
    }
