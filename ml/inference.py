"""
Production Inference and Anomaly Detection Engine using Trained Siamese U-Net.
Performs model-driven change probability mapping, adaptive sensitivity thresholding,
cloud masking, and georeferenced anomaly cluster extraction.
"""

import os
import sys
import math
import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from typing import Dict, Any, List, Optional, Tuple

try:
    from geopy.distance import geodesic
except ImportError:
    geodesic = None


def wgs84_quadrangle_area_m2(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> float:
    """
    Calculate the exact surface area of a bounding quadrangle on the WGS-84 reference ellipsoid.
    Uses closed-form authalic surface integral on the oblate spheroid (a = 6378137.0 m, 1/f = 298.257223563).
    """
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = 2 * f - f ** 2
    e = math.sqrt(e2)

    def q_func(phi):
        s = math.sin(phi)
        t1 = s / (1.0 - e2 * (s ** 2))
        t2 = (1.0 / (2.0 * e)) * math.log((1.0 - e * s) / (1.0 + e * s))
        return (1.0 - e2) * (t1 - t2)

    phi1 = math.radians(min(lat_min, lat_max))
    phi2 = math.radians(max(lat_min, lat_max))
    d_lambda = math.radians(abs(lon_max - lon_min))

    area_m2 = 0.5 * (a ** 2) * d_lambda * abs(q_func(phi2) - q_func(phi1))
    return float(area_m2)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.model import SiameseUNet

CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "siamese_unet_best.pt")

# Global model cache to avoid reloading on every request
_CACHED_MODEL = None
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Sensitivity presets mapping user controls to calibrated threshold values
SENSITIVITY_THRESHOLDS = {
    "high": 0.35,     # Increased recall for subtle variations
    "medium": 0.50,   # Calibrated optimal F1/IoU threshold
    "low": 0.65       # Conservative, high-confidence changes only
}


def load_model(checkpoint_path=CHECKPOINT_PATH, device=None):
    """Load Siamese U-Net from disk with memory-efficient eval configuration."""
    global _CACHED_MODEL
    if device is None:
        device = _DEVICE

    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    if not os.path.isfile(checkpoint_path):
        return None

    try:
        model = SiameseUNet(in_channels=3, num_classes=1, base_filters=32)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        # Warmup pass to eliminate cold-start graph initialization latency
        try:
            inf_ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad()
            with inf_ctx:
                dummy = torch.zeros(1, 3, 256, 256, device=device)
                model(dummy, dummy)
        except Exception:
            pass
        _CACHED_MODEL = model
        print(f"[Inference] Successfully loaded trained Siamese U-Net from {checkpoint_path}")
        return _CACHED_MODEL
    except Exception as e:
        print(f"[Inference] Error loading model checkpoint: {e}")
        return None


def preprocess_image_pair(img1_bgr, img2_bgr, target_size=(256, 256)):
    """Convert BGR OpenCV images to normalized PyTorch tensors for Siamese U-Net."""
    # Convert BGR to RGB
    rgb1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2RGB)

    # Resize to model resolution
    if (rgb1.shape[1], rgb1.shape[0]) != target_size:
        rgb1 = cv2.resize(rgb1, target_size, interpolation=cv2.INTER_AREA)
    if (rgb2.shape[1], rgb2.shape[0]) != target_size:
        rgb2 = cv2.resize(rgb2, target_size, interpolation=cv2.INTER_AREA)

    t1 = TF.to_tensor(rgb1)
    t2 = TF.to_tensor(rgb2)

    # ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t1 = ((t1 - mean) / std).unsqueeze(0)
    t2 = ((t2 - mean) / std).unsqueeze(0)

    return t1, t2


def predict_change_probability(img1_bgr, img2_bgr, model=None, device=None):
    """
    Run Siamese U-Net forward pass to obtain continuous change probability map.
    Returns: 2D numpy float32 array with probabilities in [0.0, 1.0].
    """
    if device is None:
        device = _DEVICE

    if model is None:
        model = load_model(device=device)

    if model is None:
        # Fallback to OpenCV absolute differencing if model unavailable
        g1 = cv2.GaussianBlur(cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        g2 = cv2.GaussianBlur(cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        diff = cv2.absdiff(g1, g2).astype(np.float32) / 255.0
        return diff

    orig_h, orig_w = img1_bgr.shape[:2]
    t1, t2 = preprocess_image_pair(img1_bgr, img2_bgr, target_size=(256, 256))
    t1, t2 = t1.to(device), t2.to(device)

    inf_ctx = torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad()
    with inf_ctx:
        prob_tensor = model(t1, t2)  # [1, 1, 256, 256]

    prob_map = prob_tensor.squeeze().cpu().numpy().astype(np.float32)
    # Rescale back to original input canvas
    if prob_map.shape != (orig_h, orig_w):
        prob_map = cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    return prob_map


def run_model_inference(
    before_path,
    after_path,
    sensitivity="medium",
    threshold_override=None,
    valid_mask=None,
    min_area=200,
    geo_bounds=None
):
    """
    Full inference pipeline:
    1. Loads before/after images and ensures compatible sizes.
    2. Runs trained Siamese U-Net model to obtain change probability map.
    3. Applies adaptive sensitivity thresholding.
    4. Suppresses invalid / clouded pixels using valid_mask.
    5. Extracts bounding box coordinates and statistics.
    """
    if isinstance(before_path, np.ndarray):
        img1 = before_path
    elif isinstance(before_path, str) and os.path.isfile(before_path):
        img1 = cv2.imread(before_path)
    else:
        raise FileNotFoundError(f"Input before image missing: {before_path}")

    if isinstance(after_path, np.ndarray):
        img2 = after_path
    elif isinstance(after_path, str) and os.path.isfile(after_path):
        img2 = cv2.imread(after_path)
    else:
        raise FileNotFoundError(f"Input after image missing: {after_path}")

    if img1 is None or img2 is None:
        raise ValueError("Could not decode one or both input image files.")

    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    if img1.shape[:2] != (h, w):
        img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_AREA)
    if img2.shape[:2] != (h, w):
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)

    # Determine threshold
    if threshold_override is not None:
        try:
            threshold = float(threshold_override)
            threshold = max(0.05, min(0.95, threshold))
        except (ValueError, TypeError):
            threshold = SENSITIVITY_THRESHOLDS.get(str(sensitivity).lower(), 0.50)
    else:
        threshold = SENSITIVITY_THRESHOLDS.get(str(sensitivity).lower(), 0.50)

    # Generate probability map
    prob_map = predict_change_probability(img1, img2)

    # Binary thresholding
    binary_change = (prob_map >= threshold).astype(np.uint8) * 255

    # Morphological noise removal (3x3 kernel)
    kernel = np.ones((3, 3), np.uint8)
    binary_change = cv2.morphologyEx(binary_change, cv2.MORPH_OPEN, kernel)

    # Cloud / validity masking
    if valid_mask is not None:
        if valid_mask.ndim == 3:
            valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_BGR2GRAY)
        if valid_mask.dtype != np.uint8:
            valid_mask = np.asarray(valid_mask, dtype=np.uint8)
        if valid_mask.shape != (h, w):
            valid_mask = cv2.resize(valid_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        binary_change[valid_mask == 0] = 0

    # Extract bounding boxes
    contours, _ = cv2.findContours(binary_change, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_grid_pixels = w * h
    total_valid = int(np.count_nonzero(valid_mask)) if valid_mask is not None else total_grid_pixels
    changed_pixels = int(np.count_nonzero(binary_change))
    
    # 1. Valid cloud-free surface ratio and Total grid ratio
    changed_ratio = round(changed_pixels / max(total_valid, 1), 4)
    changed_ratio_total = round(changed_pixels / max(total_grid_pixels, 1), 4)
    valid_fraction = round(total_valid / max(total_grid_pixels, 1), 4)

    tl_lat = geo_bounds.get("tl_lat") if geo_bounds else None
    tl_lon = geo_bounds.get("tl_lon") if geo_bounds else None
    br_lat = geo_bounds.get("br_lat") if geo_bounds else None
    br_lon = geo_bounds.get("br_lon") if geo_bounds else None

    # 2. Geodesic bounding area and ground resolution
    study_area_m2 = None
    study_area_km2 = None
    pixel_resolution_m = None
    pixel_resolution_x_m = None
    pixel_resolution_y_m = None
    pixel_area_m2 = None
    changed_area_m2 = None
    changed_area_km2 = None

    if tl_lat is not None and br_lat is not None and tl_lon is not None and br_lon is not None:
        min_lat = min(tl_lat, br_lat)
        max_lat = max(tl_lat, br_lat)
        min_lon = min(tl_lon, br_lon)
        max_lon = max(tl_lon, br_lon)
        center_lat = (min_lat + max_lat) / 2.0
        center_lon = (min_lon + max_lon) / 2.0

        # Exact WGS-84 ellipsoidal quadrangle surface area
        study_area_m2 = round(wgs84_quadrangle_area_m2(min_lat, max_lat, min_lon, max_lon), 1)
        study_area_km2 = round(study_area_m2 / 1e6, 3)

        # Calculate horizontal and vertical ground extent independently using geodesic distances
        if geodesic is not None:
            vert_extent_m = float(geodesic((min_lat, center_lon), (max_lat, center_lon)).meters)
            horiz_extent_m = float(geodesic((center_lat, min_lon), (center_lat, max_lon)).meters)
        else:
            vert_extent_m = (max_lat - min_lat) * 111132.954
            horiz_extent_m = (max_lon - min_lon) * 111412.84 * math.cos(math.radians(center_lat))

        # Independent ground resolution along each axis
        pixel_resolution_y_m = round(vert_extent_m / max(h, 1), 3)
        pixel_resolution_x_m = round(horiz_extent_m / max(w, 1), 3)
        pixel_resolution_m = round((pixel_resolution_x_m + pixel_resolution_y_m) / 2.0, 2)

        # Geospatial pixel area accounting for non-square pixel dimensions
        pixel_area_m2 = pixel_resolution_x_m * pixel_resolution_y_m

        # Changed area derived directly from true geospatial pixel dimensions
        changed_area_m2 = round(changed_pixels * pixel_area_m2, 1)
        changed_area_km2 = round(changed_area_m2 / 1e6, 4)

    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            bx, by, bw, bh = cv2.boundingRect(contour)
            box_item = {
                "x": int(bx),
                "y": int(by),
                "w": int(bw),
                "h": int(bh),
                "area_pixels": int(area)
            }
            if pixel_area_m2 is not None:
                box_item["area_m2"] = round(int(area) * pixel_area_m2, 1)

            if tl_lat is not None and tl_lon is not None and br_lat is not None and br_lon is not None:
                box_item["tl_lat"] = round(tl_lat - (by / h) * (tl_lat - br_lat), 6)
                box_item["br_lat"] = round(tl_lat - ((by + bh) / h) * (tl_lat - br_lat), 6)
                box_item["tl_lon"] = round(tl_lon + (bx / w) * (br_lon - tl_lon), 6)
                box_item["br_lon"] = round(tl_lon + ((bx + bw) / w) * (br_lon - tl_lon), 6)
                box_item["center_lat"] = round((box_item["tl_lat"] + box_item["br_lat"]) / 2.0, 6)
                box_item["center_lon"] = round((box_item["tl_lon"] + box_item["br_lon"]) / 2.0, 6)
            boxes.append(box_item)

    boxes.sort(key=lambda b: b["area_pixels"], reverse=True)

    return {
        "changed_pixels": changed_pixels,
        "changed_ratio": changed_ratio,
        "changed_ratio_total": changed_ratio_total,
        "valid_pixels": total_valid,
        "total_pixels": total_grid_pixels,
        "valid_fraction": valid_fraction,
        "study_area_m2": study_area_m2,
        "study_area_km2": study_area_km2,
        "changed_area_m2": changed_area_m2,
        "changed_area_km2": changed_area_km2,
        "pixel_resolution_m": pixel_resolution_m,
        "pixel_resolution_x_m": pixel_resolution_x_m,
        "pixel_resolution_y_m": pixel_resolution_y_m,
        "pixel_area_m2": round(pixel_area_m2, 4) if pixel_area_m2 is not None else None,
        "total_clusters_detected": len(contours),
        "displayed_clusters_count": len(boxes),
        "clusters_filter_note": f"Displaying {len(boxes)} significant clusters (min_area >= {min_area} px) from {len(contours)} total detected contours",
        "boxes": boxes,
        "width": w,
        "height": h,
        "threshold": threshold,
        "sensitivity": sensitivity,
        "binary_mask": binary_change,
        "probability_map": prob_map,
        "model_used": "SiameseUNet (PyTorch)" if _CACHED_MODEL is not None else "OpenCV AbsDiff (Fallback)"
    }


def create_model_change_visualization(
    before_path,
    after_path,
    output_path,
    binary_mask=None,
    boxes=None,
    changed_pixels=None,
    changed_ratio=None,
    model_name="Siamese U-Net"
):
    """
    Generate composite change visualization:
    - Base: After image
    - Red translucent highlight over detected change regions
    - Neon bounding boxes around anomaly clusters
    - Header banner with quantitative metrics and model attribution
    """
    img2 = after_path if isinstance(after_path, np.ndarray) else cv2.imread(after_path)
    if img2 is None:
        return False

    h, w = img2.shape[:2]
    if binary_mask is not None and binary_mask.shape != (h, w):
        binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Red overlay
    overlay = img2.copy()
    if binary_mask is not None:
        overlay[binary_mask > 0] = [0, 0, 255]
    result = cv2.addWeighted(overlay, 0.45, img2, 0.55, 0)

    # Bounding boxes
    if boxes:
        for b in boxes:
            bx, by, bw, bh = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
            cv2.rectangle(result, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)

    # Header banner
    cv2.rectangle(result, (0, 0), (w, 36), (15, 23, 42), -1)
    ch_px = changed_pixels if changed_pixels is not None else 0
    ch_pct = (changed_ratio * 100.0) if changed_ratio is not None else 0.0
    text = f"{model_name} | Changed: {ch_px:,} px ({ch_pct:.2f}%) | Clusters: {len(boxes or [])}"
    cv2.putText(result, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(output_path, result)
    return True
