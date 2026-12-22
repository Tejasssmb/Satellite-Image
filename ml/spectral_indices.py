"""
Spectral Indices and Land-Cover Differential Analysis Engine.
Calculates Visible Atmospheric Resistant Index (VARI), Green Leaf Index (GLI),
Normalized Difference Water Index (NDWI-RGB), Built-up / Impervious proxies,
and per-pixel differential trajectories.
"""

import cv2
import numpy as np


def compute_vari(rgb_img: np.ndarray) -> np.ndarray:
    """
    Visible Atmospheric Resistant Index (VARI) = (Green - Red) / (Green + Red - Blue + 1e-6)
    Range: [-1.0, 1.0]. Sensitive to vegetation greenness and canopy chlorophyll while
    minimizing atmospheric aerosol scattering.
    """
    rgb = rgb_img.astype(np.float32)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    denom = g + r - b
    # Avoid zero division and singularity
    denom = np.where(np.abs(denom) < 1e-4, 1e-4, denom)
    vari = (g - r) / denom
    return np.clip(vari, -1.0, 1.0)


def compute_gli(rgb_img: np.ndarray) -> np.ndarray:
    """
    Green Leaf Index (GLI) = (2*Green - Red - Blue) / (2*Green + Red + Blue + 1e-6)
    Standard leaf canopy vigor index in RGB optical remote sensing.
    """
    rgb = rgb_img.astype(np.float32)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    denom = 2.0 * g + r + b
    denom = np.where(denom < 1e-4, 1e-4, denom)
    gli = (2.0 * g - r - b) / denom
    return np.clip(gli, -1.0, 1.0)


def compute_ndwi_rgb(rgb_img: np.ndarray) -> np.ndarray:
    """
    RGB Water Index = (Green - Red) / (Green + Red + 1e-6) conditioned on absorption.
    Deep water absorbs red strongly while reflecting green-blue wavelengths.
    """
    rgb = rgb_img.astype(np.float32)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    denom = g + r
    denom = np.where(denom < 1e-4, 1e-4, denom)
    ratio = (g - r) / denom
    # Water condition: higher blue/green than red, and low total brightness
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    water_score = np.where((b > r) & (luminance < 140.0), ratio, -1.0)
    return np.clip(water_score, -1.0, 1.0)


def compute_builtup_index(rgb_img: np.ndarray) -> np.ndarray:
    """
    Optical Built-up / Impervious Surface Index proxy.
    Built structures (concrete, asphalt, roofs) exhibit high edge density,
    neutral low saturation, and elevated gray-level luminance.
    """
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0

    # Low saturation, moderate to high brightness
    built_score = (1.0 - sat) * val
    return np.clip(built_score, 0.0, 1.0)


def analyze_spectral_dynamics(before_rgb: np.ndarray, after_rgb: np.ndarray, valid_mask: np.ndarray = None) -> dict:
    """
    Compute differential spectral indices across temporal observations.
    Returns:
        dict: Mean index values, percentage change, and physical trajectories.
    """
    # Ensure uniform shape
    if before_rgb.shape != after_rgb.shape:
        after_rgb = cv2.resize(after_rgb, (before_rgb.shape[1], before_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = before_rgb.shape[:2]
    if valid_mask is None:
        valid_mask = np.ones((h, w), dtype=bool)
    else:
        valid_mask = (valid_mask > 0)
        if valid_mask.shape != (h, w):
            valid_mask = cv2.resize(valid_mask.astype(np.uint8), (w, h)) > 0

    valid_pixels = int(np.count_nonzero(valid_mask))
    if valid_pixels == 0:
        return {
            "status": "fully_obscured",
            "message": "Zero valid cloud-free pixels available for spectral index evaluation.",
            "vegetation": {
                "vari_before": 0.0, "vari_after": 0.0, "delta_vari_mean": 0.0,
                "greening_extent_pct": 0.0, "browning_extent_pct": 0.0, "canopy_trend": "obscured"
            },
            "hydrology": {
                "ndwi_before": 0.0, "ndwi_after": 0.0, "delta_ndwi_mean": 0.0,
                "water_expansion_pct": 0.0, "water_retreat_pct": 0.0, "hydrological_trend": "obscured"
            },
            "built_up": {
                "built_index_before": 0.0, "built_index_after": 0.0, "delta_built_mean": 0.0,
                "new_impervious_pct": 0.0, "urbanization_trend": "obscured"
            },
            "trajectories": [{"type": "obscured", "label": "Observation Obscured by Cloud / Quality Screening", "extent_percent": 0.0}],
            "metadata": {
                "water_index_type": "RGB Optical Absorption Proxy (Not NIR-SWIR satellite NDWI)",
                "builtup_index_type": "HSV Optical Saturation/Luminance Proxy (Advisory)",
                "vegetation_index_type": "Visible Atmospheric Resistant Index (VARI)"
            }
        }

    # Calculate indices
    v1 = compute_vari(before_rgb)
    v2 = compute_vari(after_rgb)
    delta_vari = v2 - v1

    w1 = compute_ndwi_rgb(before_rgb)
    w2 = compute_ndwi_rgb(after_rgb)
    delta_ndwi = w2 - w1

    b1 = compute_builtup_index(before_rgb)
    b2 = compute_builtup_index(after_rgb)
    delta_built = b2 - b1

    # Extract masked statistics
    v1_mean = float(np.mean(v1[valid_mask]))
    v2_mean = float(np.mean(v2[valid_mask]))
    delta_vari_mean = float(np.mean(delta_vari[valid_mask]))

    w1_mean = float(np.mean(w1[valid_mask]))
    w2_mean = float(np.mean(w2[valid_mask]))
    delta_ndwi_mean = float(np.mean(delta_ndwi[valid_mask]))

    b1_mean = float(np.mean(b1[valid_mask]))
    b2_mean = float(np.mean(b2[valid_mask]))
    delta_built_mean = float(np.mean(delta_built[valid_mask]))

    # Area threshold proportions
    significant_greening_pct = round(float(np.count_nonzero((delta_vari > 0.12) & valid_mask) / valid_pixels * 100), 2)
    significant_browning_pct = round(float(np.count_nonzero((delta_vari < -0.12) & valid_mask) / valid_pixels * 100), 2)
    water_expansion_pct = round(float(np.count_nonzero((delta_ndwi > 0.18) & valid_mask) / valid_pixels * 100), 2)
    water_retreat_pct = round(float(np.count_nonzero((delta_ndwi < -0.18) & valid_mask) / valid_pixels * 100), 2)
    builtup_increase_pct = round(float(np.count_nonzero((delta_built > 0.18) & valid_mask) / valid_pixels * 100), 2)

    # Physical trajectory categorization
    trajectories = []
    if significant_browning_pct >= 5.0:
        trajectories.append({
            "type": "vegetation_loss",
            "label": "Vegetation Canopy Loss / Clearing Observed",
            "extent_percent": significant_browning_pct
        })
    elif significant_greening_pct >= 5.0:
        trajectories.append({
            "type": "vegetation_greening",
            "label": "Vegetation Regrowth / Natural Greening Observed",
            "extent_percent": significant_greening_pct
        })

    if water_expansion_pct >= 3.0:
        trajectories.append({
            "type": "surface_water_expansion",
            "label": "Surface Water Inundation / Expansion Observed",
            "extent_percent": water_expansion_pct
        })
    elif water_retreat_pct >= 3.0:
        trajectories.append({
            "type": "surface_water_shrinkage",
            "label": "Waterbody Desiccation / Receding Shoreline Observed",
            "extent_percent": water_retreat_pct
        })

    if builtup_increase_pct >= 4.0:
        trajectories.append({
            "type": "built_up_expansion",
            "label": "New Impervious / Built-up Structures Detected",
            "extent_percent": builtup_increase_pct
        })

    if not trajectories:
        trajectories.append({
            "type": "stable_surface",
            "label": "Stable Surface Reflectance / No Major Regime Shift",
            "extent_percent": 0.0
        })

    return {
        "vegetation": {
            "vari_before": round(v1_mean, 4),
            "vari_after": round(v2_mean, 4),
            "delta_vari_mean": round(delta_vari_mean, 4),
            "greening_extent_pct": significant_greening_pct,
            "browning_extent_pct": significant_browning_pct,
            "canopy_trend": "greening" if delta_vari_mean > 0.05 else ("loss" if delta_vari_mean < -0.05 else "stable")
        },
        "hydrology": {
            "ndwi_before": round(w1_mean, 4),
            "ndwi_after": round(w2_mean, 4),
            "delta_ndwi_mean": round(delta_ndwi_mean, 4),
            "water_expansion_pct": water_expansion_pct,
            "water_retreat_pct": water_retreat_pct,
            "hydrological_trend": "expansion" if delta_ndwi_mean > 0.05 else ("shrinkage" if delta_ndwi_mean < -0.05 else "stable")
        },
        "built_up": {
            "built_index_before": round(b1_mean, 4),
            "built_index_after": round(b2_mean, 4),
            "delta_built_mean": round(delta_built_mean, 4),
            "new_impervious_pct": builtup_increase_pct,
            "urbanization_trend": "expanding" if builtup_increase_pct >= 4.0 else "stable"
        },
        "trajectories": trajectories,
        "metadata": {
            "water_index_type": "RGB Optical Absorption Proxy (Green - Red)/(Green + Red) (Not NIR-SWIR satellite NDWI)",
            "builtup_index_type": "HSV Optical Saturation/Luminance Proxy (1.0 - Sat)*Val (Advisory)",
            "vegetation_index_type": "Visible Atmospheric Resistant Index (VARI)",
            "thresholds": {
                "greening": "> +0.12 delta VARI",
                "browning": "< -0.12 delta VARI",
                "water_expansion": "> +0.18 delta NDWI-RGB",
                "builtup_expansion": "> +0.18 delta Built-up proxy"
            }
        }
    }
