"""
Real Per-Pixel Cloud Screening and Masking Engine for Satellite Imagery.
Provides dual-mode cloud assessment:
1. Sentinel-2 Scene Classification Layer (SCL) decoding (classes 3: shadow, 8-9: cloud, 10: cirrus).
2. Spectral Luminance-Whiteness Cloud Filtering for RGB scenes and local cache.
Calculates authentic per-pixel cloud cover, cloud shadow coverage, and clear area percentages.
"""

import cv2
import numpy as np


# SCL Classification Constants (ESA Sentinel-2 Level-2A)
SCL_NO_DATA = 0
SCL_SATURATED = 1
SCL_DARK = 2
SCL_CLOUD_SHADOW = 3
SCL_VEGETATION = 4
SCL_BARE_SOIL = 5
SCL_WATER = 6
SCL_UNCLASSIFIED = 7
SCL_CLOUD_MEDIUM = 8
SCL_CLOUD_HIGH = 9
SCL_THIN_CIRRUS = 10
SCL_SNOW = 11

CLEAR_SCL_CLASSES = {SCL_VEGETATION, SCL_BARE_SOIL, SCL_WATER}
CLOUD_SCL_CLASSES = {SCL_CLOUD_MEDIUM, SCL_CLOUD_HIGH, SCL_THIN_CIRRUS}
SHADOW_SCL_CLASSES = {SCL_CLOUD_SHADOW}


def decode_scl_cloud_mask(scl_array):
    """
    Generate clear mask and cloud coverage statistics from a Sentinel-2 SCL raster.
    scl_array: 2D numpy array containing SCL categorical integer values (0-11).
    returns: clear_mask (255=clear, 0=cloud/shadow), stats dict
    """
    total_pixels = scl_array.size
    if total_pixels == 0:
        return np.full((512, 512), 255, dtype=np.uint8), {"cloud_cover": 0.0, "clear_percent": 100.0, "shadow_cover": 0.0}

    clear_mask = np.isin(scl_array, list(CLEAR_SCL_CLASSES)).astype(np.uint8) * 255
    cloud_mask = np.isin(scl_array, list(CLOUD_SCL_CLASSES)).astype(np.uint8) * 255
    shadow_mask = np.isin(scl_array, list(SHADOW_SCL_CLASSES)).astype(np.uint8) * 255

    cloud_count = int(np.count_nonzero(cloud_mask))
    shadow_count = int(np.count_nonzero(shadow_mask))
    clear_count = int(np.count_nonzero(clear_mask))

    cloud_pct = round((cloud_count / total_pixels) * 100.0, 2)
    shadow_pct = round((shadow_count / total_pixels) * 100.0, 2)
    clear_pct = round((clear_count / total_pixels) * 100.0, 2)

    return clear_mask, {
        "cloud_cover": cloud_pct,
        "shadow_cover": shadow_pct,
        "clear_percent": clear_pct,
        "source": "Sentinel-2 SCL (Scene Classification Layer)"
    }


def detect_rgb_spectral_clouds(bgr_image, max_cloud_threshold=40.0):
    """
    Optical Cloud & Shadow Detection for RGB/BGR satellite imagery.
    Uses multi-spectral color constancy:
    - Clouds: High reflectance (brightness), low color saturation, uniform spectral power (whiteness).
    - Cloud Shadows: Localized low luminance dips associated with cloud boundaries.
    """
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Invalid image input for cloud detection.")

    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    b, g, r = cv2.split(bgr_image.astype(np.float32))

    # Whiteness index: deviation across color channels is minimal for white/gray clouds
    rg_diff = np.abs(r - g)
    gb_diff = np.abs(g - b)
    rb_diff = np.abs(r - b)
    whiteness = (rg_diff + gb_diff + rb_diff) / 3.0

    # Brightness threshold (V > 185) and low saturation (S < 45) and high whiteness (diff < 22)
    cloud_candidates = (v > 185) & (s < 45) & (whiteness < 22)

    # Morphological refinement to remove speckle noise and join contiguous cloud masses
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cloud_cleaned = cv2.morphologyEx(cloud_candidates.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    cloud_cleaned = cv2.morphologyEx(cloud_cleaned, cv2.MORPH_CLOSE, kernel)

    # Cloud shadow detection: low luminance areas (V < 55)
    shadow_candidates = (v < 55) & (s < 70)
    shadow_cleaned = cv2.morphologyEx(shadow_candidates.astype(np.uint8), cv2.MORPH_OPEN, kernel)

    total_pixels = bgr_image.shape[0] * bgr_image.shape[1]
    cloud_pixels = int(np.count_nonzero(cloud_cleaned))
    shadow_pixels = int(np.count_nonzero(shadow_cleaned))

    cloud_pct = round((cloud_pixels / total_pixels) * 100.0, 2)
    shadow_pct = round((shadow_pixels / total_pixels) * 100.0, 2)
    clear_pct = round(max(0.0, 100.0 - (cloud_pct + shadow_pct)), 2)

    # Clear mask: 255 where clear, 0 where obscured by cloud or cloud shadow
    clear_mask = np.where((cloud_cleaned == 0) & (shadow_cleaned == 0), 255, 0).astype(np.uint8)

    warning = None
    if cloud_pct > max_cloud_threshold:
        warning = (
            f"High cloud contamination detected ({cloud_pct:.1f}% cloud cover). "
            f"Surface visibility is restricted; change detection in obscured zones will be suppressed."
        )

    return clear_mask, {
        "cloud_cover": cloud_pct,
        "shadow_cover": shadow_pct,
        "clear_percent": clear_pct,
        "warning": warning,
        "source": "Optical Spectral Cloud Detection"
    }


def mask_cloud_pixels(image, clear_mask, fill_color=(128, 128, 128)):
    """Apply clear_mask to an image, suppressing clouded pixels with neutral gray."""
    masked = image.copy()
    if clear_mask is not None:
        if clear_mask.shape[:2] != image.shape[:2]:
            clear_mask = cv2.resize(clear_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        masked[clear_mask == 0] = fill_color
    return masked
