"""
Image Blur and Quality Assessment Module for Satellite Imagery.
Uses Laplacian variance computation and edge energy analysis to detect blurry,
degraded, or out-of-focus satellite captures before comparison.
"""

import cv2
import numpy as np


def compute_laplacian_variance(image_input):
    """
    Calculate the variance of the Laplacian of an image.
    Higher values signify sharp edges and crisp features;
    lower values signify blurring or low-frequency smoothing.
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            raise ValueError(f"Could not read image from path: {image_input}")
    elif isinstance(image_input, np.ndarray):
        img = image_input
    else:
        raise TypeError("Input must be a valid file path or numpy array.")

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Compute 64-bit float Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(laplacian.var())
    return round(variance, 2)


def evaluate_image_quality(image_input, threshold=60.0):
    """
    Assess whether an image meets satellite quality thresholds.
    threshold: Configurable minimum Laplacian variance (default 60.0).
    Returns dict with variance, status, is_blurry flag, and actionable message.
    """
    variance = compute_laplacian_variance(image_input)

    if variance >= 100.0:
        quality_level = "High Quality / Sharp"
        is_blurry = False
        message = "Optimal image sharpness with crisp surface boundaries."
    elif variance >= threshold:
        quality_level = "Acceptable"
        is_blurry = False
        message = "Acceptable clarity for change detection analysis."
    else:
        quality_level = "Degraded / Blurry"
        is_blurry = True
        message = (
            f"Image Laplacian variance ({variance:.1f}) is below the acceptable threshold ({threshold:.1f}). "
            f"Fine structural changes or small structures may not be clearly resolvable."
        )

    return {
        "variance": variance,
        "threshold": threshold,
        "is_blurry": is_blurry,
        "quality_level": quality_level,
        "message": message
    }
