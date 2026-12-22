"""
Central Geospatial Intelligence Orchestration Platform.
Coordinates multi-source data ingestion, deep learning Siamese U-Net change detection,
climatological reanalysis, spectral biophysical indices, EtiologyNet neural classification,
statutory zoning, and regulatory legality assessment into a unified intelligence report.
"""

import os
import sys
import cv2
import numpy as np
from typing import Dict, Any, List
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from ml.environmental_context import fetch_historical_weather
from ml.spectral_indices import analyze_spectral_dynamics
from ml.spatial_zoning import evaluate_spatial_zoning, assess_anomaly_cluster_compliance
from ml.etiology_model import predict_change_etiology
from ml.legality_engine import evaluate_regulatory_compliance
from ml.temporal_engine import generate_monitoring_timeline


def generate_area_intelligence(
    lat: float,
    lon: float,
    from_date: str,
    to_date: str,
    before_img_bgr: np.ndarray,
    after_img_bgr: np.ndarray,
    change_magnitude: float,
    anomaly_boxes: List[Dict[str, Any]],
    valid_mask: np.ndarray = None,
    area_size: float = 0.01,
    image_quality: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Generate comprehensive multi-source geospatial environmental and legal intelligence.
    """
    # 1. Image Conversion to RGB
    before_rgb = cv2.cvtColor(before_img_bgr, cv2.COLOR_BGR2RGB)
    after_rgb = cv2.cvtColor(after_img_bgr, cv2.COLOR_BGR2RGB)

    # 2. Parallel Climate Reanalysis and Spatial Hydrography Evaluation
    geo_bounds = {
        "tl_lat": lat + area_size,
        "tl_lon": lon - area_size,
        "br_lat": lat - area_size,
        "br_lon": lon + area_size
    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_weather = executor.submit(fetch_historical_weather, lat, lon, from_date, to_date)
        future_zoning = executor.submit(
            evaluate_spatial_zoning,
            lat, lon, area_size=area_size, anomaly_boxes=anomaly_boxes, geo_bounds=geo_bounds
        )
        # 3. Biophysical Spectral Indices (VARI, GLI, NDWI, Built-up) computed concurrently on CPU
        spectral_intel = analyze_spectral_dynamics(before_rgb, after_rgb, valid_mask=valid_mask)
        
        weather_intel = future_weather.result()
        zoning_intel = future_zoning.result()

    # 5. Enrich Anomaly Boxes with Spatial Proximity & Coordinates (reuses already-fetched water features)
    enriched_boxes = assess_anomaly_cluster_compliance(
        anomaly_boxes, lat, lon, area_size=area_size,
        prefetched_zoning=zoning_intel
    )

    # 6. Deep Learning Change Etiology Classification (EtiologyNet)
    duration_days = (
        weather_intel.get("summary", {}).get("duration_days")
        or 180
    )
    etiology_intel = predict_change_etiology(
        change_magnitude=change_magnitude,
        spectral_metrics=spectral_intel,
        climate_summary=weather_intel,
        spatial_zoning=zoning_intel,
        duration_days=int(duration_days)
    )

    # 7. Regulatory Compliance & Legality Risk Assessment
    compliance_intel = evaluate_regulatory_compliance(
        etiology_result=etiology_intel,
        spatial_zoning=zoning_intel,
        spectral_metrics=spectral_intel,
        change_magnitude=change_magnitude,
        anomaly_boxes=enriched_boxes,
        image_quality=image_quality
    )

    # 8. Multi-Date Temporal Timeline & Trajectory
    temporal_intel = generate_monitoring_timeline(
        lat=lat,
        lon=lon,
        start_date=from_date,
        end_date=to_date,
        weather_summary=weather_intel
    )

    # Remove internal transient cache key before JSON persistence
    zoning_intel_clean = {k: v for k, v in zoning_intel.items() if k != "_water_features_cache"}

    return {
        "status": "success",
        "coordinates": {"latitude": lat, "longitude": lon, "area_size_deg": area_size},
        "observation_window": {"from_date": from_date, "to_date": to_date},
        "environmental_weather": weather_intel,
        "spectral_biophysical": spectral_intel,
        "spatial_zoning": zoning_intel_clean,
        "enriched_anomaly_boxes": enriched_boxes,
        "etiology_classification": etiology_intel,
        "regulatory_compliance": compliance_intel,
        "temporal_timeline": temporal_intel
    }
