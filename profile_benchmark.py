import time
import os
import sys
import json
import sqlite3
import cv2
import numpy as np
from datetime import datetime, date, timedelta

# Import project modules
from app import (
    fetch_satellite_image, harmonize_scenes_and_masks,
    evaluate_image_quality, publish_static_image,
    UPLOAD_FOLDER, DB_PATH, wgs84_quadrangle_area_m2,
    determine_neutral_alert, create_model_change_visualization
)
from ml.inference import run_model_inference, load_model, predict_change_probability
from ml.geospatial_intelligence import generate_area_intelligence
from ml.environmental_context import fetch_historical_weather
from ml.spectral_indices import analyze_spectral_dynamics
from ml.spatial_zoning import evaluate_spatial_zoning, assess_anomaly_cluster_compliance
from ml.etiology_model import predict_change_etiology
from ml.legality_engine import evaluate_regulatory_compliance
from ml.temporal_engine import generate_monitoring_timeline

def profile_run(cold=True):
    lat = 13.15974
    lon = 77.63589
    from_date = "2026-02-03"
    to_date = "2026-11-13"
    area_size = 0.01
    area_name = "Sri Venkateshwara College of Engineering, Bengaluru"
    safe_area = "SVCE_Benchmark"

    timings = {}
    total_start = time.perf_counter()

    # 1. Initialization
    t0 = time.perf_counter()
    sensitivity = "medium"
    custom_thresh = None
    timings["1_init"] = time.perf_counter() - t0

    # 2. Location processing & bounding-box generation
    t0 = time.perf_counter()
    geo_bounds = {
        "tl_lat": lat + area_size,
        "tl_lon": lon - area_size,
        "br_lat": lat - area_size,
        "br_lon": lon + area_size
    }
    study_area_m2 = round(wgs84_quadrangle_area_m2(lat - area_size, lat + area_size, lon - area_size, lon + area_size), 1)
    geodesic_area_km2 = round(study_area_m2 / 1e6, 3)
    timings["2_location_bounds"] = time.perf_counter() - t0

    # 3 & 4 & 5. Satellite acquisition (Search + Download + Screening)
    before_fname = f"before_{safe_area}_{from_date}.png"
    after_fname = f"after_{safe_area}_{to_date}.png"
    before_path = os.path.join(UPLOAD_FOLDER, before_fname)
    after_path = os.path.join(UPLOAD_FOLDER, after_fname)

    t0 = time.perf_counter()
    before_scene = fetch_satellite_image(lat, lon, from_date, before_path, area_size=area_size, area_name=area_name)
    timings["3_4_5_satellite_before"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    after_scene = fetch_satellite_image(lat, lon, to_date, after_path, area_size=area_size, area_name=area_name)
    timings["3_4_5_satellite_after"] = time.perf_counter() - t0

    # 6. Image alignment & preprocessing (Harmonization)
    t0 = time.perf_counter()
    _, _, valid_mask = harmonize_scenes_and_masks(
        before_path, after_path,
        before_mask=before_scene.get("clear_mask") if before_scene else None,
        after_mask=after_scene.get("clear_mask") if after_scene else None,
        target_size=(512, 512)
    )
    timings["6_image_alignment"] = time.perf_counter() - t0

    # Quality check
    t0 = time.perf_counter()
    before_quality = before_scene.get("quality") or evaluate_image_quality(before_path)
    after_quality = after_scene.get("quality") or evaluate_image_quality(after_path)
    timings["quality_evaluation"] = time.perf_counter() - t0

    # 7. Siamese U-Net Model loading / init
    t0 = time.perf_counter()
    model = load_model()
    timings["7_model_load"] = time.perf_counter() - t0

    # 8. Neural Network Inference
    t0 = time.perf_counter()
    b_bgr = cv2.imread(before_path)
    a_bgr = cv2.imread(after_path)
    prob_map = predict_change_probability(b_bgr, a_bgr, model=model)
    timings["8_nn_inference"] = time.perf_counter() - t0

    # 9 & 10. Change-mask generation + Connected components & clusters
    t0 = time.perf_counter()
    inf_res = run_model_inference(
        before_path, after_path,
        sensitivity=sensitivity,
        threshold_override=custom_thresh,
        valid_mask=valid_mask,
        min_area=250,
        geo_bounds=geo_bounds
    )
    timings["9_10_mask_and_clusters"] = time.perf_counter() - t0

    change_val = inf_res["changed_pixels"]
    changed_ratio = inf_res["changed_ratio"]
    boxes = inf_res["boxes"]
    model_name = inf_res["model_used"]

    # 11. Spectral Index calculations
    t0 = time.perf_counter()
    b_rgb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2RGB)
    a_rgb = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2RGB)
    spectral_intel = analyze_spectral_dynamics(b_rgb, a_rgb, valid_mask=valid_mask)
    timings["11_spectral_indices"] = time.perf_counter() - t0

    # 12. Weather API requests
    t0 = time.perf_counter()
    weather_intel = fetch_historical_weather(lat, lon, from_date, to_date)
    timings["12_weather_api"] = time.perf_counter() - t0

    # 13. Water-body discovery and geospatial calculations
    t0 = time.perf_counter()
    zoning_intel = evaluate_spatial_zoning(
        lat, lon, area_size=area_size, anomaly_boxes=boxes, geo_bounds=geo_bounds
    )
    enriched_boxes = assess_anomaly_cluster_compliance(boxes, lat, lon, area_size=area_size)
    timings["13_waterbody_zoning"] = time.perf_counter() - t0

    # 14. EtiologyNet prediction
    t0 = time.perf_counter()
    etiology_intel = predict_change_etiology(
        change_magnitude=changed_ratio,
        spectral_metrics=spectral_intel,
        climate_summary=weather_intel,
        spatial_zoning=zoning_intel
    )
    timings["14_etiologynet"] = time.perf_counter() - t0

    # 15. Regulatory assessment
    t0 = time.perf_counter()
    compliance_intel = evaluate_regulatory_compliance(
        etiology_result=etiology_intel,
        spatial_zoning=zoning_intel,
        spectral_metrics=spectral_intel,
        change_magnitude=changed_ratio,
        anomaly_boxes=enriched_boxes,
        image_quality={
            "cloud_cover": max(float(before_scene.get("cloud_cover") or 0.0), float(after_scene.get("cloud_cover") or 0.0)),
            "is_blurry": bool((before_quality and before_quality.get("is_blurry")) or (after_quality and after_quality.get("is_blurry")))
        }
    )
    timings["15_regulatory_assessment"] = time.perf_counter() - t0

    # Timeline
    t0 = time.perf_counter()
    temporal_intel = generate_monitoring_timeline(
        lat=lat, lon=lon, start_date=from_date, end_date=to_date, weather_summary=weather_intel
    )
    timings["temporal_timeline"] = time.perf_counter() - t0

    geospatial_intel = {
        "status": "success",
        "coordinates": {"latitude": lat, "longitude": lon, "area_size_deg": area_size},
        "observation_window": {"from_date": from_date, "to_date": to_date},
        "environmental_weather": weather_intel,
        "spectral_biophysical": spectral_intel,
        "spatial_zoning": zoning_intel,
        "enriched_anomaly_boxes": enriched_boxes,
        "etiology_classification": etiology_intel,
        "regulatory_compliance": compliance_intel,
        "temporal_timeline": temporal_intel
    }

    # Visualization generation
    t0 = time.perf_counter()
    viz_fname = f"change_test_{safe_area}.png"
    viz_path = os.path.join(UPLOAD_FOLDER, viz_fname)
    create_model_change_visualization(
        before_path, after_path, viz_path,
        binary_mask=inf_res["binary_mask"],
        boxes=boxes,
        changed_pixels=change_val,
        changed_ratio=changed_ratio,
        model_name=model_name
    )
    timings["visualization_render"] = time.perf_counter() - t0

    # 16. Database storage
    t0 = time.perf_counter()
    alert = determine_neutral_alert(changed_ratio, None)
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute("""
            INSERT INTO analysis (
                user_id, area_name, before_filename, after_filename, change_value,
                alert, latitude, longitude, from_date, to_date, before_scene_date,
                after_scene_date, before_clear_percent, after_clear_percent, changed_ratio,
                temporal_analysis_json, boxes_json, visualization_filename, area_size,
                geospatial_intelligence_json, status, model_name, changed_ratio_total,
                geodesic_area_km2, study_area_m2, pixel_resolution_m, pipeline_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            1, area_name, before_fname, after_fname, change_val,
            alert, lat, lon, from_date, to_date, before_scene.get("date") if before_scene else from_date,
            after_scene.get("date") if after_scene else to_date, 95.0, 95.0, changed_ratio,
            None, json.dumps(boxes), viz_fname, area_size,
            json.dumps(geospatial_intel), "success",
            model_name, changed_ratio, geodesic_area_km2, study_area_m2,
            inf_res.get("pixel_resolution_m"), "v2.0-profiler"
        ))
        test_id = c.lastrowid
        conn.commit()
    timings["16_db_storage"] = time.perf_counter() - t0

    # 17. Report Generation (HTML template render test)
    t0 = time.perf_counter()
    # Test rendering or report endpoint data structure preparation
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute("SELECT * FROM analysis WHERE id = ?", (test_id,))
        row = c.fetchone()
        row_dict = dict(row)
    timings["17_report_data_prep"] = time.perf_counter() - t0

    # Clean up test row
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.cursor().execute("DELETE FROM analysis WHERE id = ?", (test_id,))
        conn.commit()

    total_duration = time.perf_counter() - total_start
    timings["total_duration"] = total_duration

    return timings

if __name__ == "__main__":
    print("Running initial profile...")
    t = profile_run(cold=True)
    print("Stage timings (seconds):")
    for k, v in t.items():
        print(f"  {k}: {v:.4f}s")
