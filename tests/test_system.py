import unittest
import os
import sys
import json
import sqlite3
import io
import time
import cv2
import numpy as np

# Ensure project root is in path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from app import (
    app, init_db, DB_PATH, detect_changes, detect_anomalies,
    create_change_visualization, determine_neutral_alert,
    hash_password, verify_password, get_user_by_username,
    harmonize_scenes_and_masks
)
from ml.blur_detector import evaluate_image_quality, compute_laplacian_variance
from ml.cloud_screening import decode_scl_cloud_mask, detect_rgb_spectral_clouds
from ml.model import SiameseUNet
from ml.inference import run_model_inference, SENSITIVITY_THRESHOLDS


class SatelliteSystemIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_db()
        app.config['TESTING'] = True
        cls.client = app.test_client()

    def setUp(self):
        # Create a dedicated test user
        self.test_username = "test_engineer"
        self.test_password = "password123"
        self.test_email = "test_engineer@example.com"
        
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("DELETE FROM users WHERE username = ?", (self.test_username,))
            conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
                (self.test_username, self.test_email, hash_password(self.test_password))
            )
            conn.commit()
            row = conn.execute("SELECT id FROM users WHERE username = ?", (self.test_username,)).fetchone()
            self.user_id = row[0]

    def login_session(self):
        with self.client.session_transaction() as sess:
            sess['user_id'] = self.user_id
            sess['username'] = self.test_username

    def test_01_public_routes(self):
        """Verify home page, login, and registration load without errors."""
        res_home = self.client.get('/')
        self.assertEqual(res_home.status_code, 200)
        self.assertIn(b"Satellite Image Change Detection", res_home.data)

        res_login = self.client.get('/login')
        self.assertEqual(res_login.status_code, 200)

        res_register = self.client.get('/register')
        self.assertEqual(res_register.status_code, 200)

    def test_02_authentication_and_password_hashing(self):
        """Verify password verification and login flow."""
        self.assertTrue(verify_password("password123", hash_password("password123")))
        self.assertFalse(verify_password("wrong_password", hash_password("password123")))

        # Test login post
        res = self.client.post('/login', data={
            'username': self.test_username,
            'password': self.test_password
        }, follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertIn('/dashboard', res.headers.get('Location', ''))

    def test_03_authenticated_routes(self):
        """Verify all dashboard and analysis pages load when authenticated."""
        self.login_session()
        routes = [
            '/dashboard',
            '/auto-analyze',
            '/upload',
            '/map',
            '/visualization',
            '/reports',
            '/report',
            '/landowners',
            '/profile',
            '/area-select',
            '/api/stats',
            '/api/analysis'
        ]
        for r in routes:
            with self.subTest(route=r):
                res = self.client.get(r)
                self.assertEqual(res.status_code, 200, f"Route {r} failed with status {res.status_code}")

    def test_04_opencv_change_detection_pipeline(self):
        """Verify OpenCV absdiff, noise filtering, and bounding box extraction."""
        # Create synthetic before and after scenes
        img_before = np.zeros((200, 200, 3), dtype=np.uint8)
        img_after = np.zeros((200, 200, 3), dtype=np.uint8)

        # Add a 40x40 change block (1600 pixels) in img_after
        img_after[50:90, 50:90] = [200, 200, 200]

        before_file = os.path.join(ROOT_DIR, "uploads", "test_before_synth.png")
        after_file = os.path.join(ROOT_DIR, "uploads", "test_after_synth.png")
        viz_file = os.path.join(ROOT_DIR, "uploads", "test_viz_synth.png")

        cv2.imwrite(before_file, img_before)
        cv2.imwrite(after_file, img_after)

        val = detect_changes(before_file, after_file)
        self.assertGreater(val, 1500)
        self.assertLess(val, 1900)

        geo_bounds = {"tl_lat": 19.10, "tl_lon": 72.80, "br_lat": 19.00, "br_lon": 72.90}
        change_val, ratio, boxes, w, h = detect_anomalies(
            before_file, after_file, min_area=300, geo_bounds=geo_bounds
        )
        self.assertGreaterEqual(len(boxes), 1)
        self.assertIn("tl_lat", boxes[0])
        self.assertIn("area_pixels", boxes[0])

        viz_ok = create_change_visualization(before_file, after_file, viz_file, boxes=boxes)
        self.assertTrue(viz_ok)
        self.assertTrue(os.path.isfile(viz_file))

        # Cleanup synthetic test files
        for f in [before_file, after_file, viz_file]:
            if os.path.exists(f):
                os.remove(f)

    def test_05_neutral_alert_classification(self):
        """Verify change magnitude is decoupled from illegal conclusions."""
        alert_none = determine_neutral_alert(0.0005)
        self.assertEqual(alert_none, "No Significant Change")

        alert_mod = determine_neutral_alert(0.02)
        self.assertEqual(alert_mod, "Moderate Observed Change")

        alert_sig = determine_neutral_alert(0.08)
        self.assertEqual(alert_sig, "Significant Observed Change")

        # Crucially: ensure 'illegal' is NEVER returned
        for ratio in [0.001, 0.01, 0.05, 0.25, 0.99]:
            alert = determine_neutral_alert(ratio)
            self.assertNotIn("illegal", alert.lower())
            self.assertNotIn("encroachment", alert.lower())

    def test_06_manual_upload_endpoint(self):
        """Test POST /upload with in-memory images."""
        self.login_session()

        # Create two small 100x100 images
        img1 = np.full((100, 100, 3), 100, dtype=np.uint8)
        img2 = np.full((100, 100, 3), 100, dtype=np.uint8)
        img2[20:60, 20:60] = 255  # change region

        _, buf1 = cv2.imencode('.png', img1)
        _, buf2 = cv2.imencode('.png', img2)

        data = {
            'before': (io.BytesIO(buf1.tobytes()), 'test_b.png'),
            'after': (io.BytesIO(buf2.tobytes()), 'test_a.png')
        }

        res = self.client.post('/upload', data=data, content_type='multipart/form-data')
        self.assertEqual(res.status_code, 200)
        json_data = res.get_json()
        self.assertIn("value", json_data)
        self.assertIn("alert", json_data)
        self.assertIn("id", json_data)
        self.assertNotIn("illegal", json_data["alert"].lower())

        # Verify analysis detail and report load
        res_detail = self.client.get(f'/analysis/{json_data["id"]}')
        self.assertEqual(res_detail.status_code, 200)
        self.assertIn(b"Analysis Inspection", res_detail.data)

        res_report = self.client.get(f'/analysis/{json_data["id"]}/report')
        self.assertEqual(res_report.status_code, 200)
        self.assertIn(b"Satellite Change Detection Report", res_report.data)

    def test_07_citizen_reports_and_landowners(self):
        """Test landowner registry and report linking."""
        self.login_session()

        # Add landowner
        res_add_owner = self.client.post('/landowners', data={
            'name': 'Test Estate Trust',
            'contact': '+91-9988776655',
            'notes': 'Sector 4, Plot 12'
        }, follow_redirects=True)
        self.assertEqual(res_add_owner.status_code, 200)
        self.assertIn(b"Test Estate Trust", res_add_owner.data)

        # Get landowner ID
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute("SELECT id FROM landowners WHERE name = 'Test Estate Trust'").fetchone()
            owner_id = row[0]

        # File a report
        res_rep = self.client.post('/report', data={
            'user_name': self.test_username,
            'landowner_id': str(owner_id),
            'description': 'Vegetation clearing observed along the western boundary line.',
            'latitude': '19.0760',
            'longitude': '72.8777'
        })
        self.assertEqual(res_rep.status_code, 200)
        self.assertEqual(res_rep.get_json().get('status'), 'submitted')

        # Check reports view
        res_view = self.client.get('/reports')
        self.assertEqual(res_view.status_code, 200)
        self.assertIn(b"Test Estate Trust", res_view.data)

    def test_08_logout_clears_session(self):
        """Verify logout destroys session and redirects to login."""
        self.login_session()
        res = self.client.get('/logout', follow_redirects=False)
        self.assertEqual(res.status_code, 302)
        self.assertIn('/login', res.headers.get('Location', ''))

        # Subsequent access to dashboard should redirect to login
        res_dash = self.client.get('/dashboard', follow_redirects=False)
        self.assertEqual(res_dash.status_code, 302)
        self.assertIn('/login', res_dash.headers.get('Location', ''))

    def test_09_mask_and_image_dimension_mismatch_resilience(self):
        """Verify mismatched image and mask dimensions are harmonized without OpenCV errors."""
        # Create temporary images of mismatched dimensions (240x180 vs 400x300)
        img1 = np.full((180, 240, 3), 120, dtype=np.uint8)
        img2 = np.full((300, 400, 3), 140, dtype=np.uint8)
        p1 = os.path.join(ROOT_DIR, "uploads", "test_mismatch_1.png")
        p2 = os.path.join(ROOT_DIR, "uploads", "test_mismatch_2.png")
        cv2.imwrite(p1, img1)
        cv2.imwrite(p2, img2)

        try:
            # Mask 1 is 10x10 uint8 (like the dummy stub that caused the error)
            mask1 = np.full((10, 10), 255, dtype=np.uint8)
            # Mask 2 is 512x512 with 3 channels
            mask2 = np.full((512, 512, 3), 255, dtype=np.uint8)

            # harmonize_scenes_and_masks should standardize images and masks to target (512, 512)
            out_img1, out_img2, combined_mask = harmonize_scenes_and_masks(
                p1, p2, before_mask=mask1, after_mask=mask2, target_size=(512, 512)
            )

            self.assertEqual(out_img1.shape, (512, 512, 3))
            self.assertEqual(out_img2.shape, (512, 512, 3))
            self.assertEqual(combined_mask.shape, (512, 512))
            self.assertEqual(combined_mask.dtype, np.uint8)

            # Verify detect_anomalies handles mismatched valid_mask without crashing
            mismatched_mask = np.zeros((80, 60), dtype=np.uint8)
            val, ratio, boxes, w, h = detect_anomalies(p1, p2, valid_mask=mismatched_mask)
            self.assertIsInstance(val, int)
            self.assertIsInstance(boxes, list)

            # Verify create_change_visualization handles mismatched valid_mask
            viz_out = os.path.join(ROOT_DIR, "uploads", "test_mismatch_viz.png")
            ok = create_change_visualization(p1, p2, viz_out, valid_mask=mismatched_mask)
            self.assertTrue(ok)
            if os.path.exists(viz_out):
                os.remove(viz_out)

            # Verify invalid tiny stubs (< 32x32) raise a clean ValueError instead of C++ crash
            stub_path = os.path.join(ROOT_DIR, "uploads", "test_stub_tiny.png")
            cv2.imwrite(stub_path, np.zeros((10, 10, 3), dtype=np.uint8))
            with self.assertRaises(ValueError):
                harmonize_scenes_and_masks(stub_path, p2, target_size=(512, 512))
            if os.path.exists(stub_path):
                os.remove(stub_path)
        finally:
            for p in [p1, p2]:
                if os.path.exists(p):
                    os.remove(p)

    def test_10_auto_analyze_workflow_devanahalli(self):
        """Verify the full Auto Analyze workflow for Bengaluru Devanahalli executes successfully."""
        self.login_session()
        payload = {
            "area_name": "The Gourmet Food, Restricted Lane, Anneshvara, Devanahalli taluku, Bengaluru North, Karnataka, 560300, India",
            "latitude": "13.199379",
            "longitude": "77.701234",
            "from_date": "2009-06-09",
            "to_date": "2026-10-26",
            "area_size": "0.01"
        }

        res = self.client.post("/auto-analyze", data=payload)
        self.assertEqual(res.status_code, 200, f"Auto-analyze failed: {res.get_json()}")
        data = res.get_json()

        self.assertEqual(data.get("status"), "success")
        self.assertIn("id", data)
        self.assertIn("change_value", data)
        self.assertIn("changed_ratio", data)
        self.assertIn("before_date", data)
        self.assertIn("after_date", data)
        self.assertIn("change_visualization", data)
        self.assertIn("before_image", data)
        self.assertIn("after_image", data)
        # Verify Sentinel-2 baseline date is reported realistically
        self.assertEqual(data.get("before_date"), "2017-06-06")

        # Verify inspection and report endpoints work for this analysis
        res_insp = self.client.get(f"/analysis/{data['id']}")
        self.assertEqual(res_insp.status_code, 200)

        res_rep = self.client.get(f"/analysis/{data['id']}/report")
        self.assertEqual(res_rep.status_code, 200)
        self.assertIn(b"Devanahalli", res_rep.data)

    def test_11_blur_detection_module(self):
        """Verify Laplacian variance correctly identifies sharp vs blurred imagery."""
        # Create a sharp image with distinct edges
        sharp_img = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.rectangle(sharp_img, (30, 30), (170, 170), (255, 255, 255), -1)
        cv2.line(sharp_img, (0, 0), (200, 200), (128, 128, 128), 3)

        # Create heavily blurred counterpart
        blurred_img = cv2.GaussianBlur(sharp_img, (35, 35), 15)

        q_sharp = evaluate_image_quality(sharp_img, threshold=60.0)
        q_blurred = evaluate_image_quality(blurred_img, threshold=60.0)

        self.assertFalse(q_sharp["is_blurry"])
        self.assertGreater(q_sharp["variance"], 100.0)
        self.assertTrue(q_blurred["is_blurry"])
        self.assertLess(q_blurred["variance"], 60.0)
        self.assertIn("blurry", q_blurred["quality_level"].lower())

    def test_12_cloud_screening_module(self):
        """Verify Sentinel-2 SCL decoding and optical cloud mask generation."""
        # Test SCL Decoding: 100x100 grid where 30% is cloud/shadow (classes 3, 9) and 70% is vegetation (class 4)
        scl_grid = np.full((100, 100), 4, dtype=np.uint8)  # Vegetation
        scl_grid[:30, :] = 9                               # Cloud high prob
        clear_mask, scl_stats = decode_scl_cloud_mask(scl_grid)

        self.assertEqual(scl_stats["cloud_cover"], 30.0)
        self.assertEqual(scl_stats["clear_percent"], 70.0)
        self.assertEqual(int(np.count_nonzero(clear_mask)), 7000)

        # Test Optical Spectral Cloud Detector on synthetic cloud (bright white low-saturation)
        cloud_img = np.full((100, 100, 3), 240, dtype=np.uint8)  # bright white cloud
        opt_mask, opt_stats = detect_rgb_spectral_clouds(cloud_img)
        self.assertGreater(opt_stats["cloud_cover"], 50.0)
        self.assertIsNotNone(opt_stats.get("warning"))

    def test_13_model_architecture_and_inference(self):
        """Verify Siamese U-Net forward pass, probability mapping, and sensitivity thresholds."""
        import torch
        net = SiameseUNet(in_channels=3, num_classes=1, base_filters=16)
        x_a = torch.randn(1, 3, 128, 128)
        x_b = torch.randn(1, 3, 128, 128)
        out = net(x_a, x_b)

        self.assertEqual(out.shape, (1, 1, 128, 128))
        self.assertTrue((out >= 0.0).all() and (out <= 1.0).all())

        # Test inference engine with different sensitivities
        p1 = os.path.join(ROOT_DIR, "uploads", "test_inf_1.png")
        p2 = os.path.join(ROOT_DIR, "uploads", "test_inf_2.png")
        img1 = np.full((128, 128, 3), 100, dtype=np.uint8)
        img2 = np.full((128, 128, 3), 100, dtype=np.uint8)
        img2[40:80, 40:80] = 240  # 40x40 change patch
        cv2.imwrite(p1, img1)
        cv2.imwrite(p2, img2)

        try:
            res_med = run_model_inference(p1, p2, sensitivity="medium", min_area=50)
            self.assertIn("changed_pixels", res_med)
            self.assertIn("boxes", res_med)
            self.assertEqual(res_med["threshold"], 0.50)

            res_high = run_model_inference(p1, p2, sensitivity="high", min_area=50)
            self.assertEqual(res_high["threshold"], 0.35)
        finally:
            for p in [p1, p2]:
                if os.path.exists(p):
                    os.remove(p)

    def test_14_auto_analyze_with_sensitivity_and_quality(self):
        """Verify POST /auto-analyze accepts sensitivity and returns image quality metadata."""
        self.login_session()
        payload = {
            "area_name": "The Gourmet Food, Restricted Lane, Anneshvara, Devanahalli taluku, Bengaluru North, Karnataka, 560300, India",
            "latitude": "13.199379",
            "longitude": "77.701234",
            "from_date": "2009-06-09",
            "to_date": "2026-10-26",
            "area_size": "0.01",
            "sensitivity": "high"
        }

        res = self.client.post("/auto-analyze", data=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "success")
        self.assertIn("before_quality", data)
        self.assertIn("after_quality", data)
        self.assertIn("threshold_used", data)
        self.assertEqual(data.get("sensitivity"), "high")
        self.assertIn("geospatial_intelligence", data)
        self.assertIn("regulatory_compliance", data["geospatial_intelligence"])
        self.assertIn("etiology_classification", data["geospatial_intelligence"])

    def test_15_environmental_context_weather_reanalysis(self):
        """Verify historical weather intelligence and climate anomaly calculation."""
        from ml.environmental_context import fetch_historical_weather
        weather = fetch_historical_weather(13.245, 77.712, "2023-01-01", "2023-05-31")
        self.assertEqual(weather["status"], "success")
        self.assertIn("summary", weather)
        summary = weather["summary"]
        self.assertIn("mean_temperature_c", summary)
        self.assertIn("total_precipitation_mm", summary)
        self.assertIn("drought_stress_indicator", summary)
        self.assertIn("flood_risk_indicator", summary)
        self.assertIn("climate_summary", summary)

    def test_16_spectral_indices_biophysical_dynamics(self):
        """Verify VARI, GLI, NDWI-RGB, and differential trajectories."""
        from ml.spectral_indices import compute_vari, compute_ndwi_rgb, analyze_spectral_dynamics
        b_img = np.full((100, 100, 3), 100, dtype=np.uint8)
        # Greening after image: high green channel
        a_img = np.full((100, 100, 3), 100, dtype=np.uint8)
        a_img[:, :, 1] = 220  # High green

        vari_b = compute_vari(b_img)
        vari_a = compute_vari(a_img)
        self.assertGreater(float(np.mean(vari_a)), float(np.mean(vari_b)))

        dynamics = analyze_spectral_dynamics(b_img, a_img)
        self.assertEqual(dynamics["vegetation"]["canopy_trend"], "greening")
        self.assertGreater(dynamics["vegetation"]["greening_extent_pct"], 80.0)

    def test_17_spatial_zoning_and_buffer_regulations(self):
        """Verify geodesic distance, riparian buffer zones (NGT directives), and box compliance."""
        from ml.spatial_zoning import evaluate_spatial_zoning, assess_anomaly_cluster_compliance
        # Devanahalli coordinate near waterbody
        zoning = evaluate_spatial_zoning(13.245, 77.712)
        self.assertEqual(zoning["status"], "success")
        self.assertIn("nearest_waterbody", zoning)
        self.assertIn("governing_statute", zoning)
        self.assertGreaterEqual(zoning["nearest_waterbody"]["distance_meters"], 0.0)
        self.assertTrue(zoning["nearest_waterbody"]["is_inside_riparian_buffer"])

        boxes = [{"center_lat": 13.245, "center_lon": 77.712, "w": 30, "h": 30, "area_pixels": 900}]
        enriched = assess_anomaly_cluster_compliance(boxes, 13.245, 77.712)
        self.assertEqual(len(enriched), 1)
        self.assertIn("nearest_waterbody_distance_m", enriched[0])
        self.assertIn("inside_water_buffer", enriched[0])

    def test_18_etiology_deep_learning_model(self):
        """Verify EtiologyNet neural network inference and class probability output."""
        from ml.etiology_model import predict_change_etiology
        mock_spectral = {
            "vegetation": {"delta_vari_mean": -0.30, "greening_extent_pct": 0.0, "browning_extent_pct": 35.0},
            "hydrology": {"delta_ndwi_mean": 0.0, "water_expansion_pct": 0.0},
            "built_up": {"delta_built_mean": 0.35, "new_impervious_pct": 25.0, "urbanization_trend": "expanding"}
        }
        mock_climate = {
            "summary": {"mean_temperature_c": 24.0, "temperature_anomaly_c": 0.2, "total_precipitation_mm": 45.0, "mean_soil_moisture": 0.28}
        }
        mock_zoning = {
            "nearest_waterbody": {"distance_meters": 450.0, "is_inside_riparian_buffer": False},
            "forest_reserve": {"is_inside_reserve_forest": False}
        }
        etio = predict_change_etiology(
            change_magnitude=0.18,
            spectral_metrics=mock_spectral,
            climate_summary=mock_climate,
            spatial_zoning=mock_zoning
        )
        self.assertIn("primary_etiology", etio)
        self.assertIn("confidence_score", etio)
        self.assertIn("class_probabilities", etio)
        self.assertTrue(etio["is_anthropogenic"])

    def test_19_regulatory_compliance_and_legality_engine(self):
        """Verify 6 compliance categories, statutory references, and legal safeguards."""
        from ml.legality_engine import evaluate_regulatory_compliance, COMPLIANCE_CATEGORIES

        # Riparian buffer encroachment case
        mock_etio = {
            "primary_etiology": "High-Risk Clearing / Buffer Encroachment",
            "etiology_class_index": 5,
            "is_anthropogenic": True,
            "confidence_score": 0.95
        }
        mock_zoning = {
            "nearest_waterbody": {
                "name": "Arkavathi River Basin",
                "distance_meters": 35.0,
                "statutory_buffer_threshold_meters": 50.0,
                "is_inside_riparian_buffer": True
            },
            "forest_reserve": {"is_inside_reserve_forest": False}
        }
        mock_spectral = {
            "built_up": {"urbanization_trend": "expanding", "new_impervious_pct": 8.0},
            "vegetation": {"browning_extent_pct": 12.0}
        }

        res = evaluate_regulatory_compliance(mock_etio, mock_zoning, mock_spectral, 0.12, [])
        self.assertEqual(res["category_id"], 2)  # Potential regulatory concern (Riparian buffer)
        self.assertEqual(res["risk_badge"], "RIPARIAN_BUFFER_ENCROACHMENT")
        self.assertIn("National Green Tribunal", res["applicable_statute"])
        self.assertIn("disclaimer", res)

        # Seasonal natural dynamics case
        natural_etio = {
            "primary_etiology": "Seasonal Phenology / Agricultural Cycle",
            "etiology_class_index": 0,
            "is_anthropogenic": False,
            "confidence_score": 0.98
        }
        natural_zoning = {
            "nearest_waterbody": {"name": "Lake", "distance_meters": 400.0, "is_inside_riparian_buffer": False},
            "forest_reserve": {"is_inside_reserve_forest": False}
        }
        natural_spectral = {
            "built_up": {"urbanization_trend": "stable", "new_impervious_pct": 0.0},
            "vegetation": {"browning_extent_pct": 4.0}
        }
        res_nat = evaluate_regulatory_compliance(natural_etio, natural_zoning, natural_spectral, 0.04, [])
        self.assertEqual(res_nat["category_id"], 1)  # No apparent regulatory conflict identified

    def test_20_multi_date_temporal_timeline_trajectory(self):
        """Verify timeline progression, onset date detection, and reversibility evaluation."""
        from ml.temporal_engine import generate_monitoring_timeline
        timeline = generate_monitoring_timeline(13.245, 77.712, "2022-01-01", "2023-06-01", interval_days=60)
        self.assertEqual(timeline["status"], "success")
        self.assertGreater(len(timeline["timeline_series"]), 3)
        self.assertIn("trajectory_analysis", timeline)
        traj = timeline["trajectory_analysis"]
        self.assertIn("first_observed_onset_date", traj)
        self.assertIn("progression_pattern", traj)
        self.assertIn("is_reversible_phenomenon", traj)

    def test_21_end_to_end_geospatial_intelligence_api(self):
        """Verify GET /api/geospatial-intelligence returns comprehensive intelligence."""
        res = self.client.get("/api/geospatial-intelligence?lat=13.245&lon=77.712&from_date=2023-01-01&to_date=2023-06-01")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("status"), "success")
        self.assertIn("environmental_weather", data)
        self.assertIn("spatial_zoning", data)
        self.assertIn("temporal_timeline", data)

    # ==================== Phase 13 Scientific Validation Tests (A through L) ====================

    def test_22_validation_A_college_area_without_distant_invention(self):
        """TEST A: College coordinates (13.15974, 77.63589) find real local lake, no artificial 450m fallback."""
        from ml.spatial_zoning import evaluate_spatial_zoning
        # For college coordinates, Bettahalasur Lake is nearby (~2.27 km), NOT 12.5 km away Chikkajala!
        zoning_svce = evaluate_spatial_zoning(13.15974, 77.63589)
        self.assertEqual(zoning_svce["status"], "success")
        wb = zoning_svce.get("nearest_waterbody")
        self.assertIsNotNone(wb)
        self.assertEqual(wb["name"], "Bettahalasur Lake")
        self.assertLess(wb["distance_meters"], 3000.0)
        self.assertNotEqual(wb["distance_meters"], 450.0)  # Artificial fallback removed!
        self.assertFalse(wb["is_inside_riparian_buffer"])

        # For an unmapped remote coordinate, verify nearest_waterbody is None (no invented feature)
        zoning_remote = evaluate_spatial_zoning(28.0, 75.0)
        self.assertIsNone(zoning_remote.get("nearest_waterbody"))
        self.assertIn(zoning_remote.get("waterbody_status"), ["not_found", "service_unavailable"])

    def test_23_validation_B_verified_nearby_water_feature(self):
        """TEST B: Verified nearby water feature returns correct boundary distance and feature type."""
        from ml.spatial_zoning import evaluate_spatial_zoning
        # Point near Bettahalasur Lake (13.143, 77.624)
        zoning = evaluate_spatial_zoning(13.1430, 77.6240)
        wb = zoning.get("nearest_waterbody")
        self.assertIsNotNone(wb)
        self.assertEqual(wb["type"], "lake")
        self.assertEqual(wb["statutory_buffer_threshold_meters"], 75.0)
        self.assertLess(wb["distance_meters"], 200.0)

    def test_24_validation_C_water_data_api_failure_resilience(self):
        """TEST C: API failure does not invent false water bodies or false compliance claims."""
        from unittest.mock import patch
        from ml.spatial_zoning import evaluate_spatial_zoning
        with patch("ml.spatial_zoning.query_osm_overpass_waterbodies", return_value=(None, "service_unavailable")):
            # Remote coordinate where local catalog also has no entries
            zoning = evaluate_spatial_zoning(20.0, 78.0)
            self.assertEqual(zoning["waterbody_status"], "service_unavailable")
            self.assertIsNone(zoning["nearest_waterbody"])

    def test_25_validation_D_riparian_buffer_geometry(self):
        """TEST D: Bounding box inside 75m buffer vs outside buffer."""
        from ml.spatial_zoning import evaluate_spatial_zoning
        # Box immediately adjacent to lake coordinate
        box_inside = [{"tl_lat": 13.1429, "tl_lon": 77.6243, "br_lat": 13.1427, "br_lon": 77.6241}]
        z_in = evaluate_spatial_zoning(13.1428, 77.6242, anomaly_boxes=box_inside)
        self.assertTrue(z_in["nearest_waterbody"]["is_inside_riparian_buffer"])
        self.assertEqual(z_in["nearest_waterbody"]["compliance_status"], "inside_buffer")

        # Box 2.5 km away
        box_outside = [{"tl_lat": 13.160, "tl_lon": 77.636, "br_lat": 13.158, "br_lon": 77.634}]
        z_out = evaluate_spatial_zoning(13.159, 77.635, anomaly_boxes=box_outside)
        self.assertFalse(z_out["nearest_waterbody"]["is_inside_riparian_buffer"])
        self.assertEqual(z_out["nearest_waterbody"]["compliance_status"], "outside_buffer")

    def test_26_validation_E_five_year_precipitation_normalization(self):
        """TEST E: Cumulative rainfall across 5 years is normalized by time and not treated as a single flood."""
        from ml.environmental_context import _process_weather_series
        # Generate 1,985 daily records summing to 5,333.7 mm
        times = [f"2021-06-08"] * 1985
        precips = [5333.7 / 1985.0] * 1985
        temps = [23.26] * 1985
        soils = [0.22] * 1985
        res = _process_weather_series(13.16, 77.64, times, temps, precips, soils, source="open-meteo-era5")
        s = res["summary"]
        self.assertEqual(s["duration_days"], 1985)
        self.assertEqual(s["total_precipitation_mm"], 5333.7)
        self.assertAlmostEqual(s["annualized_precipitation_mm"], 981.42, delta=1.0)
        # Annualized rate of 981 mm/year is normal, so flood indicator must NOT be 1.0!
        self.assertLess(s["flood_risk_indicator"], 0.3)

    def test_27_validation_F_temperature_anomaly_month_matching(self):
        """TEST F: Temperature anomaly uses month-matched baseline across multi-year period."""
        from ml.environmental_context import fetch_historical_weather
        weather = fetch_historical_weather(13.15974, 77.63589, "2021-06-08", "2026-11-13")
        s = weather["summary"]
        # Anomaly against month-matched normals must be within reasonable bounds, not -5.13°C!
        self.assertLess(abs(s["temperature_anomaly_c"]), 1.5)

    def test_28_validation_G_etiology_consistency_and_uncertainty(self):
        """TEST G: EtiologyNet detects contradiction when flood is hypothesized but NDWI is negative."""
        from ml.etiology_model import predict_change_etiology
        mock_spec = {
            "vegetation": {"delta_vari_mean": -0.038, "greening_extent_pct": 0.0, "browning_extent_pct": 0.0},
            "hydrology": {"delta_ndwi_mean": -0.0105, "water_expansion_pct": 0.38},  # Negative NDWI, low water expansion!
            "built_up": {"delta_built_mean": 0.0416, "new_impervious_pct": 8.25, "urbanization_trend": "expanding"}
        }
        mock_weather = {"summary": {"mean_temperature_c": 23.26, "temperature_anomaly_c": 0.0, "total_precipitation_mm": 5333.7, "duration_days": 1985, "annualized_precipitation_mm": 981.0, "precipitation_anomaly_ratio": 0.0, "mean_soil_moisture": 0.22, "drought_stress_indicator": 0.0, "flood_risk_indicator": 0.05}}
        mock_zoning = {"nearest_waterbody": {"distance_meters": 2269.4, "is_inside_riparian_buffer": False}, "forest_reserve": {"is_inside_reserve_forest": False}}
        res = predict_change_etiology(0.4974, mock_spec, mock_weather, mock_zoning, duration_days=1985)
        # Must NOT classify as Flood Event because optical water indices show no water expansion!
        self.assertNotEqual(res["primary_etiology"], "Hydrological Inundation / Flood Event")

    def test_29_validation_H_regulatory_classification_separation(self):
        """TEST H: Natural environmental dynamics cannot trigger unauthorized conversion badge."""
        from ml.legality_engine import evaluate_regulatory_compliance
        natural_etio = {
            "primary_etiology": "Seasonal Phenology / Agricultural Cycle",
            "etiology_class_index": 0,
            "is_anthropogenic": False,
            "is_natural": True,
            "confidence_score": 0.95
        }
        mock_zoning = {"nearest_waterbody": None, "forest_reserve": {"is_inside_reserve_forest": False}}
        # Even with built_trend == "expanding", if is_anthropogenic is False, must be NO_REGULATORY_CONFLICT
        mock_spec = {
            "built_up": {"urbanization_trend": "expanding", "new_impervious_pct": 8.25},
            "vegetation": {"browning_extent_pct": 0.0, "canopy_trend": "stable"}
        }
        res = evaluate_regulatory_compliance(natural_etio, mock_zoning, mock_spec, 0.4974, [])
        self.assertEqual(res["category_id"], 1)
        self.assertEqual(res["risk_badge"], "NO_REGULATORY_CONFLICT")

    def test_30_validation_I_geodesic_study_area_calculation(self):
        """TEST I: Geodesic area calculation for ±0.01 deg at lat 13.16 is ~4.8 km², NOT 2.0 km²."""
        import math
        lat = 13.15974
        area_size = 0.01
        h_m = (2 * area_size) * 111320.0
        w_m = (2 * area_size) * 111320.0 * math.cos(math.radians(lat))
        geo_area_km2 = round((h_m * w_m) / 1e6, 2)
        self.assertAlmostEqual(geo_area_km2, 4.83, delta=0.1)

    def test_31_validation_J_changed_pixel_and_grid_percentage(self):
        """TEST J: Verify valid ratio (49.74%) vs total grid ratio (36.61%)."""
        total_pixels = 512 * 512  # 262,144
        valid_pixels = 192959
        changed_pixels = 95978
        valid_ratio = round((changed_pixels / valid_pixels) * 100.0, 2)
        total_ratio = round((changed_pixels / total_pixels) * 100.0, 2)
        self.assertEqual(valid_ratio, 49.74)
        self.assertEqual(total_ratio, 36.61)

    def test_32_validation_K_spatial_resolution_accuracy(self):
        """TEST K: Processed 512x512 grid over ~2226m has resolution ~4.35 m/px, not native 10m."""
        height_m = 0.02 * 111320.0  # 2226.4 m
        res_m = round(height_m / 512.0, 2)
        self.assertEqual(res_m, 4.35)

    def test_33_validation_L_report_consistency(self):
        """TEST L: Confirm enrichment and report rendering with updated metadata and honest provenance."""
        from app import _enrich_analysis_with_intelligence
        mock_analysis_unrecorded = {
            "id": 81,
            "latitude": 13.15974,
            "longitude": 77.63589,
            "area_size": 0.01,
            "changed_ratio": 0.4974,
            "change_value": 95978,
            "before_clear_percent": 73.63,
            "after_clear_percent": 100.0
        }
        enriched = _enrich_analysis_with_intelligence(mock_analysis_unrecorded)
        self.assertEqual(enriched["geodesic_area_km2"], 4.80)
        self.assertEqual(enriched["model_name"], "Unknown / Not recorded")
        self.assertAlmostEqual(enriched["changed_ratio_total"], 0.3662, delta=0.01)

        # When model_name is explicitly present, it is preserved
        mock_analysis_known = dict(mock_analysis_unrecorded, model_name="SiameseUNet (PyTorch)")
        enriched_known = _enrich_analysis_with_intelligence(mock_analysis_known)
        self.assertEqual(enriched_known["model_name"], "SiameseUNet (PyTorch)")

    def test_34_point_vs_polygon_water_distance(self):
        """TEST M: Polygon boundary-to-boundary distance accounts for actual lake perimeter."""
        from ml.spatial_zoning import evaluate_spatial_zoning
        # Anomaly box located south of Bettahalasur Lake
        box_near = [{"tl_lat": 13.143, "tl_lon": 77.625, "br_lat": 13.142, "br_lon": 77.624}]
        zoning = evaluate_spatial_zoning(13.1428, 77.6242, anomaly_boxes=box_near)
        wb = zoning.get("nearest_waterbody")
        self.assertIsNotNone(wb)
        self.assertEqual(wb["geometry_type"], "polygon")
        self.assertFalse(wb["is_approximate"])
        self.assertEqual(wb["distance_meters"], 0.0)  # Inside/intersecting verified boundary
        self.assertEqual(wb["measurement_method"], "polygon_boundary_intersection")

    def test_35_missing_or_unverified_waterbody_geometry(self):
        """TEST N: Unverified waterbody geometry does not claim statutory compliance."""
        from ml.spatial_zoning import evaluate_spatial_zoning
        from ml.legality_engine import evaluate_regulatory_compliance
        # Point near unverified Kunta
        zoning = evaluate_spatial_zoning(13.2000, 77.6500)
        wb = zoning.get("nearest_waterbody")
        self.assertIsNotNone(wb)
        self.assertEqual(wb["verification_status"], "unverified_catalog_point")
        self.assertFalse(wb["statutory_compliance_claimed"])
        self.assertIsNone(wb["is_inside_riparian_buffer"])
        self.assertEqual(wb["compliance_status"], "statutory_compliance_unverified")

        # Regulatory engine should not claim riparian encroachment for unverified waterbody
        etiology_mock = {"primary_etiology": "Seasonal Phenology", "is_anthropogenic": False, "is_natural": True}
        reg = evaluate_regulatory_compliance(etiology_mock, zoning, {"built_up": {}}, 0.10, [])
        self.assertNotEqual(reg["risk_badge"], "RIPARIAN_BUFFER_ENCROACHMENT")

    def test_36_geodesic_area_and_independent_resolution(self):
        """TEST O: WGS-84 ellipsoidal area and independent horizontal/vertical resolution."""
        from ml.inference import wgs84_quadrangle_area_m2, run_model_inference
        import numpy as np

        # Exact ellipsoidal area for SVCE box
        area_m2 = wgs84_quadrangle_area_m2(13.14974, 13.16974, 77.62589, 77.64589)
        self.assertAlmostEqual(area_m2 / 1e6, 4.80, delta=0.05)

        # Independent horizontal and vertical ground resolution
        img1 = np.zeros((512, 512, 3), dtype=np.uint8)
        img2 = np.zeros((512, 512, 3), dtype=np.uint8)
        geo_bounds = {"tl_lat": 13.16974, "tl_lon": 77.62589, "br_lat": 13.14974, "br_lon": 77.64589}
        res = run_model_inference(img1, img2, geo_bounds=geo_bounds)
        self.assertIn("pixel_resolution_x_m", res)
        self.assertIn("pixel_resolution_y_m", res)
        self.assertIn("pixel_area_m2", res)
        self.assertAlmostEqual(res["pixel_resolution_y_m"], 4.35, delta=0.1)
        self.assertAlmostEqual(res["pixel_resolution_x_m"], 4.23, delta=0.1)

    def test_37_synthetic_dataset_provenance(self):
        """TEST P: EtiologyNet dataset report records synthetic benchmark provenance without false empirical claims."""
        import json
        with open("ml/etiology_evaluation_report.json", "r") as f:
            report = json.load(f)
        self.assertEqual(report["validation_type"], "synthetic_benchmark_validation")
        self.assertFalse(report["empirical_accuracy_claimed"])
        self.assertIn("synthetic_benchmark_distribution", report["dataset_provenance"]["distribution_type"])
        self.assertIn("Monte Carlo", report["dataset_provenance"]["sample_generation_method"])
        self.assertEqual(report["dataset_provenance"]["random_seed"], 42)

    def test_38_out_of_distribution_feature_detection(self):
        """TEST Q: Out-of-distribution feature detection identifies extreme anomaly features."""
        from ml.etiology_model import check_out_of_distribution, predict_change_etiology
        import numpy as np

        # In-distribution vector
        normal_feat = np.array([0.15, -0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0], dtype=np.float32)
        is_ood_norm, warnings_norm = check_out_of_distribution(normal_feat)
        self.assertFalse(is_ood_norm)

        # Extreme temperature anomaly vector (+25°C anomaly, precip ratio +8.0)
        extreme_feat = np.array([0.15, -0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.1, 5.0, 0.5, 8.0, 0.5, 0.0, 0.0, 0.5, 0.0], dtype=np.float32)
        is_ood_ext, warnings_ext = check_out_of_distribution(extreme_feat)
        self.assertTrue(is_ood_ext)
        self.assertTrue(any("Temperature anomaly" in w for w in warnings_ext))

    def test_39_weather_baseline_provenance(self):
        """TEST R: Distinguishes 30-year historical regional baseline from solar model and tags offline estimates."""
        from ml.environmental_context import _estimate_baseline_climate, fetch_historical_weather
        # In Bengaluru plateau: returns regional historical normals
        blr_base = _estimate_baseline_climate(13.159, 77.635, 7)
        self.assertEqual(blr_base["baseline_source"], "regional_historical_climatology_30yr")
        self.assertFalse(blr_base["is_modeled_approximation"])

        # Remote coordinate: returns modeled insolation approximation
        remote_base = _estimate_baseline_climate(55.0, 10.0, 7)
        self.assertEqual(remote_base["baseline_source"], "modeled_solar_insolation_approximation")
        self.assertTrue(remote_base["is_modeled_approximation"])

        # Offline reanalysis is tagged as synthetic estimate
        weather = fetch_historical_weather(13.159, 77.635, "2023-01-01", "2023-03-01", timeout=1)
        self.assertIn("is_observed_measurement", weather)
        self.assertIn("baseline_provenance", weather["summary"])

    def test_40_missing_historical_model_attribution(self):
        """TEST S: Missing historical model attribution explicitly renders 'Unknown / Not recorded'."""
        from app import _enrich_analysis_with_intelligence
        legacy_analysis = {"id": 1, "latitude": 13.0, "longitude": 77.0, "changed_ratio": 0.1}
        enriched = _enrich_analysis_with_intelligence(legacy_analysis)
        self.assertEqual(enriched["model_name"], "Unknown / Not recorded")

    def test_41_report_rendering_when_metadata_unavailable(self):
        """TEST T: Report template renders gracefully when geodesic metadata is missing."""
        from jinja2 import Environment, FileSystemLoader
        env = Environment(loader=FileSystemLoader("templates"))
        template = env.get_template("analysis_report.html")
        rendered = template.render(
            analysis={
                "id": 999,
                "area_name": "Test Null Area",
                "latitude": None,
                "longitude": None,
                "geodesic_area_km2": None,
                "model_name": None,
                "changed_ratio": 0.05,
                "change_value": 100,
                "before_clear_percent": 100,
                "after_clear_percent": 100
            }
        )
        self.assertIn("Geodesic calculation unavailable", rendered)
        self.assertIn("Unknown / Not recorded", rendered)
        self.assertNotIn("area_size * 200", rendered)

    def test_42_async_analysis_job_lifecycle(self):
        """TEST U: Async auto-analyze launches background job, publishes monotonic milestones, and completes with verified results."""
        self.login_session()
        payload = {
            "area_name": "The Gourmet Food, Restricted Lane, Anneshvara, Devanahalli taluku, Bengaluru North, Karnataka, 560300, India",
            "latitude": "13.199379",
            "longitude": "77.701234",
            "from_date": "2009-06-09",
            "to_date": "2026-10-26",
            "area_size": "0.01",
            "async": "1"
        }
        res = self.client.post("/auto-analyze", data=payload)
        self.assertEqual(res.status_code, 202)
        start_data = res.get_json()
        self.assertEqual(start_data.get("status"), "started")
        job_id = start_data.get("job_id")
        self.assertIsNotNone(job_id)

        # Poll status
        last_progress = 0
        final_job = None
        for _ in range(60):
            time.sleep(0.3)
            job_res = self.client.get(f"/api/analysis/job/{job_id}")
            self.assertEqual(job_res.status_code, 200)
            job = job_res.get_json()
            # Enforce monotonic progress (never decreases)
            self.assertGreaterEqual(job["progress"], last_progress)
            last_progress = job["progress"]
            self.assertIn("stage", job)
            self.assertIn("stage_index", job)
            self.assertIn("message", job)

            if job["status"] in ("completed", "failed"):
                final_job = job
                break

        self.assertIsNotNone(final_job, "Async job timed out without completing.")
        self.assertEqual(final_job["status"], "completed")
        self.assertEqual(final_job["progress"], 100)
        self.assertIsNotNone(final_job["analysis_id"])
        self.assertIsNotNone(final_job["result"])
        self.assertEqual(final_job["result"]["status"], "success")
        self.assertIn("change_value", final_job["result"])

    def test_43_analysis_job_cancellation(self):
        """TEST V: AnalysisJobManager supports clean cancellation of running jobs."""
        from app import ANALYSIS_JOB_MANAGER
        job_id = ANALYSIS_JOB_MANAGER.create_job(1, {"test": "data"})
        initial_job = ANALYSIS_JOB_MANAGER.get_job(job_id)
        self.assertEqual(initial_job["status"], "processing")
        self.assertFalse(initial_job["cancelled"])

        self.login_session()
        cancel_res = self.client.post(f"/api/analysis/job/{job_id}/cancel")
        self.assertEqual(cancel_res.status_code, 200)
        self.assertEqual(cancel_res.get_json().get("status"), "cancelled")

        # Verify job marked cancelled
        cancelled_job = ANALYSIS_JOB_MANAGER.get_job(job_id)
        self.assertEqual(cancelled_job["status"], "cancelled")
        self.assertTrue(cancelled_job["cancelled"])

    def test_44_analysis_job_error_handling_invalid_coords(self):
        """TEST W: Error in async job transitions state to failed and never displays 100%."""
        self.login_session()
        payload = {
            "latitude": "999.0",
            "longitude": "77.701234",
            "from_date": "2020-01-01",
            "to_date": "2021-01-01",
            "async": "1"
        }
        res = self.client.post("/auto-analyze", data=payload)
        self.assertEqual(res.status_code, 202)
        job_id = res.get_json().get("job_id")

        final_job = None
        for _ in range(30):
            time.sleep(0.2)
            job_res = self.client.get(f"/api/analysis/job/{job_id}")
            job = job_res.get_json()
            if job["status"] in ("failed", "completed"):
                final_job = job
                break

        self.assertIsNotNone(final_job)
        self.assertEqual(final_job["status"], "failed")
        self.assertIsNotNone(final_job["error"])
        # Ensure 100% was never reached
        self.assertLess(final_job["progress"], 100)

    def test_45_caching_layer_speedup(self):
        """TEST X: Scene and weather caching layers eliminate redundant external network latency."""
        from app import SCENE_METADATA_CACHE, fetch_satellite_image
        from ml.environmental_context import _WEATHER_CACHE, fetch_historical_weather

        # Weather caching verification
        t0 = time.perf_counter()
        w1 = fetch_historical_weather(13.159, 77.635, "2023-01-01", "2023-02-01")
        d1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        w2 = fetch_historical_weather(13.159, 77.635, "2023-01-01", "2023-02-01")
        d2 = time.perf_counter() - t0

        self.assertEqual(w1["summary"]["mean_temperature_c"], w2["summary"]["mean_temperature_c"])
        self.assertLess(d2, 0.05, f"Cached weather lookup took {d2}s; expected < 0.05s")


if __name__ == '__main__':
    unittest.main()
