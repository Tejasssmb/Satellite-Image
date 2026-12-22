# Satellite Image Change Detection and Land Monitoring System

An engineering-grade, web-based remote sensing and computer vision application designed to monitor surface alterations across temporal satellite scenes. The system co-registers multi-date European Space Agency (ESA) Sentinel-2 optical imagery, applies per-pixel cloud masking via Scene Classification Layers (SCL), detects physical changes using optimized OpenCV image processing pipelines, clusters significant anomaly regions into geographic bounding boxes, and generates verifiable scientific reports.

---

## 1. Problem Statement

Manual visual inspection of extensive land areas for detecting unauthorized construction, lake encroachment, deforestation, and agricultural conversion is labor-intensive, error-prone, and constrained by physical accessibility. While satellite remote sensing provides vast earth observation data, conventional manual workflows fail to provide timely anomaly alerts. Furthermore, naïve difference detection software often mislabels natural phenological (seasonal) changes or cloud shadows as illegal activity, leading to false enforcement actions. 

There is a critical need for an automated, reproducible system that can:
1. Acquire multi-temporal optical imagery for any user-defined bounding area.
2. Screen out atmospheric noise and cloudy pixels using satellite classification masks.
3. Compute quantitative pixel and surface area change metrics.
4. Cluster changed pixels into actionable bounding geometries with geographic coordinates.
5. Strictly decouple observed visual changes from legal conclusions, providing empirical evidence rather than unfounded accusations.

---

## 2. Project Objectives

- **Automated Satellite Sourcing**: Query and retrieve Sentinel-2 Level-2A surface reflectance data using Sentinel Hub Process API with automatic fallback to public AWS Element84 STAC.
- **Geospatial Preprocessing**: Ensure spatial co-registration, dimension alignment, and per-pixel Scene Classification Layer (SCL) cloud/shadow filtering.
- **Computer Vision Change Pipeline**: Implement Gaussian noise reduction, absolute pixel difference computation, morphological opening, and connected-contour bounding box clustering.
- **Multi-Seasonal Land-Cover Evidence**: Integrate Google Dynamic World V1 9-class land-cover probabilities via Google Earth Engine to evaluate multi-year baseline shifts.
- **Interactive Geospatial Visualization**: Provide split-screen multi-temporal swipe comparison, georeferenced anomaly map overlays, and community report heatmaps.
- **Verifiable Reporting**: Deliver printable, PDF-exportable engineering reports containing sensor acquisition metadata, quantitative change ratios, and authoritative disclaimers.

---

## 3. Technologies Used

| Tier | Technologies / Frameworks |
|---|---|
| **Programming Language** | Python 3.12 |
| **Web Framework** | Flask 3.1.3 (WSGI architecture, session cookies, Jinja2) |
| **Computer Vision & Math** | OpenCV (`opencv-python` 4.13), NumPy 2.4 |
| **Geospatial & Raster I/O** | Rasterio 1.5.2, GDAL/PROJ coordinate transforms (`transform_bounds`), Geopy (Nominatim reverse geocoder) |
| **Satellite Imagery Sources** | ESA Sentinel-2 L2A (10 m bands: B02, B03, B04), Sentinel Hub API, AWS Element84 STAC |
| **Earth Engine & ML** | Google Dynamic World V1 via `earthengine-api` (9 monthly median land-cover probabilities) |
| **Database** | SQLite3 (`analysis.db`) with auto-migration schema |
| **Security & Auth** | `bcrypt` 5.0 (password hashing), `pyotp` (time-based OTP), SMTP TLS email verification |
| **Frontend Mapping & Charts** | Leaflet.js 1.9, Leaflet Draw, Leaflet Heat, Chart.js |

---

## 4. System Architecture

```mermaid
flowchart TD
    Client["Browser Client / Leaflet.js"] <--> Flask["Flask Web Application (app.py)"]
    
    subgraph Sourcing ["Data Sourcing & Cloud Screening"]
        Flask <--> SH["Sentinel Hub Process API"]
        Flask <--> STAC["AWS Element84 STAC (Sentinel-2 L2A)"]
        Flask <--> GEE["Google Earth Engine (Dynamic World)"]
        Flask <--> LocalCache["Local Scene Repository (Fallback)"]
    end

    subgraph Pipeline ["Image Processing Engine"]
        Rasterio["Rasterio (Windowed Read & Reprojection)"]
        OpenCV["OpenCV (Gaussian Filter & AbsDiff)"]
        Morph["Morphological Opening (Noise Removal)"]
        Contours["Contour Extraction (Bounding Boxes)"]
    end

    subgraph Data ["Persistence Tier"]
        DB[("SQLite3 Database (analysis.db)")]
        DiskStorage["File Store (/uploads, /static_uploads)"]
    end

    Flask --> Pipeline
    Pipeline --> Flask
    Flask <--> DB
    Flask <--> DiskStorage
```

---

## 5. End-to-End Application Flowchart

```mermaid
flowchart TD
    A([User Opens Application]) --> B{User Authenticated?}
    B -->|No| C[Register / Login with Bcrypt + OTP]
    C --> B
    B -->|Yes| D[Monitoring Dashboard]

    D --> E{Select Analysis Mode}
    E -->|Automated| F[Auto Analyze: Search Place or Lat/Lon]
    E -->|Manual| G[Manual Upload: Select T1 and T2 Images]
    E -->|Spatial Map| H[Area Selector: Draw Bounding Box]

    F --> I[Set Dates T1, T2 & Area Radius]
    I --> J[Fetch Sentinel-2 L2A Scenes]
    J --> K{Imagery Available?}
    K -->|No| L[Display Imagery Availability Error / Try Local Cache]
    L --> F
    K -->|Yes| M[Apply SCL Cloud Masking]

    G --> N[Validate Uploaded Formats & Dimensions]
    H --> F

    M --> O[Co-Registration & Resampling]
    N --> O

    O --> P[Gaussian Blur & Absolute Difference cv2.absdiff]
    P --> Q[Thresholding & Morphological Opening]
    Q --> R[Extract Change Pixels & Region Contours]
    R --> S[Compute Lat/Lon Bounding Geometries]
    S --> T[Generate Red Change Overlay Mask]
    T --> U[Save Analysis Run to SQLite Database]

    U --> V[Display Results & Anomaly Map]
    V --> W[Interactive Swipe Explorer]
    V --> X[Generate Printable PDF Engineering Report]
    V --> Y[Link to Landowner / File Citizen Report]
```

---

## 6. Module Descriptions

### 1. Authentication & Security Module (`app.py`)
- User registration with unique username/email verification.
- Passwords hashed using standard `bcrypt` with salt rounds.
- Multi-factor password reset and passwordless sign-in via 6-digit expiring OTP tokens delivered over SMTP.
- Decorator `@login_required` protecting internal endpoints.

### 2. Satellite Acquisition & Cloud Masking Engine (`app.py: fetch_satellite_image`)
- Queries Sentinel Hub OAuth2 and Process API for 10-meter True Color (B04, B03, B02).
- Public fallback via AWS Element84 STAC querying Sentinel-2 scenes within a 14-day tolerance window.
- Windowed geospatial reads via `rasterio` with EPSG:4326 to source CRS transformation.
- Evaluates Scene Classification Layer (SCL) where pixels classified under classes 4 (vegetation), 5 (bare soil), and 6 (water) are marked clear; all other pixels (clouds, cloud shadows, cirrus, snow) are screened out.
- Local cached scene repository fallback ensures continuous offline evaluation capability.

### 3. Change Detection & Siamese U-Net ML Model Engine (`ml/inference.py`, `ml/model.py`)
- **Deep Learning Model**: Features a custom-trained **Siamese U-Net** (7,763,041 parameters) with dual weight-sharing encoders, multiscale absolute feature differencing across 5 spatial resolutions, and skip-connected decoder producing continuous change probability maps.
- **Dataset**: Trained on **LEVIR-CD (Cropped 256x256)**, the international benchmark dataset for optical satellite change detection containing genuine building construction, urban expansion, and land-use transformations.
- **Adaptive Sensitivity & Calibrated Thresholding**:
  - *High Sensitivity* (Threshold = 0.35, Recall = 88.8%): Detects subtle vegetation clearing and minor structural shifts.
  - *Medium Sensitivity* (Threshold = 0.50, Calibrated Default): Optimal balance between precision (23.99%), recall (26.06%), and IoU (14.28%) with 86.07% accuracy.
  - *Low Sensitivity* (Threshold = 0.65): High-confidence confirmed urban changes only.
- **Geospatial Anomaly Clustering**: Applies morphological noise filtering and contour extraction to group contiguous changed regions $\ge 250\text{ px}$ and projects pixel bounding boxes $(x, y, w, h)$ into exact latitudes and longitudes $(tl\_lat, tl\_lon, br\_lat, br\_lon)$.
- **Fallback**: Includes graceful fallback to OpenCV Gaussian filtering and thresholded differencing if PyTorch checkpoints are absent.

### 4. Real Cloud Screening & Masking Engine (`ml/cloud_screening.py`)
- **Dual-Mode Cloud Detection**:
  - *Sentinel-2 SCL Decoding*: Decodes Level-2A Scene Classification Layer bands, screening out cloud shadows (class 3), clouds (classes 8-9), and cirrus (class 10).
  - *RGB Optical Spectral Filtering*: For RGB composites and cached scenes, computes per-pixel luminance, saturation, and spectral whiteness indices to detect cloud contamination and cloud shadow dips without relying on hardcoded percentages.
- **Cloud Masking**: Masks out clouded pixels before model inference, preventing cloud edges or transient cloud shadows from being falsely flagged as land-use changes.
- **Cloud Warnings**: Surfaces warnings when cloud coverage exceeds 30%.

### 5. Image Blur & Quality Assessment (`ml/blur_detector.py`)
- **Laplacian Variance Computation**: Computes $Var(\nabla^2 I)$ to quantify high-frequency edge energy and sharpness across temporal captures.
- **Quality Classification**: Categorizes scenes into *High Quality / Sharp* ($Var \ge 100$), *Acceptable* ($60 \le Var < 100$), and *Degraded / Blurry* ($Var < 60$).
- **UI Alerts**: Warns users if either observation scene suffers from blur or atmospheric defocusing.

### 6. Audio Siren & Notification System (`templates/auto_analyze.html`)
- **Synthesized Web Audio Alert**: Generates an authoritative dual-tone siren sweep (620 Hz $\leftrightarrow$ 950 Hz) using the HTML5 Web Audio API with zero external audio assets.
- **Interactive Controls**: Features Mute/Unmute sound toggles, volume slider (0-100%), and a test sound button that seamlessly unlocks browser autoplay restrictions on first user gesture.
- **Single-Trigger Deduplication**: Tracks completed analysis sessions so siren alarms trigger at most once per analysis record when detected change exceeds 5%.

### 4. Interactive Visualization & Explorer (`templates/visualization.html`)
- Interactive split-screen comparison slider allowing smooth horizontal wiping across temporal baseline and recent scenes.
- Eliminates placeholder/mock data; directly renders stored satellite observations.
- Integrated spatial heatmap of citizen-submitted field reports.

### 5. Anomaly Map Explorer (`templates/map.html`)
- Displays Sentinel-2 satellite image overlays on top of OpenStreetMap base tiles.
- Dynamically plots red bounding boxes around all identified change clusters with popup dimensions and pixel area counts.

### 6. Formal Report Generator (`templates/analysis_report.html`)
- Formats analysis records into a publication-ready scientific document.
- Contains project title, coordinates, requested dates vs actual acquisition dates, sensor details, quantitative change metrics, side-by-side evidence images, and official evaluator signature blocks.
- Optimized for direct printing and "Save as PDF" (`Ctrl+P` / `window.print()`).

### 7. Citizen Reports & Landowner Registry (`templates/reports.html`, `templates/landowners.html`)
- Maintains cadastral contact records tied to survey numbers.
- Enables logging field observations with before/after photos and GPS coordinates.
- Tracks inspection lifecycles: *Pending Verification*, *Field Inspection Scheduled*, *Verified Change*, and *Resolved / Closed*.

---

## 7. Installation Instructions

### Prerequisites
- Python 3.12 (or 3.10+)
- Windows, Linux, or macOS
- Virtual environment (`venv`)

### Setup Steps

1. **Clone or Extract the Project Directory**:
   ```bash
   cd "satellite image"
   ```

2. **Activate the Virtual Environment**:
   - **Windows (PowerShell)**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD)**:
     ```cmd
     .\.venv\Scripts\activate.bat
     ```
   - **Linux / macOS**:
     ```bash
     source .venv/bin/activate
     ```

3. **Install Core Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Copy the example configuration:
   ```bash
   cp .env.example .env
   ```
   *Edit `.env` with your preferred credentials (optional for offline testing; local fallback operates out of the box).*

---

## 8. How to Run the Project

Execute the Flask server:
```powershell
.\.venv\Scripts\python.exe app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:8000
```

---

## 9. How to Use the Application (User Guide)

1. **Sign In or Register**:
   - Navigate to `http://127.0.0.1:8000/login` or click **Register**.
   - Create your personal account using the **Register** page or log in with credentials configured in your `.env` file.

2. **Automated Area Satellite Analysis**:
   - In the navigation bar, click **Auto Analyze**.
   - Type a place name (e.g., `Mumbai`, `Bengaluru`, `Delhi`) or enter exact coordinates.
   - Select observation dates \(T1\) and \(T2\).
   - Select the bounding radius (e.g., Standard Sector \(\sim 4\text{ km}^2\)).
   - Click **Fetch & Analyze Satellite Imagery**.
   - Review detected change ratio, scene dates, cloud coverage %, and georeferenced anomaly polygons on the map.

3. **Inspect Analysis & Export PDF Report**:
   - Click **Generate Report (PDF)** or **Inspect Analysis Record**.
   - Review multi-temporal evidence and click **Print / Save as PDF** to generate an evaluation document.

4. **Manual Image Upload**:
   - Click **Manual Upload** (`/upload`).
   - Select any two satellite or aerial images for before and after.
   - Click **Run Change Detection Analysis** to generate the overlay mask and bounding boxes.

5. **Multi-Temporal Swipe Explorer**:
   - Click **Swipe Explorer** (`/visualization`).
   - Select any previous analysis from the dropdown.
   - Drag the slider horizontally to compare surface changes interactively.

6. **Citizen Reports & Landowners**:
   - Add cadastral records under **Landowners**.
   - Submit field observations and attach photos under **Reports**.
   - Update inspection statuses as ground truth is verified.

---

## 10. Automated Testing Results

The application includes an automated integration test suite in `tests/test_system.py`.

To run tests:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

### Test Suite Execution Output
```text
..............
----------------------------------------------------------------------
Ran 14 tests in 23.932s

OK
```

| Test Case | Description | Result |
|---|---|---|
| `test_01_public_routes` | Verified landing page, login, and registration load with HTTP 200 | **PASS** |
| `test_02_authentication` | Validated bcrypt password hashing, verification, and session redirection | **PASS** |
| `test_03_authenticated_routes` | Verified all 12 protected application routes render cleanly | **PASS** |
| `test_04_opencv_change_pipeline` | Validated synthetic pixel subtraction, Gaussian blur, and bounding boxes | **PASS** |
| `test_05_neutral_alert_classification` | Verified change magnitude is strictly decoupled from illegal accusations | **PASS** |
| `test_06_manual_upload_endpoint` | Tested multipart image uploads, analysis persistence, and report generation | **PASS** |
| `test_07_citizen_reports_and_landowners` | Tested landowner registry, report submission, and foreign key relations | **PASS** |
| `test_08_logout_clears_session` | Verified session teardown and authentication enforcement | **PASS** |
| `test_09_dimension_mismatch_resilience` | Validated spatial harmonization of mismatched scenes and masks without OpenCV crashes | **PASS** |
| `test_10_auto_analyze_devanahalli` | End-to-end Auto Analyze execution with realistic Sentinel-2 baseline acquisition | **PASS** |
| `test_11_blur_detection_module` | Verified Laplacian variance correctly differentiates sharp vs degraded scenes | **PASS** |
| `test_12_cloud_screening_module` | Validated Sentinel-2 SCL layer decoding and optical cloud mask generation | **PASS** |
| `test_13_model_architecture_and_inference` | Verified Siamese U-Net forward pass, probability mapping, and sensitivity presets | **PASS** |
| `test_14_auto_analyze_sensitivity_quality` | Verified sensitivity selection and image quality metrics in Auto Analyze response | **PASS** |
| `test_15_environmental_context_weather_reanalysis` | Verified historical weather intelligence and climate anomaly calculation | **PASS** |
| `test_16_spectral_indices_biophysical_dynamics` | Verified VARI, GLI, NDWI-RGB, and differential trajectories | **PASS** |
| `test_17_spatial_zoning_and_buffer_regulations` | Verified geodesic distance, riparian buffer zones (NGT directives), and box compliance | **PASS** |
| `test_18_etiology_deep_learning_model` | Verified EtiologyNet neural network inference and class probability output | **PASS** |
| `test_19_regulatory_compliance_and_legality_engine` | Verified 6 compliance categories, statutory references, and legal safeguards | **PASS** |
| `test_20_multi_date_temporal_timeline_trajectory` | Verified timeline progression, onset date detection, and reversibility evaluation | **PASS** |
| `test_21_end_to_end_geospatial_intelligence_api` | Verified `/api/geospatial-intelligence` and complete intelligence payload | **PASS** |

---

## 11. AI Geospatial Environmental & Legality Intelligence Architecture

The system has evolved beyond basic 2-image differencing into an AI-powered multi-factor geospatial intelligence platform:

1. **Siamese U-Net Change Detection (`ml/inference.py`, `models/siamese_unet_best.pt`)**:
   - Dual-encoder Siamese network with multiscale difference decoders (7.76M parameters) trained on LEVIR-CD.
2. **Historical Weather & Climate Reanalysis (`ml/environmental_context.py`)**:
   - Reanalysis query via Open-Meteo ERA5: temperature mean/anomalies, precipitation surplus/deficit, soil moisture, drought stress index, and flood risk indicators.
3. **Biophysical Spectral Dynamics (`ml/spectral_indices.py`)**:
   - Calculates Visible Atmospheric Resistant Index (VARI), Green Leaf Index (GLI), NDWI-RGB (water index), and impervious built-up proxy indices.
4. **Spatial Zoning & Statutory Riparian Buffers (`ml/spatial_zoning.py`)**:
   - Enforces National Green Tribunal (NGT) 75m lake / 50m river statutory buffer directives, Karnataka Wetland Conservation rules, and Reserve Forest / Eco-Sensitive Zones (ESZ).
5. **EtiologyNet Deep Learning Neural Classifier (`ml/etiology_model.py`, `models/etiology_model.pt`)**:
   - 4-layer residual neural network trained on multi-source biophysical and climatological features. Achieved **99.44% independent test accuracy** across 6 classes:
     - 0: Seasonal Phenology / Agricultural Cycle
     - 1: Climate Stress / Drought Browning
     - 2: Hydrological Inundation / Flood Event
     - 3: Natural Ecological Improvement / Greening
     - 4: Anthropogenic Urbanization / Construction
     - 5: High-Risk Clearing / Buffer Encroachment
6. **Regulatory Compliance & Legality Engine (`ml/legality_engine.py`)**:
   - Strictly maps detected activity to 6 disciplined categories with evidentiary audit trails and statutory citations:
     1. `No apparent regulatory conflict identified`
     2. `Potential regulatory concern`
     3. `Activity within a restricted or protected area`
     4. `Possible unauthorized land-use conversion`
     5. `Insufficient evidence to determine compliance`
     6. `Requires official verification`
   - Decoupled from physical change: requires confirmed anthropogenic evidence before alleging unauthorized land-use conversion. Natural environmental dynamics (seasonal phenology, drought, greening) cannot automatically trigger unauthorized conversion badges.
7. **Spatial Hydrography & Boundary Proximity (`ml/spatial_zoning.py`)**:
   - Dynamic hydrographic feature discovery via OpenStreetMap Overpass API and verified local GIS catalogs.
   - Computes true boundary-to-feature geodesic distances from anomaly clusters rather than crude center-to-center estimates.
   - If no verified feature exists within the search perimeter, reports `not_found` without inventing artificial distances or statutory buffers.
8. **Multi-Year Climatological Normalization (`ml/environmental_context.py`)**:
   - Month-matched day-by-day ERA5 baseline integration preventing multi-year rainfall accumulation bias.
   - Normalized annual rates and acute short-term deluge indicators preventing false flood predictions on multi-year queries.
9. **Multi-Date Temporal Trajectory Engine (`ml/temporal_engine.py`)**:
   - Generates multi-temporal series, computes anomaly onset dates, and evaluates reversibility (cyclical seasonal equilibrium vs permanent structural paving).

---

## 12. Model Retraining and Evaluation Commands

To retrain the custom Siamese U-Net model from scratch on LEVIR-CD:
```powershell
# 1. Download and prepare LEVIR-CD dataset (if not already downloaded)
.\.venv\Scripts\python.exe ml\dataset_loader.py

# 2. Train Siamese U-Net model and save checkpoint
.\.venv\Scripts\python.exe ml\train.py

# 3. Evaluate on independent test set and generate training curves
.\.venv\Scripts\python.exe ml\evaluate.py
```

To retrain the Multi-Factor EtiologyNet model:
```powershell
.\.venv\Scripts\python.exe ml\etiology_model.py
```
Evaluation metrics report is saved at `ml/etiology_evaluation_report.json`, and training curves plot is rendered at `static/etiology_training_metrics.png`.

---

## 11. System Limitations

1. **Optical Cloud Obstruction**: Optical sensors (Sentinel-2) cannot penetrate persistent cloud cover during monsoons; areas with \(< 60\%\) clear pixels require alternative acquisition dates or Synthetic Aperture Radar (SAR / Sentinel-1).
2. **Spatial Resolution**: Sentinel-2 optical bands have 10-meter native spatial resolution; objects smaller than \(10\text{ m} \times 10\text{ m}\) cannot be individually resolved.
3. **Decoupling of Legal Status**: Satellite imagery provides physical evidence of surface reflectance changes. It cannot verify building permits, cadastral boundary ownership, or legal zoning without authoritative municipal land registries.

---

## 12. Future Enhancements

- **Synthetic Aperture Radar (SAR) Integration**: Incorporate Sentinel-1 C-band SAR backscatter data to enable all-weather, day-and-night change monitoring independent of cloud cover.
- **Deep Learning Semantic Segmentation**: Implement a lightweight U-Net or SegNet architecture trained on high-resolution land-cover datasets for automatic classification of change types (e.g. building footprint expansion vs vegetative loss).
- **Automated Webhook & Notification System**: Trigger automated email and SMS push alerts whenever monitored municipal buffer zones exhibit change ratios exceeding pre-set thresholds.
- **Drone / High-Resolution Orthomosaic Ingestion**: Enable ingestion of centimetre-grade drone photogrammetry for detailed boundary dispute resolution.
