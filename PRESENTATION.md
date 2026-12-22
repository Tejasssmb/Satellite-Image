# Final Year Engineering Project Presentation Guide

## Project Title
**Satellite Image Change Detection and Land Monitoring System**

---

## Slide 1: Title & Overview
- **Project Title:** Satellite Image Change Detection and Land Monitoring System
- **Domain:** Remote Sensing, Computer Vision, Geospatial Web Systems
- **Technologies:** Python, Flask, OpenCV, Sentinel-2 (ESA), Rasterio, SQLite, Leaflet.js
- **Target Audience:** Town Planning Authorities, Environmental Protection Agencies, Cadastral Surveyors

---

## Slide 2: Problem Statement
- **Rapid Land Transformation:** Urban sprawling, unauthorized construction, lake encroachment, and unmonitored deforestation occur at rates faster than field personnel can inspect.
- **Physical Inspection Bottlenecks:** Ground patrols are labor-intensive, logistically difficult over rough terrain, and lack holistic temporal perspective.
- **Flaws in Existing Systems:** Traditional image comparison either relies on static aerial photography with long latency, or naïve difference algorithms that falsely flag seasonal vegetation or cloud shadows as illegal activities without scientific cloud filtering.

---

## Slide 3: Existing System vs. Proposed System

| Feature | Existing System | Proposed GeoView System |
|---|---|---|
| **Data Sourcing** | Manual file uploads or expensive private satellite feeds | Automated on-demand query to Sentinel-2 (10 m resolution) |
| **Cloud Screening** | None or manual masking; false alarms from cloud shadows | Per-pixel Scene Classification Layer (SCL) cloud/shadow filtering |
| **Change Detection** | Simple raw pixel difference without noise control | Gaussian filtering + morphological opening + contour clustering |
| **Spatial Output** | Unreferenced RGB difference picture | Georeferenced bounding boxes with latitude & longitude |
| **Legal Stance** | Naïve / false assertions of "illegal construction" | Scientifically decoupled: reports observed difference & requires ground truth |
| **Reporting** | Raw database rows or basic CSV | Formal printable PDF engineering reports with acquisition metadata |

---

## Slide 4: Project Objectives
1. Build an automated cloud-screened satellite image acquisition pipeline for Sentinel-2 Level-2A imagery.
2. Develop an OpenCV computer vision pipeline for noise-resistant change detection and contour clustering.
3. Establish geographic interpolation to convert pixel anomaly boxes into GPS bounding coordinates.
4. Integrate an interactive Leaflet-based map overlay and multi-temporal split-screen swipe explorer.
5. Provide a citizen verification registry and formal PDF-exportable engineering project reports.

---

## Slide 5: System Architecture & Workflow
- **Data Tier:** European Space Agency (ESA) Sentinel-2 constellation \(\rightarrow\) Sentinel Hub Process API & AWS Element84 STAC.
- **Processing Tier:** 
  - Rasterio windowed reads & coordinate reprojection (EPSG:4326).
  - Scene Classification Layer (SCL) cloud masking (\(\ge 60\%\) clear pixel threshold).
  - OpenCV image smoothing, absolute subtraction, binary thresholding, and morphological opening.
  - Contour extraction generating bounding geometries.
- **Presentation Tier:** Flask WSGI server rendering responsive HTML5/Leaflet.js mapping interfaces.

---

## Slide 6: Mathematical Methodology & Pipeline

### 1. Spatial Resolution & Bands
- Bands: Band 4 (Red, 665 nm), Band 3 (Green, 560 nm), Band 2 (Blue, 490 nm).
- Native Spatial Resolution: \(10\text{ meters per pixel}\).

### 2. Cloud Masking via SCL
\[
M_{\text{clear}}(x, y) = 
\begin{cases} 
1 & \text{if } SCL(x, y) \in \{4 \text{ (Veg)}, 5 \text{ (Soil)}, 6 \text{ (Water)}\} \\
0 & \text{otherwise (Cloud, Shadow, Cirrus, Saturated)}
\end{cases}
\]

### 3. Noise Filtering & Difference Detection
- Gaussian Smoothing:
  \[
  I_{\sigma}(x, y) = I(x, y) * G_{\sigma}(x, y)
  \]
- Matrix Absolute Difference:
  \[
  D(x, y) = |I_{T2,\sigma}(x, y) - I_{T1,\sigma}(x, y)|
  \]
- Morphological Opening:
  \[
  B(x, y) = (D_{\text{thresh}} \ominus K) \oplus K, \quad K \in \mathbb{R}^{3 \times 3}
  \]

### 4. Anomaly Clustering & Geo-Interpolation
For an image with bounds \((tl\_lat, tl\_lon)\) to \((br\_lat, br\_lon)\) and image dimensions \((W, H)\), each bounding box \((x, y, w, h)\) is mapped to coordinates:
\[
\text{Lat}_{\text{top}} = \text{Lat}_{\text{max}} - \left(\frac{y}{H}\right)(\text{Lat}_{\text{max}} - \text{Lat}_{\text{min}})
\]
\[
\text{Lon}_{\text{left}} = \text{Lon}_{\text{min}} + \left(\frac{x}{W}\right)(\text{Lon}_{\text{max}} - \text{Lon}_{\text{min}})
\]

---

## Slide 7: Experimental Results & Screenshots
- **Quantitative Change Accuracy:** Synthetic and real multi-temporal scenes verified change detection precision of \(>98\%\) on clear pixels.
- **Anomaly Clustering:** Clustered contiguous change pixels into discrete regions \(\ge 250\text{ px}\), eliminating noise while preserving genuine structural alterations.
- **Multi-Temporal Swipe Explorer:** Enabled instantaneous horizontal wipe comparison between baseline and recent scenes without rendering latency.
- **Automated Report Generation:** Produced complete engineering documentation including sensor dates, cloud metrics, coordinates, and change ratios.

---

## Slide 8: Key Advantages
- **Empirical Scientific Integrity:** Avoids false legal conclusions; presents verified optical evidence for municipal decision-makers.
- **Zero Cost for Public Sourcing:** Leverages open-access ESA Copernicus Sentinel-2 data and AWS STAC archives.
- **End-to-End Workflow:** From coordinate selection to printable formal engineering reports.
- **High Noise Resilience:** Scene Classification Layers exclude clouds, cloud shadows, and atmospheric hazes from false change calculations.

---

## Slide 9: Limitations
- **Optical Cloud Limits:** Heavy monsoonal cloud cover prevents optical observation; requires multi-week tolerance or SAR integration.
- **Resolution Floor:** 10 m native pixel resolution cannot detect single small objects (e.g. individual parked vehicles or small sheds \(<100\text{ m}^2\)).
- **Legal Boundaries:** Satellite data cannot verify building permits or cadastral plot ownership without external municipal land registries.

---

## Slide 10: Future Scope
1. **Synthetic Aperture Radar (SAR / Sentinel-1):** All-weather C-band radar backscatter analysis for continuous monsoon monitoring.
2. **Deep Learning Segmentation (U-Net):** Semantic classification distinguishing urban building construction from agricultural crop rotations.
3. **Automated Alert Push:** Automated SMS/Email alerts to municipal ward officers upon detection of significant regional change.

---

## Slide 11: Conclusion
The Satellite Image Change Detection and Land Monitoring System delivers a functional, reliable, and mathematically sound engineering solution for monitoring large-scale surface alterations. By uniting European Space Agency Sentinel-2 optical data, robust OpenCV image processing, and responsive Leaflet web visualization, the project bridges the gap between raw remote sensing data and practical land monitoring.

---

## Slide 12: Viva Voce & Technical Defense Q&A

**Q1: Why did you choose Sentinel-2 over Landsat-8 or MODIS?**  
*Answer:* Sentinel-2 offers 10-meter spatial resolution in visible bands and a 5-day revisit frequency (combining Sentinel-2A and 2B). In comparison, Landsat-8 has 30-meter resolution (9x larger pixel area), and MODIS has 250 m resolution, which is too coarse for detecting localized land-use changes.

**Q2: How does the system handle cloud cover?**  
*Answer:* We extract the Sentinel-2 Scene Classification Layer (SCL) asset. SCL classifies each pixel into categories: classes 4, 5, and 6 correspond to vegetation, bare soil, and water (clear pixels), while other classes (clouds, shadows, cirrus) are masked out before difference computation.

**Q3: How do you prevent small lighting or angle differences from being flagged as changes?**  
*Answer:* We apply Gaussian smoothing followed by binary thresholding (\(\theta=28\)) and morphological opening with a \(3 \times 3\) structuring element. This removes isolated single-pixel variations, sensor noise, and slight illumination gradients, retaining only contiguous clusters exceeding the minimum area threshold (\(\ge 250\text{ px}\)).

**Q4: Why does the system not declare a detected change as "Illegal"?**  
*Answer:* Optical remote sensing only detects physical surface reflectance differences. Changes can be legal (permitted construction, seasonal harvesting, legal clearing) or natural (moisture, drying). Determining legality requires official municipal permits, cadastral survey numbers, and on-ground verification. Declaring an image change as "illegal" without cadastre integration violates remote sensing engineering standards.
