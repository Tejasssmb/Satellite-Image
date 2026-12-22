"""
Generates a polished, publication-grade 5-page A4 PDF for VTU Major Project Phase-II External Review:
    TGAD_Major_Project_Phase_II_External_Review.pdf

All technical details, architecture stages, code snippets, metrics, and satellite imagery
are sourced strictly from the existing TGAD repository (zero fabricated values).
"""

import os
import re
import csv
import shutil
import datetime
import textwrap

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
os.environ["MPLCONFIGDIR"] = os.path.join(BASE_DIR, "dataset", "matplotlib_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Segoe UI"
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

# Output paths
PDF_PATH = os.path.join(BASE_DIR, "TGAD_Major_Project_Phase_II_External_Review.pdf")
PREVIEW_DIR = os.path.join(BASE_DIR, "eval_out", "tgad_review_pages")
os.makedirs(PREVIEW_DIR, exist_ok=True)

# Real project satellite imagery (Analysis #125 — Gandhinagar / Yelahanka Kere, Bengaluru)
BEFORE_IMG_PATH = os.path.join(
    BASE_DIR, "static_uploads", "before_Gandhinagar_Yelahanka_Yelahanka_O_2023-02-17.png"
)
AFTER_IMG_PATH = os.path.join(
    BASE_DIR, "static_uploads", "after_Gandhinagar_Yelahanka_Yelahanka_O_2026-11-14.png"
)
CHANGE_IMG_PATH = os.path.join(
    BASE_DIR, "static_uploads", "change_65a18924f108_Gandhinagar_Yelahanka_Yelahanka_O.png"
)
TRAIN_LOG_CSV = os.path.join(BASE_DIR, "eval_out", "train_log.csv")

# Color Palette (Academic Navy + Geospatial Teal)
NAVY = "#0F2A4A"
NAVY_MID = "#1E3A5F"
TEAL = "#0E7490"
TEAL_LIGHT = "#ECFEFF"
TEAL_BORDER = "#67E8F9"
BLUE_LIGHT = "#EFF6FF"
BLUE_BORDER = "#93C5FD"
SLATE_DARK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BG_SOFT = "#F8FAFC"
BG_ALT = "#F1F5F9"
BORDER = "#CBD5E1"
AMBER_BG = "#FFFBEB"
AMBER_BORDER = "#D97706"
AMBER_TEXT = "#92400E"
GREEN_BG = "#ECFDF5"
GREEN_TEXT = "#065F46"

PAGE_W, PAGE_H = 8.27, 11.69  # A4 portrait (inches)
TOTAL_PAGES = 5


def draw_chrome(fig, page_num, section_kicker, header_title=None, is_first_page=False):
    """Consistent A4 header band and academic footer on every page."""
    if not is_first_page:
        ax_h = fig.add_axes([0, 0.935, 1, 0.065])
        ax_h.axis("off")
        ax_h.add_patch(Rectangle((0, 0), 1, 1, facecolor=NAVY, edgecolor="none", transform=ax_h.transAxes))
        ax_h.add_patch(Rectangle((0, 0), 1, 0.07, facecolor=TEAL, edgecolor="none", transform=ax_h.transAxes))
        ax_h.text(0.048, 0.62, header_title or "", color="#FFFFFF", fontsize=11.5,
                  fontweight="bold", va="center", transform=ax_h.transAxes)
        ax_h.text(0.048, 0.27, "TGAD  |  VTU Major Project Phase-II External Review",
                  color="#CBD5E1", fontsize=7.2, va="center", transform=ax_h.transAxes)
        ax_h.text(0.952, 0.50, section_kicker, color="#67E8F9", fontsize=8.0,
                  fontweight="bold", ha="right", va="center", transform=ax_h.transAxes)

    # Footer
    ax_f = fig.add_axes([0, 0, 1, 0.038])
    ax_f.axis("off")
    ax_f.add_patch(Rectangle((0, 0), 1, 1, facecolor=BG_ALT, edgecolor="none", transform=ax_f.transAxes))
    ax_f.plot([0.048, 0.952], [0.98, 0.98], color=BORDER, lw=0.8, transform=ax_f.transAxes)
    ax_f.text(0.048, 0.46,
              "Temporal Geo-Spatial Anomaly Detection (TGAD)  •  Dept. of CSE  •  Major Project Phase-II",
              color=MUTED, fontsize=6.9, va="center", transform=ax_f.transAxes)
    ax_f.text(0.952, 0.46, f"Page {page_num} of {TOTAL_PAGES}",
              color=NAVY, fontsize=7.2, fontweight="bold", ha="right", va="center", transform=ax_f.transAxes)


def section_heading(ax, y, number, title, color=NAVY):
    """Draw a numbered section heading with a thin teal accent underline."""
    ax.add_patch(Rectangle((0, y - 0.004), 0.030, 0.025, facecolor=TEAL, edgecolor="none"))
    ax.text(0.015, y + 0.0085, number, color="#FFFFFF", fontsize=7.8,
            fontweight="bold", ha="center", va="center")
    ax.text(0.040, y + 0.0085, title, color=color, fontsize=9.8,
            fontweight="bold", va="center")
    ax.plot([0, 1], [y - 0.009, y - 0.009], color=BORDER, lw=0.7)
    return y - 0.022


def wrap_block(text, width):
    """Wrap each paragraph/line to a fixed character width without relying on Matplotlib figure-edge wrap."""
    out = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        indent = len(para) - len(para.lstrip(" "))
        prefix = para[:indent]
        out.append(textwrap.fill(para.strip(), width=width, initial_indent=prefix, subsequent_indent=prefix))
    return "\n".join(out)


def card_box(ax, x, y_top, w, h, facecolor=BG_SOFT, edgecolor=BORDER, lw=0.9, pad=0.0, radius=0.010):
    ax.add_patch(FancyBboxPatch(
        (x, y_top - h), w, h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw
    ))


def style_table(tbl, header_bg=NAVY, font_size=6.8, col_align=None, row_colors=None, bold_cols=None, pad=0.06):
    """Clean academic styling for Matplotlib tables."""
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    cells = tbl.get_celld()
    for (r, c), cell in cells.items():
        cell.set_edgecolor(BORDER)
        cell.set_linewidth(0.55)
        cell.PAD = pad
        txt = cell.get_text()
        if r == 0:
            cell.set_facecolor(header_bg)
            txt.set_color("#FFFFFF")
            txt.set_fontweight("bold")
            txt.set_ha(col_align[c] if col_align else "left")
        else:
            if row_colors and r in row_colors:
                cell.set_facecolor(row_colors[r])
            else:
                cell.set_facecolor("#FFFFFF" if r % 2 == 1 else BG_SOFT)
            txt.set_color(SLATE_DARK if (bold_cols and c in bold_cols) else SLATE)
            if bold_cols and c in bold_cols:
                txt.set_fontweight("bold")
            txt.set_ha(col_align[c] if col_align else "left")


# =============================================================================
# PAGE 1: INTRODUCTION
# =============================================================================
def build_page_1():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    draw_chrome(fig, 1, "SECTION 1", is_first_page=True)

    # Academic Cover / Title Banner
    ax_top = fig.add_axes([0, 0.785, 1, 0.215])
    ax_top.axis("off")
    ax_top.add_patch(Rectangle((0, 0), 1, 1, facecolor=NAVY, edgecolor="none", transform=ax_top.transAxes))
    ax_top.add_patch(Rectangle((0, 0), 1, 0.032, facecolor=TEAL, edgecolor="none", transform=ax_top.transAxes))
    # Subtle geometric grid motif on right side (remote-sensing feel)
    for gx in np.linspace(0.74, 0.96, 6):
        ax_top.plot([gx, gx], [0.08, 0.92], color="#1E4976", lw=0.6, alpha=0.7, transform=ax_top.transAxes)
    for gy in np.linspace(0.14, 0.88, 6):
        ax_top.plot([0.74, 0.96], [gy, gy], color="#1E4976", lw=0.6, alpha=0.7, transform=ax_top.transAxes)
    ax_top.add_patch(Rectangle((0.785, 0.31), 0.085, 0.28, fill=False, edgecolor="#38BDF8",
                               lw=1.3, transform=ax_top.transAxes))
    ax_top.add_patch(Rectangle((0.84, 0.45), 0.075, 0.24, fill=False, edgecolor="#FACC15",
                               lw=1.2, linestyle="--", transform=ax_top.transAxes))
    ax_top.text(0.85, 0.19, "10m Sentinel-2  •  512×512", color="#93C5FD", fontsize=6.4,
                ha="center", transform=ax_top.transAxes)

    # Badge
    ax_top.add_patch(FancyBboxPatch((0.048, 0.78), 0.39, 0.11,
                                    boxstyle="round,pad=0.005,rounding_size=0.015",
                                    facecolor=TEAL, edgecolor="none", transform=ax_top.transAxes))
    ax_top.text(0.243, 0.835, "VTU MAJOR PROJECT PHASE-II  •  EXTERNAL REVIEW",
                color="#FFFFFF", fontsize=6.9, fontweight="bold", ha="center", va="center",
                transform=ax_top.transAxes)

    ax_top.text(0.048, 0.56,
                "Temporal Geo-Spatial Anomaly Detection (TGAD)",
                color="#FFFFFF", fontsize=17.5, fontweight="bold", va="center", transform=ax_top.transAxes)
    ax_top.text(0.048, 0.40,
                "Satellite Image Change Detection and Land Monitoring System",
                color="#BAE6FD", fontsize=11.8, va="center", transform=ax_top.transAxes)
    ax_top.text(0.048, 0.20,
                "Domain: Artificial Intelligence, Machine Learning, Remote Sensing & Geospatial Analysis\n"
                "Stack: Python  •  Flask  •  PyTorch (Siamese U-Net)  •  Sentinel-2  •  STAC  •  Dynamic World  •  OpenCV  •  SQLite",
                color="#CBD5E1", fontsize=7.5, va="center", linespacing=1.45, transform=ax_top.transAxes)

    # Main content area
    ax = fig.add_axes([0.048, 0.052, 0.904, 0.715])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Quick facts strip
    card_box(ax, 0, 0.985, 1.0, 0.072, facecolor=BG_ALT, edgecolor=BORDER, lw=0.8)
    facts = [
        ("IMAGERY SOURCE", "Sentinel-2 L2A (Optical)"),
        ("DEEP LEARNING", "Siamese U-Net (7.76M params)"),
        ("CLOUD SCREENING", "ESA SCL + RGB Whiteness"),
        ("CONTEXT DATA", "Dynamic World + ERA5 + OSM"),
        ("DATABASE", "SQLite (6 Relational Tables)"),
    ]
    for i, (k, v) in enumerate(facts):
        fx = 0.015 + i * 0.197
        ax.text(fx, 0.962, k, fontsize=5.6, fontweight="bold", color=TEAL)
        ax.text(fx, 0.935, v, fontsize=6.15, fontweight="bold", color=NAVY)
        if i < 4:
            ax.plot([fx + 0.184, fx + 0.184], [0.925, 0.974], color=BORDER, lw=0.6)

    y = 0.880

    # 1.1 Introduction to Satellite Image Analysis & Remote Sensing
    y = section_heading(ax, y, "1.1", "INTRODUCTION TO SATELLITE IMAGE ANALYSIS AND REMOTE SENSING")
    txt = (
        "Remote sensing is the science of observing Earth's surface from orbital sensors without physical contact. "
        "Earth-observation missions such as ESA's Copernicus Sentinel-2 acquire repeated optical imagery at regular revisit "
        "intervals, capturing reflectance across visible and multispectral bands (up to 10 m native spatial resolution for "
        "RGB bands B04, B03, B02). Satellite image analysis converts these raw pixels into structured insights on land cover, "
        "vegetation health, surface water, and built-up infrastructure. By stacking scenes captured on different dates over the "
        "same geographical bounding box, analysts can measure how a landscape evolves over weeks, seasons, or years."
    )
    ax.text(0, y, wrap_block(txt, 134), fontsize=7.25, color=SLATE, va="top", linespacing=1.35)
    y -= 0.118

    # 1.2 Overview of TGAD
    y = section_heading(ax, y, "1.2", "OVERVIEW OF TEMPORAL GEO-SPATIAL ANOMALY DETECTION (TGAD)")
    txt = (
        "Temporal Geo-Spatial Anomaly Detection (TGAD) is the automated identification of unusual or significant surface "
        "changes occurring within a defined geographical area between two or more observation dates (T₁ and T₂). Rather than "
        "relying on slow visual comparison by human operators, TGAD combines geo-referenced image alignment, per-pixel cloud "
        "masking, deep learning comparison, and environmental context interpretation. This distinguishes persistent physical "
        "transformations—such as new construction, land clearing, or shoreline shifts—from transient artifacts caused by "
        "clouds, shadows, haze, blur, or routine seasonal vegetation cycles."
    )
    ax.text(0, y, wrap_block(txt, 134), fontsize=7.25, color=SLATE, va="top", linespacing=1.35)
    y -= 0.118

    # 1.3 Why Monitoring Geographical Changes Is Important (2-column compact visual card)
    y = section_heading(ax, y, "1.3", "WHY MONITORING GEOGRAPHICAL CHANGES IS IMPORTANT")
    card_box(ax, 0, y, 0.488, 0.104, facecolor=BLUE_LIGHT, edgecolor=BLUE_BORDER, lw=0.75)
    card_box(ax, 0.512, y, 0.488, 0.104, facecolor=TEAL_LIGHT, edgecolor=TEAL_BORDER, lw=0.75)
    ax.text(0.018, y - 0.018, "Environmental & Civic Significance", fontsize=7.4, fontweight="bold", color=NAVY)
    ax.text(0.018, y - 0.039,
            "• Detects rapid deforestation, land clearing, and soil loss early.\n"
            "• Protects lakes, wetlands, and riparian corridors from encroachment.\n"
            "• Tracks flood inundation and drought stress across seasons.",
            fontsize=6.95, color=SLATE, va="top", linespacing=1.40)
    ax.text(0.530, y - 0.018, "Planning & Audit Value", fontsize=7.4, fontweight="bold", color=TEAL)
    ax.text(0.530, y - 0.039,
            "• Supports transparent, evidence-based municipal land monitoring.\n"
            "• Replaces error-prone manual inspection of large satellite tiles.\n"
            "• Preserves repeatable, timestamped records for field verification.",
            fontsize=6.95, color=SLATE, va="top", linespacing=1.40)
    y -= 0.130

    # 1.4 How AI & Deep Learning Help
    y = section_heading(ax, y, "1.4", "ROLE OF ARTIFICIAL INTELLIGENCE AND DEEP LEARNING")
    txt = (
        "Classical pixel-subtraction methods (such as grayscale absolute differencing) react to every illumination shift, "
        "sun-angle difference, or crop-color change, generating high false-positive noise. Deep learning architectures—specifically "
        "a Siamese U-Net—overcome this limitation by passing both T₁ and T₂ images through a shared-weight convolutional encoder "
        "to learn abstract spatial and structural features. Multiscale absolute feature differences (|f₁ − f₂|) are then decoded "
        "with skip connections to produce a continuous change-probability map, focusing on meaningful structural transitions while "
        "ignoring minor radiometric noise. Supplementary context models (Dynamic World V1 probabilities, spectral indices, "
        "and weather reanalysis) further explain why an observed change occurred."
    )
    ax.text(0, y, wrap_block(txt, 134), fontsize=7.25, color=SLATE, va="top", linespacing=1.35)
    y -= 0.134

    # 1.5 Brief Overview of the Proposed System
    y = section_heading(ax, y, "1.5", "PROPOSED SYSTEM OVERVIEW")
    txt = (
        "This project implements a full-stack, web-based TGAD platform built with Python and Flask, backed by SQLite storage. "
        "A user specifies a geographical area (by name or coordinates via Leaflet map) and two observation dates. The system "
        "automatically fetches Sentinel-2 Level-2A imagery (Sentinel Hub Process API with AWS Element84 STAC fallback), performs "
        "cloud/shadow masking and Laplacian blur assessment, runs the trained PyTorch Siamese U-Net model (with OpenCV AbsDiff "
        "fallback), overlays optional Google Earth Engine Dynamic World land-cover trends alongside Open-Meteo ERA5 weather "
        "and OSM hydrography context, and generates an interactive dashboard view, bounding-box change overlay, and printable "
        "HTML/PDF audit report with live job-progress tracking."
    )
    ax.text(0, y, wrap_block(txt, 134), fontsize=7.25, color=SLATE, va="top", linespacing=1.35)
    y -= 0.126

    # 1.6 Key Applications (5 clean horizontal mini-cards)
    y = section_heading(ax, y, "1.6", "KEY APPLICATIONS")
    apps = [
        ("Land-Use & Land-\nCover Monitoring", "Track transitions across\nforest, bare soil, water,\nand built-up surfaces."),
        ("Waterbody &\nLake Monitoring", "Measure shoreline shifts,\ninundation, and proximity\nto lakes and rivers."),
        ("Environmental\nChange Detection", "Flag vegetation loss,\ndrought stress, or greening\nbacked by climate context."),
        ("Urban Expansion\nAnalysis", "Detect new structures,\nroads, and impervious\nsurface growth over time."),
        ("Agricultural\nMonitoring", "Distinguish cyclical crop\nphenology from permanent\nland-use conversion."),
    ]
    cw = 0.188
    gap = 0.015
    for i, (atitle, adesc) in enumerate(apps):
        cx = i * (cw + gap)
        card_box(ax, cx, y, cw, 0.120, facecolor="#FFFFFF", edgecolor=BORDER, lw=0.8)
        ax.add_patch(Rectangle((cx, y - 0.008), cw, 0.008, facecolor=TEAL if i % 2 == 0 else NAVY, edgecolor="none"))
        ax.text(cx + cw / 2, y - 0.034, atitle, fontsize=6.55, fontweight="bold",
                color=NAVY, ha="center", va="center", linespacing=1.2)
        ax.text(cx + cw / 2, y - 0.081, adesc, fontsize=5.95, color=MUTED,
                ha="center", va="center", linespacing=1.32)

    return fig


# =============================================================================
# PAGE 2: PROBLEM STATEMENT, OBJECTIVES AND REQUIREMENTS
# =============================================================================
def build_page_2():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    draw_chrome(fig, 2, "SECTION 2 & 3", "PROBLEM STATEMENT, OBJECTIVES & REQUIREMENTS")

    ax = fig.add_axes([0.048, 0.052, 0.904, 0.865])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.985

    # A. Problem Statement
    y = section_heading(ax, y, "A", "PROBLEM STATEMENT")
    card_box(ax, 0, y, 1.0, 0.148, facecolor=BLUE_LIGHT, edgecolor=BLUE_BORDER, lw=0.8)
    ps_text = (
        "Monitoring geographical changes manually across multi-date satellite imagery is slow, subjective, and unscalable for\n"
        "municipalities, researchers, and environmental agencies. Four core technical challenges limit conventional monitoring:\n"
        "  • Cloud & Shadow Interference: Optical Sentinel-2 scenes are frequently obscured by clouds, cirrus haze, or dark\n"
        "    cloud shadows that mimic surface change if not masked before comparison.\n"
        "  • Environmental & Seasonal Variations: Normal monsoon greening, dry-season browning, and crop harvesting alter pixel\n"
        "    reflectance without representing permanent structural change.\n"
        "  • Radiometric & Image Quality Differences: Variations in sun angle, haze, sensor sharpness, or spatial framing\n"
        "    degrade simple pixel-difference baselines and trigger false alerts.\n"
        "  • Need for Automated, Auditable Analysis: An automated pipeline is needed to align images, screen quality, detect\n"
        "    changes using deep learning, add environmental context, and log reproducible records."
    )
    ax.text(0.018, y - 0.012, ps_text, fontsize=6.85, color=SLATE, va="top", linespacing=1.30)
    y -= 0.168

    # B. Objectives
    y = section_heading(ax, y, "B", "PROJECT OBJECTIVES")
    objectives = [
        ("1. Automated Satellite Acquisition:", "Retrieve cloud-filtered Sentinel-2 L2A imagery for any user-selected location and date pair."),
        ("2. Multi-Temporal Image Comparison:", "Align, resize, and spatially harmonize T₁ (before) and T₂ (after) scenes onto a common 512×512 grid."),
        ("3. Cloud Screening & Preprocessing:", "Apply ESA SCL decoding and RGB whiteness filtering to mask clouds/shadows and check blur."),
        ("4. Deep Learning Change Detection:", "Detect pixel-level changes using a PyTorch Siamese U-Net with an OpenCV AbsDiff fallback."),
        ("5. Environmental Context Analysis:", "Combine Dynamic World probabilities, spectral proxies, ERA5 weather, and OSM water-body context."),
        ("6. Clear Visualisation & Reporting:", "Render before/after comparisons, red change overlays, anomaly bounding boxes, and printable reports."),
        ("7. Persistent Record Management:", "Store analysis metadata, provenance, metrics, and user reports safely in an SQLite database."),
    ]
    for i, (bold_part, desc_part) in enumerate(objectives):
        bg = BG_SOFT if i % 2 == 0 else "#FFFFFF"
        ax.add_patch(Rectangle((0, y - 0.0235), 1.0, 0.0235, facecolor=bg, edgecolor=BORDER, lw=0.4))
        ax.text(0.015, y - 0.0117, bold_part, fontsize=7.0, fontweight="bold", color=NAVY, va="center")
        ax.text(0.320, y - 0.0117, desc_part, fontsize=6.9, color=SLATE, va="center")
        y -= 0.024
    y -= 0.018

    # C. Functional Requirements
    y = section_heading(ax, y, "C", "FUNCTIONAL REQUIREMENTS")
    fr_labels = ["ID", "Module / Feature", "Functional Specification (Implemented in TGAD)"]
    fr_data = [
        ["FR1", "User Auth & Security", "User registration, bcrypt password hashing, session login, and OTP-based password reset."],
        ["FR2", "Area & Date Selection", "Interactive Leaflet map picker, Nominatim geocoding, custom bounding-box radius & date pair."],
        ["FR3", "Satellite Acquisition", "Automated Sentinel Hub Process API fetch with AWS Element84 STAC & local-cache fallback."],
        ["FR4", "Cloud & Blur Screening", "Per-pixel SCL / RGB cloud & shadow masking plus Laplacian variance blur-quality check."],
        ["FR5", "Change Detection Engine", "Siamese U-Net inference with High/Medium/Low thresholds (0.35 / 0.50 / 0.65) + AbsDiff fallback."],
        ["FR6", "Context & Zoning Audit", "Optional Dynamic World series, VARI/GLI/NDWI-RGB indices, Open-Meteo ERA5, OSM waterbodies."],
        ["FR7", "Visualisation & Reports", "Change overlay with bounding boxes, live progress polling, dashboard, and print-to-PDF report."],
        ["FR8", "Persistence & History", "SQLite storage for analyses, citizen reports, landowners, OTP tokens, and geocoding cache."],
    ]
    tbl_fr = ax.table(cellText=fr_data, colLabels=fr_labels, loc="upper left",
                      bbox=[0, y - 0.198, 1.0, 0.198], colWidths=[0.07, 0.24, 0.69])
    style_table(tbl_fr, header_bg=NAVY, font_size=6.55, col_align=["center", "left", "left"], bold_cols=[0, 1], pad=0.045)
    y -= 0.220

    # D. Non-Functional Requirements
    y = section_heading(ax, y, "D", "NON-FUNCTIONAL REQUIREMENTS")
    nfr_cards = [
        ("Accuracy", "Masks clouded pixels before scoring; reports both valid-pixel and total-grid change ratios; separates DL output from advisory context."),
        ("Usability", "Responsive web interface with map selection, clear sensitivity presets, side-by-side visuals, and live 0–100% progress feedback."),
        ("Reliability", "Multi-tier fallback: Sentinel Hub → AWS STAC → local cache; Siamese U-Net → OpenCV AbsDiff; Overpass API → local catalog."),
        ("Maintainability", "Modular Python design separating app.py routes from ml/ modules (model, inference, cloud, blur, spectral, zoning, legality)."),
        ("Performance", "In-memory model warmup, scene/weather/OSM caching, parallel threads; CPU inference measured at ~247.5 ms/pair (256×256)."),
    ]
    ncw = 0.188
    ngap = 0.015
    for i, (ntitle, nbody) in enumerate(nfr_cards):
        nx = i * (ncw + ngap)
        card_box(ax, nx, y, ncw, 0.122, facecolor=BG_SOFT, edgecolor=BORDER, lw=0.75)
        ax.add_patch(Rectangle((nx, y - 0.024), ncw, 0.024, facecolor=TEAL if i % 2 == 0 else NAVY_MID, edgecolor="none"))
        ax.text(nx + ncw / 2, y - 0.012, ntitle, color="#FFFFFF", fontsize=6.9, fontweight="bold", ha="center", va="center")
        ax.text(nx + 0.010, y - 0.034, wrap_block(nbody, 22), color=SLATE, fontsize=5.7, va="top", linespacing=1.34)
    y -= 0.142

    # E. Hardware and Software Requirements
    y = section_heading(ax, y, "E", "HARDWARE AND SOFTWARE REQUIREMENTS (ACTUAL PROJECT ENVIRONMENT)")
    hs_labels = ["Category", "Specification / Verified Version", "Role in TGAD System"]
    hs_data = [
        ["Processor (Min / Dev)", "Multi-core x86-64 CPU (e.g., Intel i5/i7, 12 logical cores tested)", "Web server, image processing & CPU PyTorch inference"],
        ["Memory & Storage", "8 GB RAM min (16 GB rec.), ≥ 5 GB free disk space", "Dataset, PyTorch checkpoints (93.3 MB), scene cache & DB"],
        ["GPU (Optional)", "NVIDIA CUDA-compatible GPU (CPU-only verified in current host)", "Accelerates Siamese U-Net training & batch evaluation"],
        ["OS & Runtime", "Windows 10/11 or Linux (Docker); Python 3.12 (.venv)", "Application host runtime & virtual environment"],
        ["Web Framework", "Flask 3.1.3, Werkzeug 3.1.6, Waitress 3.0.0 (WSGI), Jinja2", "Backend routing, APIs, auth, templates & WSGI serving"],
        ["AI / Deep Learning", "PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, scikit-learn 1.9.1", "Siamese U-Net (7.76M) & EtiologyNet (7,846 params)"],
        ["CV & Geospatial", "OpenCV 4.13.0, NumPy 2.4.3, rasterio 1.5.2, geopy 2.4.1, Pillow 13", "Filtering, SCL GeoTIFF reads, geodesic area & distances"],
        ["External Data APIs", "Sentinel Hub Process API, AWS Element84 STAC, GEE Dynamic World V1", "Sentinel-2 L2A scenes & optional land-cover series"],
        ["Context & Database", "Open-Meteo ERA5 API, OSM Overpass API, Nominatim; SQLite 3", "Weather reanalysis, water geometry, geocoding & records"],
    ]
    tbl_hs = ax.table(cellText=hs_data, colLabels=hs_labels, loc="upper left",
                      bbox=[0, 0.006, 1.0, y - 0.010], colWidths=[0.20, 0.44, 0.36])
    style_table(tbl_hs, header_bg=NAVY_MID, font_size=6.4, bold_cols=[0], pad=0.042)

    return fig


# =============================================================================
# PAGE 3: DESIGN AND METHODOLOGY
# =============================================================================
def build_page_3():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    draw_chrome(fig, 3, "SECTION 4", "DESIGN AND METHODOLOGY")

    ax = fig.add_axes([0.048, 0.052, 0.904, 0.865])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.985
    y = section_heading(ax, y, "4.1", "SYSTEM ARCHITECTURE AND END-TO-END PROCESSING PIPELINE")

    # Architecture Block Diagram Canvas
    diag_top = y
    diag_h = 0.272
    card_box(ax, 0, diag_top, 1.0, diag_h, facecolor=BG_SOFT, edgecolor=BORDER, lw=0.9, radius=0.012)
    ax.text(0.5, diag_top - 0.018, "TGAD END-TO-END PROCESSING PIPELINE BLOCK DIAGRAM",
            fontsize=8.0, fontweight="bold", color=NAVY, ha="center", va="center")

    def draw_node(x, yc, w, h, title, sub, bg, ec, title_color="#FFFFFF", sub_color="#E2E8F0", lw=1.0):
        ax.add_patch(FancyBboxPatch(
            (x, yc - h / 2), w, h,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=bg, edgecolor=ec, linewidth=lw
        ))
        ax.text(x + w / 2, yc + h * 0.14, title, fontsize=6.45, fontweight="bold",
                color=title_color, ha="center", va="center", linespacing=1.12)
        ax.text(x + w / 2, yc - h * 0.22, sub, fontsize=5.35,
                color=sub_color, ha="center", va="center", linespacing=1.15)

    def draw_arrow(x1, y1, x2, y2, color=NAVY_MID):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=color, lw=1.25, shrinkA=1, shrinkB=1
        ))

    # Row 1 (Stages 1 -> 5)
    r1_y = diag_top - 0.080
    bw, bh = 0.168, 0.074
    r1_nodes = [
        ("1. User Input", "Location / BBox\n& Dates (T₁, T₂)", NAVY, NAVY),
        ("2. Satellite Data\nAcquisition", "Sentinel-2 L2A\nHub API / STAC", NAVY_MID, NAVY_MID),
        ("3. Cloud Screening", "ESA SCL Classes\n& RGB Whiteness", "#0369A1", "#0369A1"),
        ("4. Preprocessing", "Align, Resize\n512×512 & Mask", "#0284C7", "#0284C7"),
        ("5. Image Quality\nAssessment", "Laplacian Variance\nBlur Detection", "#0E7490", "#0E7490"),
    ]
    xs1 = [0.022 + i * 0.197 for i in range(5)]
    for i, (t, s, bg, ec) in enumerate(r1_nodes):
        draw_node(xs1[i], r1_y, bw, bh, t, s, bg, ec)
        if i < 4:
            draw_arrow(xs1[i] + bw, r1_y, xs1[i + 1], r1_y)

    # Dashed group box separating Row 2 (DL Output vs Environmental Context)
    r2_y = diag_top - 0.196
    xs2 = [0.068, 0.308, 0.562, 0.785]
    ws2 = [0.195, 0.205, 0.175, 0.180]

    # Visual highlight behind Stage 6 (Deep Learning Model Output)
    ax.add_patch(FancyBboxPatch(
        (xs2[0] - 0.014, r2_y - 0.056), ws2[0] + 0.028, 0.110,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor="#DBEAFE", edgecolor="#2563EB", linewidth=0.9, linestyle="--"
    ))
    ax.text(xs2[0] + ws2[0] / 2, r2_y - 0.048, "DEEP LEARNING OUTPUT",
            fontsize=5.0, fontweight="bold", color="#1D4ED8", ha="center", va="center")

    # Visual highlight behind Stage 7 (Environmental Context Analysis)
    ax.add_patch(FancyBboxPatch(
        (xs2[1] - 0.014, r2_y - 0.056), ws2[1] + 0.028, 0.110,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor="#CCFBF1", edgecolor="#0F766E", linewidth=0.9, linestyle="--"
    ))
    ax.text(xs2[1] + ws2[1] / 2, r2_y - 0.048, "CONTEXTUAL INTERPRETATION",
            fontsize=5.0, fontweight="bold", color="#0F766E", ha="center", va="center")

    # Connector from Stage 5 down-left to Stage 6
    ax.plot([xs1[4] + bw / 2, xs1[4] + bw / 2, xs2[0] + ws2[0] / 2],
            [r1_y - bh / 2, r1_y - 0.056, r1_y - 0.056], color=NAVY_MID, lw=1.2)
    draw_arrow(xs2[0] + ws2[0] / 2, r1_y - 0.056, xs2[0] + ws2[0] / 2, r2_y + 0.039)

    draw_node(xs2[0], r2_y + 0.004, ws2[0], 0.072,
              "6. Siamese U-Net", "Dual Encoder + |f₁−f₂|\nChange Prob. Map (Th)", "#1D4ED8", "#1E40AF")
    draw_node(xs2[1], r2_y + 0.004, ws2[1], 0.072,
              "7. Environmental Context\nAnalysis", "Dynamic World • VARI/NDWI\nERA5 • OSM • EtiologyNet", "#0F766E", "#115E59")
    draw_node(xs2[2], r2_y + 0.004, ws2[2], 0.072,
              "8. Result Generation", "Neutral Alert, Boxes\n& Advisory Status", "#475569", "#334155")
    draw_node(xs2[3], r2_y + 0.004, ws2[3], 0.072,
              "9. Visualisation &\nSQLite Storage", "Dashboard, Report PDF\n& analysis.db Record", NAVY, NAVY)

    draw_arrow(xs2[0] + ws2[0], r2_y + 0.004, xs2[1], r2_y + 0.004, color="#1E40AF")
    draw_arrow(xs2[1] + ws2[1], r2_y + 0.004, xs2[2], r2_y + 0.004, color="#0F766E")
    draw_arrow(xs2[2] + ws2[2], r2_y + 0.004, xs2[3], r2_y + 0.004, color=NAVY)

    # Legend note inside bottom edge of diagram
    ax.text(0.020, diag_top - diag_h + 0.011,
            "Note: OpenCV AbsDiff serves as an automatic fallback if the Siamese U-Net checkpoint is unavailable. "
            "Google Dynamic World V1 runs optionally when Earth Engine credentials are enabled.",
            fontsize=5.5, color=MUTED, va="center")

    y -= (diag_h + 0.026)

    # 4.2 Stage-by-Stage Pipeline Description (10 numbered stages)
    y = section_heading(ax, y, "4.2", "STAGE-BY-STAGE METHODOLOGY")

    stages = [
        ("1", "Location & Period Selection",
         "The user selects an area via Nominatim search, Leaflet map click, or lat/lon coordinates with a configurable "
         "bounding-box radius (default ±0.01° ≈ 4.80 km² near Bengaluru) and two dates (From Date T₁ < To Date T₂)."),
        ("2", "Satellite Imagery Acquisition",
         "Sentinel Hub Process API is queried first (bands B04/B03/B02, ±14-day window, least cloud cover). "
         "If unavailable, AWS Element84 STAC fetches Sentinel-2 L2A GeoTIFF COGs using rasterio, falling back to local cache."),
        ("3", "Data Discovery & Cloud Screening",
         "STAC scenes are ranked by date proximity and cloud percentage. ESA Scene Classification Layer (SCL) masks clouds "
         "(8–10) and shadows (3), while RGB spectral whiteness filtering screens Sentinel Hub / cached PNG scenes."),
        ("4", "Image Preprocessing & Validation",
         "T₁ and T₂ images are aligned to a common 512×512 analysis grid (harmonize_scenes_and_masks), validating format, "
         "dimensions, and intersecting both clear masks via logical AND so obscured pixels are never scored as changed."),
        ("5", "Image Quality Check (Blur Detection)",
         "ml/blur_detector.py computes the 64-bit Laplacian variance of each grayscale scene. Scores below 60.0 are flagged "
         "as degraded/blurry, warning users that fine structural boundaries may not be resolvable."),
        ("6", "Change Detection (Siamese U-Net)",
         "256×256 ImageNet-normalized frames pass through SiameseUNet's shared encoder; |f₁−f₂| skips feed the decoder for "
         "global thresholding (0.35/0.50/0.65) and 3×3 opening. Falls back to OpenCV AbsDiff if weights fail."),
        ("7", "Environmental Context Analysis",
         "Parallel threads run optional Dynamic World V1 (temporal_monitor.py), RGB proxies (VARI/GLI/NDWI-RGB/built-up), "
         "Open-Meteo ERA5 normals, and OSM Overpass/catalog hydrography with geodesic distances."),
        ("8", "Anomaly Interpretation & Result Generation",
         "Contours ≥ 250 px become georeferenced anomaly bounding boxes (tl_lat/lon, br_lat/lon, area in m²). "
         "EtiologyNet (16 features → 6 classes) suggests likely drivers, and legality_engine.py generates an advisory, "
         "non-accusatory compliance pointer paired with determine_neutral_alert()."),
        ("9", "Before-and-After Visualisation & Reporting",
         "Produces a red semi-transparent change overlay with yellow bounding boxes and top metric banner. "
         "The web UI displays side-by-side images, spectral/weather summaries, live progress bar, and print-ready PDF report."),
        ("10", "Persistent SQLite Storage",
         "Every completed run writes immutable metadata—dates, clear %, model name, changed ratios, geodesic area, "
         "bounding boxes JSON, and geospatial intelligence JSON—into analysis.db with pipeline provenance tagging."),
    ]

    row_h = 0.0468
    for idx, (num, stitle, sdesc) in enumerate(stages):
        bg = "#FFFFFF" if idx % 2 == 0 else BG_SOFT
        card_box(ax, 0, y, 1.0, row_h - 0.004, facecolor=bg, edgecolor=BORDER, lw=0.5, radius=0.006)
        badge_col = "#1D4ED8" if num == "6" else ("#0F766E" if num == "7" else (NAVY if int(num) <= 5 else NAVY_MID))
        ax.add_patch(FancyBboxPatch((0.010, y - row_h + 0.012), 0.030, row_h - 0.020,
                                    boxstyle="round,pad=0.001,rounding_size=0.005",
                                    facecolor=badge_col, edgecolor="none"))
        ax.text(0.025, y - (row_h - 0.004) / 2, num, color="#FFFFFF", fontsize=6.9,
                fontweight="bold", ha="center", va="center")
        ax.text(0.052, y - 0.0115, stitle, fontsize=6.95, fontweight="bold", color=NAVY, va="center")
        ax.text(0.052, y - 0.0210, wrap_block(sdesc, 146), fontsize=5.35, color=SLATE, va="top", linespacing=1.26)
        y -= row_h

    y -= 0.010
    # Clear distinction callout box
    card_box(ax, 0, y, 0.49, 0.106, facecolor="#DBEAFE", edgecolor="#2563EB", lw=0.9, radius=0.008)
    card_box(ax, 0.51, y, 0.49, 0.106, facecolor="#CCFBF1", edgecolor="#0F766E", lw=0.9, radius=0.008)
    ax.text(0.016, y - 0.017, "Deep Learning Model Output  (WHERE & HOW MUCH)",
            fontsize=6.9, fontweight="bold", color="#1E40AF")
    ax.text(0.016, y - 0.036,
            "• Input: Dual-date aligned RGB satellite images (T₁, T₂).\n"
            "• Output: Continuous probability map P(x,y) in [0, 1], binary mask,\n"
            "  changed pixel count, ratios, and bounding-box clusters.\n"
            "• Limitation: Detects visual change only—cannot prove legality\n"
            "  or cause (e.g., construction vs. seasonal farming).",
            fontsize=6.05, color=SLATE, va="top", linespacing=1.32)
    ax.text(0.526, y - 0.017, "Environmental Context Analysis  (WHY & SIGNIFICANCE)",
            fontsize=6.9, fontweight="bold", color="#0F766E")
    ax.text(0.526, y - 0.036,
            "• Input: Dynamic World V1, RGB spectral proxies (VARI, NDWI-RGB),\n"
            "  Open-Meteo ERA5 climate data, and OSM water geometry.\n"
            "• Output: Likely driver hints (EtiologyNet), weather anomalies,\n"
            "  and riparian setback flags (advisory, requires survey).\n"
            "• Benefit: Reduces false alarms from rain, drought, or seasons.",
            fontsize=6.05, color=SLATE, va="top", linespacing=1.32)

    return fig


# =============================================================================
# PAGE 4: IMPLEMENTATION ASPECTS & TWO WORKING CODE FUNCTIONS
# =============================================================================
def build_page_4():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    draw_chrome(fig, 4, "SECTION 5", "IMPLEMENTATION ASPECTS & WORKING CODE")

    ax = fig.add_axes([0.048, 0.052, 0.904, 0.865])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.985
    y = section_heading(ax, y, "5.1", "PYTHON & FLASK SYSTEM IMPLEMENTATION OVERVIEW")

    impl_grid = [
        ("Backend & Job Manager", "app.py, wsgi.py",
         "Modular Flask 3.1.3 app served via Waitress WSGI. ANALYSIS_JOB_MANAGER runs async analysis threads with monotonic 0–100% stage updates."),
        ("Satellite Acquisition", "fetch_satellite_image()",
         "OAuth2 Sentinel Hub Process API (B04/B03/B02) with AWS Element84 STAC + rasterio GeoTIFF windowing and local scene cache fallback."),
        ("Image Preprocessing", "cloud_screening.py, blur_detector.py",
         "ESA SCL decoding (classes 3, 8–10 masked), RGB whiteness cloud filter, harmonize_scenes_and_masks (512×512), and Laplacian sharpness check."),
        ("Deep Learning Integration", "ml/model.py, ml/inference.py",
         "Pre-warmed SiameseUNet (7.76M params, 256×256 input). Computes multiscale |f₁−f₂|, thresholds globally, extracts WGS-84 geodesic areas & boxes."),
        ("Environmental Analysis", "geospatial_intelligence.py, temporal_monitor.py",
         "Parallel ThreadPoolExecutor fetches Open-Meteo ERA5 & OSM Overpass waterbodies, computes VARI/GLI/NDWI-RGB, optional Dynamic World V1 & EtiologyNet."),
        ("Database Management", "analysis.db (SQLite 3)",
         "Auto-migrating schema with 6 tables: analysis (116 rows), reports (31), landowners (31), area_cache (434), users (3), otp_tokens (8)."),
        ("Frontend & Visualisation", "templates/*.html, Leaflet.js",
         "Jinja2 UI with interactive map picker, side-by-side image viewer, red change mask with yellow bounding boxes, and @media print PDF report."),
        ("API Communication", "REST JSON Endpoints",
         "/auto-analyze, /api/analysis/start, /api/analysis/job/<id> (polling), /upload, /api/geospatial-intelligence, /api/search-areas, /api/reports."),
    ]
    cw, ch = 0.488, 0.064
    for i, (title, files, desc) in enumerate(impl_grid):
        col = i % 2
        row = i // 2
        gx = col * 0.512
        gy = y - row * (ch + 0.007)
        card_box(ax, gx, gy, cw, ch, facecolor=BG_SOFT if row % 2 == 0 else "#FFFFFF", edgecolor=BORDER, lw=0.65)
        ax.add_patch(Rectangle((gx, gy - ch), 0.009, ch, facecolor=TEAL if col == 1 else NAVY, edgecolor="none"))
        ax.text(gx + 0.018, gy - 0.015, title, fontsize=6.9, fontweight="bold", color=NAVY, va="center")
        ax.text(gx + cw - 0.010, gy - 0.015, files, fontsize=5.35, color=TEAL, fontweight="bold", ha="right", va="center")
        ax.text(gx + 0.018, gy - 0.029, wrap_block(desc, 62), fontsize=5.8, color=SLATE, va="top", linespacing=1.28)

    y -= (4 * (ch + 0.007) + 0.018)

    def render_code_card(y_top, badge, fn_title, source_ref, code_lines, explanation, io_text, contribution):
        # Card title strip
        ax.add_patch(FancyBboxPatch((0, y_top - 0.026), 1.0, 0.026,
                                    boxstyle="round,pad=0.001,rounding_size=0.005",
                                    facecolor=NAVY_MID, edgecolor="none"))
        ax.text(0.014, y_top - 0.013, f"{badge}  |  {fn_title}", color="#FFFFFF",
                fontsize=7.35, fontweight="bold", va="center")
        ax.text(0.986, y_top - 0.013, f"Source: {source_ref}", color="#93C5FD",
                fontsize=6.25, ha="right", va="center")

        # Dark code block
        line_h = 0.0145
        code_h = len(code_lines) * line_h + 0.016
        code_top = y_top - 0.029
        ax.add_patch(Rectangle((0, code_top - code_h), 1.0, code_h, facecolor=SLATE_DARK, edgecolor="#1E293B", lw=0.8))

        for i, line in enumerate(code_lines):
            ly = code_top - 0.013 - i * line_h
            # Line number
            ax.text(0.026, ly, f"{i + 1:2d}", color="#64748B", fontsize=6.05,
                    fontfamily="Consolas", ha="right", va="center")
            # Simple syntax color selection
            stripped = line.lstrip()
            if stripped.startswith("#"):
                col = "#94A3B8"
            elif stripped.startswith(("def ", "if ", "return ", "raise ", "and ", "for ")):
                col = "#7DD3FC"
            else:
                col = "#E2E8F0"
            ax.text(0.042, ly, line, color=col, fontsize=6.3,
                    fontfamily="Consolas", va="center")

        # Explanation + I/O + Contribution footer card
        info_top = code_top - code_h - 0.004
        info_h = 0.074
        card_box(ax, 0, info_top, 1.0, info_h, facecolor=BG_SOFT, edgecolor=BORDER, lw=0.65, radius=0.005)
        ax.text(0.014, info_top - 0.014, "Explanation:", fontsize=6.35, fontweight="bold", color=NAVY, va="center")
        ax.text(0.118, info_top - 0.014, explanation, fontsize=6.15, color=SLATE, va="center")
        ax.text(0.014, info_top - 0.036, "Input / Output:", fontsize=6.35, fontweight="bold", color=TEAL, va="center")
        ax.text(0.118, info_top - 0.036, io_text, fontsize=6.15, color=SLATE, va="center")
        ax.text(0.014, info_top - 0.058, "System Role:", fontsize=6.35, fontweight="bold", color=NAVY_MID, va="center")
        ax.text(0.118, info_top - 0.058, contribution, fontsize=6.15, color=SLATE, va="center")

        return info_top - info_h - 0.018

    y = section_heading(ax, y, "5.2", "TWO CORE WORKING CODE FUNCTIONS (FROM EXISTING TGAD PROJECT)")

    # Function 1: ml/blur_detector.py — compute_laplacian_variance (10 lines)
    fn1_code = [
        'def compute_laplacian_variance(image_input):',
        '    # Load satellite image from path or reuse existing NumPy array',
        '    img = cv2.imread(image_input) if isinstance(image_input, str) else image_input',
        '    if img is None:',
        '        raise ValueError("Could not read image from path.")',
        '    # Convert 3-channel BGR image to single-channel grayscale',
        '    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img',
        '    # Compute 64-bit Laplacian edge response and measure its variance',
        '    laplacian = cv2.Laplacian(gray, cv2.CV_64F)',
        '    return round(float(laplacian.var()), 2)',
    ]
    y = render_code_card(
        y,
        "FUNCTION 1",
        "compute_laplacian_variance(image_input)",
        "ml/blur_detector.py  (Lines 11–34)",
        fn1_code,
        "Applies a second-derivative Laplacian filter to measure edge sharpness across a satellite scene.",
        "In: File path (str) or NumPy image array  |  Out: Rounded float variance (e.g., ≥ 100.0 = sharp; < 60.0 = blurry).",
        "Flags degraded or out-of-focus captures before Siamese U-Net inference so blur is never mistaken for land change."
    )

    # Function 2: app.py — determine_neutral_alert (11 lines)
    fn2_code = [
        'def determine_neutral_alert(changed_ratio, temporal_analysis=None):',
        '    # Check if Dynamic World detected a sustained multi-date pattern',
        '    temporal_pattern = (',
        '        temporal_analysis is not None',
        '        and temporal_analysis.get("status") == "assessed"',
        '        and any(p.get("type") != "no_strong_regional_pattern"',
        '                for p in temporal_analysis.get("patterns", []))',
        '    )',
        '    if temporal_pattern: return "Potential Temporal Land-cover Pattern"',
        '    if changed_ratio >= 0.05: return "Significant Observed Change"',
        '    return "Moderate Observed Change" if changed_ratio >= 0.01 else "No Significant Change"',
    ]
    y = render_code_card(
        y,
        "FUNCTION 2",
        "determine_neutral_alert(changed_ratio, temporal_analysis=None)",
        "app.py  (Lines 988–1003)",
        fn2_code,
        "Maps valid-pixel change ratio and optional Dynamic World patterns to a neutral, non-accusatory label.",
        "In: changed_ratio (float, 0–1) & optional Dynamic World dict  |  Out: Descriptive status string for UI/DB.",
        "Links deep-learning output with environmental context while avoiding unsupported claims of illegal activity."
    )

    # Small viva-tip strip
    card_box(ax, 0, y, 1.0, 0.046, facecolor=TEAL_LIGHT, edgecolor=TEAL_BORDER, lw=0.7, radius=0.006)
    tip_txt = (
        "Note for External Review: Function 2 above omits the intermediate 0.002 minor-change tier for brevity; "
        "the full function in app.py lines 988–1003 also returns \"Minor Observed Change\" when 0.002 ≤ changed_ratio < 0.01."
    )
    ax.text(0.016, y - 0.023, wrap_block(tip_txt, 118),
            fontsize=5.9, color="#0F766E", va="center", linespacing=1.30)

    return fig


# =============================================================================
# PAGE 5: RESULTS, CONCLUSION AND FUTURE ENHANCEMENTS
# =============================================================================
def build_page_5():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    draw_chrome(fig, 5, "SECTION 6", "RESULTS, CONCLUSION & FUTURE ENHANCEMENTS")

    # Main axes for headings, tables, text
    ax = fig.add_axes([0.048, 0.052, 0.904, 0.865])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    y = 0.985
    y = section_heading(ax, y, "A", "RESULTS AND EXPERIMENTAL EVALUATION")

    intro_p5 = (
        "Real operational output from Analysis #125 (Gandhinagar / Yelahanka Kere, Bengaluru; 13.1027°N, 77.5963°E) "
        "using live Sentinel-2 L2A scenes, SCL cloud masking, Siamese U-Net inference, and SQLite persistence:"
    )
    ax.text(0, y, wrap_block(intro_p5, 136), fontsize=6.95, color=SLATE, va="top", linespacing=1.30)

    # 3-panel real satellite image strip (separate figure axes inside page)
    img_y = 0.710
    img_h = 0.148
    img_w = 0.278
    xs_img = [0.055, 0.361, 0.667]
    img_specs = [
        (BEFORE_IMG_PATH, "Before Scene (T₁): 2023-02-17", "Clear Pixels: 99.78%  |  512×512 Grid"),
        (AFTER_IMG_PATH, "After Scene (T₂): 2026-11-13", "Clear Pixels: 99.41%  |  512×512 Grid"),
        (CHANGE_IMG_PATH, "Siamese U-Net Change Overlay", "98,478 px (37.83% valid)  |  7 Anomaly Boxes"),
    ]
    for (ipath, cap1, cap2), ix in zip(img_specs, xs_img):
        if os.path.isfile(ipath):
            im = np.array(Image.open(ipath).convert("RGB"))
            ax_im = fig.add_axes([ix, img_y, img_w, img_h])
            ax_im.imshow(im)
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_edgecolor(NAVY_MID)
                sp.set_linewidth(0.9)
            ax_im.set_xlabel(f"{cap1}\n{cap2}", fontsize=5.7, color=SLATE, labelpad=3)

    y = 0.706

    # Operational results + environmental context strip
    card_box(ax, 0, y, 1.0, 0.068, facecolor=BG_SOFT, edgecolor=BORDER, lw=0.7, radius=0.006)
    res_stats = [
        ("STUDY AREA (WGS-84)", "4.799 km² (4.28 m/px)"),
        ("CHANGED PIXELS", "98,478 px (37.83% valid)"),
        ("TOTAL GRID CHANGE", "37.57% (512×512)"),
        ("WEATHER (ERA5)", "3,198.8 mm / 1,367 d (−0.43°C)"),
        ("SQLITE RECORDS", "116 analyses • 31 reports"),
    ]
    for i, (sk, sv) in enumerate(res_stats):
        sx = 0.015 + i * 0.197
        ax.text(sx, y - 0.019, sk, fontsize=5.3, fontweight="bold", color=TEAL)
        ax.text(sx, y - 0.044, sv, fontsize=6.45, fontweight="bold", color=NAVY)
        if i < 4:
            ax.plot([sx + 0.184, sx + 0.184], [y - 0.056, y - 0.012], color=BORDER, lw=0.55)
    y -= 0.082

    # Case study context bullets + compact verification table side-by-side
    ax.text(0, y, "Verified Test-Split Benchmark  (LEVIR-CD: 150 independent pairs, 9,830,400 pixels  •  Source: eval_out/results.csv)",
            fontsize=7.0, fontweight="bold", color=NAVY)
    y -= 0.012

    bm_labels = ["Method / Configuration", "Acc.", "Prec.", "Recall", "F1", "IoU", "CPU Time"]
    bm_rows = [
        ["Siamese U-Net (2 ep, Th = 0.50 — Optimal)", "86.07%", "0.2399", "0.2606", "0.2498", "0.1428", "247.5 ms"],
        ["Siamese U-Net (2 ep, Th = 0.35 — High Sens.)", "35.54%", "0.1108", "0.8883", "0.1970", "0.1092", "247.5 ms"],
        ["Siamese U-Net (2 ep, Th = 0.65 — Low Sens.)", "87.01%", "0.1542", "0.1026", "0.1232", "0.0657", "247.5 ms"],
        ["OpenCV AbsDiff Baseline (Th = 30)", "49.13%", "0.1062", "0.6357", "0.1819", "0.1001", "0.84 ms"],
    ]
    tbl_bm = ax.table(cellText=bm_rows, colLabels=bm_labels, loc="upper left",
                      bbox=[0, y - 0.112, 0.64, 0.112],
                      colWidths=[0.42, 0.10, 0.095, 0.095, 0.09, 0.09, 0.11])
    style_table(tbl_bm, header_bg=NAVY_MID, font_size=6.15,
                col_align=["left", "center", "center", "center", "center", "center", "center"],
                row_colors={1: BLUE_LIGHT}, bold_cols=[0, 4], pad=0.04)

    # Mini Val-F1 training curve from eval_out/train_log.csv (Epochs 1–24)
    if os.path.isfile(TRAIN_LOG_CSV):
        eps, vf1s, vious = [], [], []
        with open(TRAIN_LOG_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                eps.append(int(row["epoch"]))
                vf1s.append(float(row["val_f1"]))
                vious.append(float(row["val_iou"]))
        ax_tr = fig.add_axes([0.672, 0.492, 0.272, 0.088])
        ax_tr.plot(eps, vf1s, color="#2563EB", lw=1.4, marker="o", markersize=2.1, label="Val F1")
        ax_tr.plot(eps, vious, color="#0E7490", lw=1.15, linestyle="--", label="Val IoU")
        best_i = int(np.argmax(vf1s))
        ax_tr.scatter([eps[best_i]], [vf1s[best_i]], color="#D97706", s=20, zorder=5)
        ax_tr.set_title(f"Extended Training Val (Best F1: {vf1s[best_i]:.4f} @ Ep {eps[best_i]})",
                        fontsize=5.55, fontweight="bold", color=NAVY, pad=3)
        ax_tr.set_xlabel("Epoch (train_log.csv, 1–24)", fontsize=5.0, color=MUTED, labelpad=1)
        ax_tr.tick_params(labelsize=4.9, colors=SLATE, pad=1)
        ax_tr.set_ylim(0, 0.60)
        ax_tr.grid(True, linestyle=":", alpha=0.5, lw=0.5)
        ax_tr.legend(fontsize=4.9, loc="lower right", frameon=True)
        for sp in ["top", "right"]:
            ax_tr.spines[sp].set_visible(False)

    y -= 0.130

    # Honest Evaluation Note Box
    card_box(ax, 0, y, 1.0, 0.092, facecolor=AMBER_BG, edgecolor=AMBER_BORDER, lw=0.75, radius=0.006)
    ax.text(0.015, y - 0.015, "KEY OBSERVATIONS & SCIENTIFIC HONESTY NOTES",
            fontsize=6.4, fontweight="bold", color=AMBER_TEXT, va="center")
    obs_txt = (
        "• Siamese U-Net (Th=0.50) cuts false-positive pixels from 4,682,051 (OpenCV AbsDiff) down to 722,313, improving Precision (0.24 vs 0.11) and Accuracy (86.1% vs 49.1%).\n"
        "• Extended CPU training (train_long.py, 150 pairs/epoch) lifted Val F1 from 0.2388 to 0.4865 (Val IoU 0.3214, Epoch 22); test run pending epochs 25–40.\n"
        "• Analysis #125 context: ΔVARI = +0.0759 (greening), OSM Yelahanka Kere extract (0.0 m boundary dist., non-cadastral), EtiologyNet: Natural Greening (0.6845).\n"
        "• EtiologyNet's 99.31% accuracy is on synthetic Monte Carlo data—NOT empirical field labels; Dynamic World V1 requires Earth Engine credentials when enabled."
    )
    ax.text(0.015, y - 0.030, obs_txt, fontsize=5.65, color="#78350F", va="top", linespacing=1.36)
    y -= 0.112

    # B. Conclusion
    y = section_heading(ax, y, "B", "CONCLUSION")
    conc_txt = (
        "The TGAD system successfully demonstrates an end-to-end automated workflow for satellite image change detection and "
        "land monitoring using Python, Flask, PyTorch, Sentinel-2 L2A imagery, OpenCV, and SQLite. By uniting cloud/shadow "
        "screening, Laplacian blur validation, multiscale Siamese U-Net feature differencing, and multi-source environmental "
        "context (optional Dynamic World V1 probabilities, spectral proxies, ERA5 weather reanalysis, and OSM hydrography), the "
        "platform reduces manual inspection effort and minimizes noise from clouds or seasonal shifts. Its modular design, "
        "fallback resilience, live job-progress tracking, and honest separation of deep-learning detection from advisory "
        "contextual interpretation make it a reliable, reproducible foundation for environmental monitoring demonstrations."
    )
    ax.text(0, y, wrap_block(conc_txt, 132), fontsize=7.05, color=SLATE, va="top", linespacing=1.38)
    y -= 0.118

    # C. Future Enhancements (6 structured cards in 3x2 grid)
    y = section_heading(ax, y, "C", "FUTURE ENHANCEMENTS")
    enh = [
        ("1. Real-Time Satellite Monitoring", "Schedule automated recurring STAC / Sentinel-2 checks via task queues for near-real-time change tracking."),
        ("2. Improved Deep Learning Accuracy", "Complete full 40+ epoch GPU training on multispectral bands (incl. NIR/SWIR) to boost F1/IoU & lower FP."),
        ("3. More Satellite Data Sources", "Integrate Sentinel-1 SAR (cloud-penetrating radar) and Landsat 8/9 imagery for all-weather coverage."),
        ("4. Advanced Geo-Visualisation", "Add GeoJSON polygon export, interactive temporal sliders, and multi-year animated change layers."),
        ("5. Automated Environmental Alerts", "Trigger email, SMS, or webhook alerts when verified buffer-zone changes exceed configurable thresholds."),
        ("6. Larger Geographical Coverage", "Add tiled mosaic inference and PostGIS indexing to monitor district- and state-scale regions efficiently."),
    ]
    ew, eh = 0.320, 0.088
    egap_x, egap_y = 0.020, 0.014
    for i, (etitle, edesc) in enumerate(enh):
        c = i % 3
        r = i // 3
        ex = c * (ew + egap_x)
        ey = y - r * (eh + egap_y)
        card_box(ax, ex, ey, ew, eh, facecolor=BG_SOFT if (r + c) % 2 == 0 else "#FFFFFF", edgecolor=BORDER, lw=0.7)
        ax.add_patch(Rectangle((ex, ey - 0.006), ew, 0.006, facecolor=TEAL if i % 2 == 0 else NAVY, edgecolor="none"))
        ax.text(ex + 0.014, ey - 0.024, etitle, fontsize=6.65, fontweight="bold", color=NAVY, va="center")
        ax.text(ex + 0.014, ey - 0.042, wrap_block(edesc, 37), fontsize=5.95, color=SLATE, va="top", linespacing=1.34)

    return fig


def generate_pdf():
    print(f"Generating 5-page TGAD Phase-II Review PDF: {PDF_PATH}")
    builders = [
        ("Page 1 — Introduction", build_page_1),
        ("Page 2 — Problem Statement, Objectives & Requirements", build_page_2),
        ("Page 3 — Design & Methodology", build_page_3),
        ("Page 4 — Implementation & Working Code Functions", build_page_4),
        ("Page 5 — Results, Conclusion & Future Enhancements", build_page_5),
    ]
    with PdfPages(PDF_PATH) as pdf:
        for idx, (label, fn) in enumerate(builders, start=1):
            fig = fn()
            pdf.savefig(fig)
            preview_path = os.path.join(PREVIEW_DIR, f"tgad_page_{idx}.png")
            fig.savefig(preview_path, dpi=150)
            plt.close(fig)
            print(f"  [OK] {label} -> {preview_path}")

    # Verify PDF page count directly from PDF structure
    with open(PDF_PATH, "rb") as f:
        data = f.read()
    page_count = len(re.findall(rb"/Type\s*/Page(?!\s*s)\b", data))
    size_bytes = os.path.getsize(PDF_PATH)
    print(f"\nPDF written successfully!")
    print(f"  Path       : {PDF_PATH}")
    print(f"  Size       : {size_bytes:,} bytes")
    print(f"  Page count : {page_count}")
    assert page_count == 5, f"Expected exactly 5 pages, got {page_count}"


if __name__ == "__main__":
    generate_pdf()
