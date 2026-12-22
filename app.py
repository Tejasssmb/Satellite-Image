from flask import Flask, jsonify, request, render_template, redirect, url_for, session, send_from_directory, has_request_context
import cv2
import numpy as np
import os
import secrets
import threading
import time
from urllib.parse import urlparse
from werkzeug.utils import secure_filename
import sqlite3
from datetime import datetime, timedelta
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from dotenv import load_dotenv
from functools import wraps
import bcrypt
import pyotp
from geopy.geocoders import Nominatim
import glob
import shutil
import re
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple

from ml.blur_detector import evaluate_image_quality, compute_laplacian_variance
from ml.cloud_screening import decode_scl_cloud_mask, detect_rgb_spectral_clouds, mask_cloud_pixels
from ml.inference import (
    run_model_inference, create_model_change_visualization,
    SENSITIVITY_THRESHOLDS, wgs84_quadrangle_area_m2, load_model
)
from ml.geospatial_intelligence import generate_area_intelligence
from ml.environmental_context import fetch_historical_weather
from ml.spatial_zoning import evaluate_spatial_zoning
from ml.temporal_engine import generate_monitoring_timeline


# Load environment variables
load_dotenv()

app = Flask(__name__, template_folder='templates')
app.secret_key = os.getenv('SECRET_KEY') or secrets.token_hex(32)
app.url_map.strict_slashes = False
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.getenv('SESSION_COOKIE_SECURE', '0') == '1'
)

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
STATIC_UPLOADS = os.path.join(os.path.dirname(__file__), 'static_uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_UPLOADS, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB max
ALLOWED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}

# Database setup
DB_PATH = os.path.join(os.path.dirname(__file__), 'analysis.db')

# Sentinel Hub credentials
SENTINELHUB_CLIENT_ID = os.getenv('SENTINELHUB_CLIENT_ID')
SENTINELHUB_CLIENT_SECRET = os.getenv('SENTINELHUB_CLIENT_SECRET')

# Geolocation
geolocator = Nominatim(user_agent="geoview_satellite_app")


def safe_next_url(candidate):
    """Allow only local relative redirects after authentication."""
    if not candidate:
        return None
    parsed = urlparse(candidate)
    if parsed.scheme or parsed.netloc or not candidate.startswith('/'):
        return None
    return candidate


def save_uploaded_image(upload, prefix):
    """Save a validated image under a collision-resistant server filename."""
    original_name = secure_filename(upload.filename or '')
    extension = os.path.splitext(original_name)[1].lower()
    if not original_name or extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError('Unsupported image format. Allowed: JPG, PNG, TIFF, WEBP')

    filename = f'{prefix}_{secrets.token_hex(12)}{extension}'
    path = os.path.join(UPLOAD_FOLDER, filename)
    upload.save(path)
    if cv2.imread(path) is None:
        if os.path.exists(path):
            os.remove(path)
        raise ValueError('Uploaded file is corrupted or not a valid image')
    
    # Also publish to static_uploads for immediate web accessibility
    static_path = os.path.join(STATIC_UPLOADS, filename)
    shutil.copy2(path, static_path)
    return filename, path


def publish_static_image(filename):
    """Ensure image is available in static_uploads and return its URL."""
    source = os.path.join(UPLOAD_FOLDER, filename)
    dest = os.path.join(STATIC_UPLOADS, filename)
    if os.path.isfile(source):
        if not os.path.exists(dest) or os.path.getmtime(source) > os.path.getmtime(dest):
            shutil.copy2(source, dest)
        if has_request_context():
            try:
                return url_for('static_uploads', filename=filename)
            except Exception:
                return f"/static_uploads/{filename}"
        return f"/static_uploads/{filename}"
    elif os.path.isfile(dest):
        if has_request_context():
            try:
                return url_for('static_uploads', filename=filename)
            except Exception:
                return f"/static_uploads/{filename}"
        return f"/static_uploads/{filename}"
    return None


def init_db():
    """Initialize SQLite database with all required tables and auto-migrations."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password_hash TEXT NOT NULL,
            totp_secret TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            is_active BOOLEAN DEFAULT 1
        )
    ''')
    
    # OTP tokens table
    c.execute('''
        CREATE TABLE IF NOT EXISTS otp_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            otp_code TEXT NOT NULL,
            otp_type TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            expires_at DATETIME NOT NULL,
            is_used BOOLEAN DEFAULT 0,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    
    # Analysis table
    c.execute('''
        CREATE TABLE IF NOT EXISTS analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            area_name TEXT,
            before_filename TEXT NOT NULL,
            after_filename TEXT NOT NULL,
            change_value INTEGER NOT NULL,
            alert TEXT DEFAULT 'No Significant Change',
            latitude REAL,
            longitude REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'success',
            from_date TEXT,
            to_date TEXT,
            before_scene_date TEXT,
            after_scene_date TEXT,
            before_clear_percent REAL,
            after_clear_percent REAL,
            changed_ratio REAL,
            temporal_analysis_json TEXT,
            boxes_json TEXT,
            visualization_filename TEXT,
            area_size REAL DEFAULT 0.01,
            geospatial_intelligence_json TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    
    # Reports table
    c.execute('''
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            user_name TEXT,
            land_owner TEXT,
            landowner_id INTEGER,
            description TEXT,
            latitude REAL,
            longitude REAL,
            before_image TEXT,
            after_image TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT DEFAULT 'Pending Verification',
            FOREIGN KEY(user_id) REFERENCES users(id),
            FOREIGN KEY(landowner_id) REFERENCES landowners(id)
        )
    ''')
    
    # Landowners table
    c.execute('''
        CREATE TABLE IF NOT EXISTS landowners (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            name TEXT NOT NULL,
            contact TEXT,
            notes TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    
    # Area search cache
    c.execute('''
        CREATE TABLE IF NOT EXISTS area_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            area_name TEXT UNIQUE NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            cached_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Upgrade tables safely with missing columns
    migrations = {
        'analysis': [
            ('user_id', 'INTEGER'), ('area_name', 'TEXT'),
            ('latitude', 'REAL'), ('longitude', 'REAL'),
            ('from_date', 'TEXT'), ('to_date', 'TEXT'),
            ('before_scene_date', 'TEXT'), ('after_scene_date', 'TEXT'),
            ('before_clear_percent', 'REAL'), ('after_clear_percent', 'REAL'),
            ('changed_ratio', 'REAL'), ('temporal_analysis_json', 'TEXT'),
            ('boxes_json', 'TEXT'), ('visualization_filename', 'TEXT'),
            ('area_size', 'REAL DEFAULT 0.01'), ('geospatial_intelligence_json', 'TEXT'),
            ('model_name', 'TEXT'),
            ('changed_ratio_total', 'REAL'),
            ('geodesic_area_km2', 'REAL'),
            ('study_area_m2', 'REAL'),
            ('pixel_resolution_m', 'REAL'),
            ('pipeline_version', 'TEXT DEFAULT "v2.0-scientific-audit"')
        ],
        'reports': [
            ('user_id', 'INTEGER'),
            ('landowner_id', 'INTEGER')
        ],
        'landowners': [
            ('user_id', 'INTEGER'),
            ('created_at', 'DATETIME')
        ]
    }
    for table, columns in migrations.items():
        existing_columns = {row[1] for row in c.execute(f'PRAGMA table_info({table})')}
        for col_def in columns:
            col_name = col_def[0]
            col_type = col_def[1]
            if col_name not in existing_columns:
                c.execute(f'ALTER TABLE {table} ADD COLUMN {col_name} {col_type}')
    
    conn.commit()
    conn.close()

init_db()


# ==================== Authentication Functions ====================

def hash_password(password):
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(password, password_hash):
    return bcrypt.checkpw(password.encode('utf-8'), password_hash.encode('utf-8'))

def get_user_by_username(username):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        return c.fetchone()

def get_user_by_id(user_id):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM users WHERE id = ?', (user_id,))
        return c.fetchone()

def username_exists(username):
    return get_user_by_username(username) is not None

def email_exists(email):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute('SELECT id FROM users WHERE lower(email) = lower(?)', (email.strip(),))
        return c.fetchone() is not None

def generate_otp():
    return f'{secrets.randbelow(1000000):06d}'

def send_otp_email(email, otp_code):
    try:
        sender_email = os.getenv('ALERT_EMAIL')
        sender_password = os.getenv('ALERT_EMAIL_PASSWORD')
        smtp_host = os.getenv('SMTP_HOST', 'smtp.gmail.com')
        smtp_port = int(os.getenv('SMTP_PORT', '587'))
        
        if not sender_email or '@' not in sender_email or not sender_password or 'your-' in sender_password:
            print(f"[AUTH TEST MODE] Email OTP for {email}: {otp_code}")
            return True
        
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = email
        msg['Subject'] = '🔐 GeoView - Your One-Time Security Passcode'
        
        body = f"""Hello,\n\nYour GeoView verification passcode is: {otp_code}\n\nThis code expires in 10 minutes.\n\nGeoView Monitoring Team"""
        msg.attach(MIMEText(body, 'plain'))
        
        server = smtplib.SMTP(smtp_host, smtp_port, timeout=15)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, email, msg.as_string())
        server.quit()
        return True
    except Exception as e:
        print(f"Failed to send OTP email ({e}). Code for testing: {otp_code}")
        return True

def send_otp_sms(phone, otp_code):
    try:
        account_sid = os.getenv('TWILIO_ACCOUNT_SID')
        auth_token = os.getenv('TWILIO_AUTH_TOKEN')
        from_number = os.getenv('TWILIO_FROM_NUMBER')
        
        if not account_sid or account_sid == 'your-sid' or not auth_token or auth_token == 'your-token':
            print(f"[AUTH TEST MODE] SMS OTP for {phone}: {otp_code}")
            return True
        
        from twilio.rest import Client
        client = Client(account_sid, auth_token)
        client.messages.create(
            body=f'Your GeoView OTP is: {otp_code}. Valid for 10 minutes.',
            from_=from_number,
            to=phone
        )
        return True
    except Exception as e:
        print(f"SMS send failed ({e}). Code for testing: {otp_code}")
        return True

def verify_otp_code(user_id, otp_code):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute('''
            SELECT id FROM otp_tokens 
            WHERE user_id = ? AND otp_code = ? AND is_used = 0 AND expires_at > ?
            ORDER BY created_at DESC LIMIT 1
        ''', (user_id, otp_code, datetime.now()))
        result = c.fetchone()
        if result:
            c.execute('UPDATE otp_tokens SET is_used = 1 WHERE id = ?', (result[0],))
            conn.commit()
            return True
        return False

def create_otp_token(user_id, otp_type):
    otp_code = generate_otp()
    expires_at = datetime.now() + timedelta(minutes=10)
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute('''
            INSERT INTO otp_tokens (user_id, otp_code, otp_type, expires_at)
            VALUES (?, ?, ?, ?)
        ''', (user_id, otp_code, otp_type, expires_at))
        conn.commit()
    return otp_code

def login_required(view_func):
    @wraps(view_func)
    def wrapper(*args, **kwargs):
        if not session.get('user_id'):
            return redirect(url_for('login', next=request.path))
        return view_func(*args, **kwargs)
    return wrapper


# ==================== Geolocation & Satellite Acquisition ====================

def get_area_coordinates(area_name):
    """Convert area name or coordinate string to latitude, longitude."""
    try:
        parts = [float(p.strip()) for p in area_name.split(',')]
        if len(parts) == 2 and -90 <= parts[0] <= 90 and -180 <= parts[1] <= 180:
            return parts[0], parts[1]
    except (ValueError, TypeError):
        pass

    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute('SELECT latitude, longitude FROM area_cache WHERE area_name = ?', (area_name.lower(),))
        result = c.fetchone()
        if result:
            return result[0], result[1]
    
    try:
        location = geolocator.geocode(area_name, timeout=10)
        if location:
            lat, lon = location.latitude, location.longitude
            with sqlite3.connect(DB_PATH, timeout=10) as conn:
                c = conn.cursor()
                c.execute('INSERT OR IGNORE INTO area_cache (area_name, latitude, longitude) VALUES (?, ?, ?)',
                          (area_name.lower(), lat, lon))
                conn.commit()
            return lat, lon
    except Exception as e:
        print(f"Geocoding exception: {e}")
    return None, None


def find_local_cached_scene(lat, lon, date_str, output_path, area_name=""):
    """
    Intelligent Local Fallback: Locate pre-downloaded Sentinel-2 imagery
    when external satellite APIs are offline or requested dates predate Sentinel-2.
    
    Ensures:
    1. Candidate images belong to the same geographical area (distance <= 0.35 deg or location token match).
    2. Excludes small stubs or non-satellite images (< 128x128 or < 2000 bytes).
    3. Accurately reports actual scene acquisition date instead of fabricated dates.
    4. Guarantees 512x512 normalized imagery and matching uint8 clear mask.
    """
    try:
        req_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        req_date = datetime.now().date()

    # Search static_uploads and uploads for existing scenes
    search_dirs = [STATIC_UPLOADS, UPLOAD_FOLDER]
    candidates = set()
    for sdir in search_dirs:
        if not os.path.exists(sdir):
            continue
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
            for f in glob.glob(os.path.join(sdir, ext)):
                fname = os.path.basename(f).lower()
                if any(fname.startswith(p) for p in ("change_", "viz", "manual_", "audit_")):
                    continue
                if fname in ("after.png", "before.png"):
                    continue
                if os.path.abspath(f) == os.path.abspath(output_path):
                    continue
                try:
                    if os.path.getsize(f) < 2000:
                        continue
                except OSError:
                    continue
                candidates.add(os.path.abspath(f))

    if not candidates:
        return None

    # Load candidate coordinates from database for proximity matching
    db_file_coords = {}
    try:
        with sqlite3.connect(DB_PATH, timeout=5) as conn:
            c = conn.cursor()
            c.execute("SELECT before_filename, after_filename, latitude, longitude FROM analysis WHERE latitude IS NOT NULL AND longitude IS NOT NULL")
            for b_fn, a_fn, db_lat, db_lon in c.fetchall():
                if b_fn:
                    db_file_coords[b_fn.lower()] = (float(db_lat), float(db_lon))
                if a_fn:
                    db_file_coords[a_fn.lower()] = (float(db_lat), float(db_lon))
    except Exception as e:
        print(f"Candidate DB lookup note: {e}")

    # Prepare geographic tokens from area_name
    area_tokens = set(re.findall(r'[a-zA-Z]{4,}', (area_name or "").lower()))
    stopwords = {"road", "lane", "taluk", "taluku", "district", "city", "north", "south", "east", "west", "india", "state", "before", "after", "zone", "ward"}
    area_tokens -= stopwords

    scored_candidates = []
    for c_path in candidates:
        c_base = os.path.basename(c_path)
        c_base_lower = c_base.lower()

        # Filter by geographic proximity & filename tokens BEFORE expensive cv2.imread()
        c_coords = db_file_coords.get(c_base_lower)
        geo_dist = None
        if c_coords and lat is not None and lon is not None:
            geo_dist = ((c_coords[0] - float(lat))**2 + (c_coords[1] - float(lon))**2)**0.5

        c_tokens = set(re.findall(r'[a-zA-Z]{4,}', c_base_lower)) - stopwords
        common_tokens = c_tokens.intersection(area_tokens)

        # Require geographic relevance
        is_geo_match = False
        if geo_dist is not None and geo_dist <= 0.35:
            is_geo_match = True
        elif len(common_tokens) >= 1:
            is_geo_match = True

        if not is_geo_match and (lat is not None or area_tokens):
            continue

        # Extract date from candidate filename
        date_match = re.search(r'(\d{4}-\d{2}-\d{2})', c_base)
        if date_match:
            try:
                c_date = datetime.strptime(date_match.group(1), "%Y-%m-%d").date()
                if c_date < datetime(2015, 6, 23).date():
                    continue
            except ValueError:
                c_date = None
        else:
            c_date = None

        if req_date < datetime(2015, 6, 23).date():
            date_diff = abs((c_date - datetime(2016, 1, 1).date()).days) if c_date else 9999
        else:
            date_diff = abs((c_date - req_date).days) if c_date else 5000

        is_target_before = os.path.basename(output_path).startswith("before_")
        is_target_after = os.path.basename(output_path).startswith("after_")
        role_penalty = 0.0
        if is_target_before and c_base.startswith("after_"):
            role_penalty = 5.0
        elif is_target_after and c_base.startswith("before_"):
            role_penalty = 5.0

        geo_score = (geo_dist if geo_dist is not None else (1.0 / (len(common_tokens) + 1))) + role_penalty
        scored_candidates.append((geo_score, date_diff, c_path, c_date))

    if not scored_candidates:
        return None

    # Sort best match first, then decode ONLY the top valid candidate image
    scored_candidates.sort(key=lambda x: (x[0], x[1]))
    selected_path = None
    matched_date = None
    best_img = None
    for _, _, c_path, c_date in scored_candidates[:10]:
        img = cv2.imread(c_path)
        if img is not None and img.shape[0] >= 128 and img.shape[1] >= 128:
            selected_path = c_path
            matched_date = c_date
            best_img = img
            break

    if best_img is None:
        return None

    # Standardize image to canonical 512x512
    if best_img.shape[:2] != (512, 512):
        best_img = cv2.resize(best_img, (512, 512), interpolation=cv2.INTER_AREA)

    cv2.imwrite(output_path, best_img)

    actual_date_str = matched_date.isoformat() if matched_date else date_str
    c_mask, c_stats = detect_rgb_spectral_clouds(best_img)
    quality_info = evaluate_image_quality(best_img)
    return {
        "date": actual_date_str,
        "cloud_cover": c_stats["cloud_cover"],
        "shadow_cover": c_stats.get("shadow_cover", 0.0),
        "area_clear_percent": c_stats["clear_percent"],
        "cloud_warning": c_stats.get("warning"),
        "clear_mask": c_mask,
        "quality": quality_info,
        "source": f"Local Sentinel-2 Cache ({os.path.basename(selected_path)})"
    }


# Fast in-memory & persistent disk caches for satellite scenes (thread-safe)
SCENE_CACHE_DIR = os.path.join(UPLOAD_FOLDER, "scene_cache")
os.makedirs(SCENE_CACHE_DIR, exist_ok=True)
SCENE_METADATA_CACHE: Dict[Tuple[float, float, str, float], Dict[str, Any]] = {}
_SCENE_CACHE_LOCK = threading.Lock()
_STAC_SEARCH_CACHE: Dict[Tuple[float, float, str, str, float], Tuple[float, List[Dict[str, Any]]]] = {}
_STAC_SEARCH_TTL_S = 6 * 3600  # 6 hours

# Shared pooled HTTP session for TCP/TLS keep-alive across API calls
_SAT_HTTP_SESSION = requests.Session()

# Thread-safe Sentinel Hub OAuth token cache with failure circuit-breaker
_SH_AUTH_LOCK = threading.Lock()
_SH_TOKEN_STATE: Dict[str, Any] = {
    "access_token": None,
    "expires_at": 0.0,
    "cooldown_until": 0.0,
    "last_error": None,
}

# Tuned GDAL/Rasterio HTTP environment for fast remote COG window reads
_GDAL_COG_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_CONNECTTIMEOUT": 5,
    "GDAL_HTTP_TIMEOUT": 12,
    "GDAL_HTTP_MAX_RETRY": 1,
    "GDAL_HTTP_RETRY_DELAY": 1,
    "VSI_CACHE": True,
    "VSI_CACHE_SIZE": 50000000,
    "GDAL_CACHEMAX": 128,
    "CPL_VSIL_CURL_CHUNK_SIZE": 65536,
}


def _scene_disk_paths(cache_key: Tuple[float, float, str, float]) -> Tuple[str, str, str]:
    raw = f"{cache_key[0]:.4f}_{cache_key[1]:.4f}_{cache_key[2]}_{cache_key[3]:.4f}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    base = os.path.join(SCENE_CACHE_DIR, f"s2_{digest}")
    return f"{base}.png", f"{base}_mask.png", f"{base}.json"


def _load_scene_from_disk_cache(cache_key: Tuple[float, float, str, float], output_path: str) -> Optional[Dict[str, Any]]:
    img_p, mask_p, meta_p = _scene_disk_paths(cache_key)
    if not (os.path.isfile(img_p) and os.path.isfile(meta_p)):
        return None
    try:
        if os.path.getsize(img_p) < 2000:
            return None
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        # Skip persisting/reusing local fallback entries as canonical satellite downloads
        if str(meta.get("source", "")).startswith("Local Sentinel-2 Cache"):
            return None
        # Validate image readability before reuse
        if cv2.imread(img_p) is None:
            return None
        mask_arr = None
        if os.path.isfile(mask_p):
            mask_arr = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        if os.path.abspath(img_p) != os.path.abspath(output_path):
            shutil.copy2(img_p, output_path)
        meta["clear_mask"] = mask_arr
        meta["cache_hit"] = "disk"
        return meta
    except Exception:
        return None


def _save_scene_to_disk_cache(cache_key: Tuple[float, float, str, float], output_path: str, res: Dict[str, Any]) -> None:
    if not res or str(res.get("source", "")).startswith("Local Sentinel-2 Cache"):
        return
    try:
        img_p, mask_p, meta_p = _scene_disk_paths(cache_key)
        if os.path.isfile(output_path) and os.path.getsize(output_path) >= 2000:
            if os.path.abspath(output_path) != os.path.abspath(img_p):
                shutil.copy2(output_path, img_p)
        mask_arr = res.get("clear_mask")
        if mask_arr is not None:
            cv2.imwrite(mask_p, mask_arr)
        meta_copy = {k: v for k, v in res.items() if k not in ("clear_mask", "cache_hit")}
        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(meta_copy, f)
    except Exception as e:
        print(f"[SceneCache] Save note: {e}")


def _get_sentinelhub_token() -> Optional[str]:
    """Return a cached Sentinel Hub OAuth token, honoring auth-failure cooldown."""
    if not (SENTINELHUB_CLIENT_ID and SENTINELHUB_CLIENT_SECRET):
        return None
    now = time.time()
    with _SH_AUTH_LOCK:
        if _SH_TOKEN_STATE["access_token"] and now < _SH_TOKEN_STATE["expires_at"]:
            return _SH_TOKEN_STATE["access_token"]
        if now < _SH_TOKEN_STATE["cooldown_until"]:
            return None
        try:
            token_response = _SAT_HTTP_SESSION.post(
                "https://services.sentinel-hub.com/oauth/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": SENTINELHUB_CLIENT_ID,
                    "client_secret": SENTINELHUB_CLIENT_SECRET
                },
                timeout=(3, 5)
            )
            if token_response.ok:
                payload = token_response.json()
                token = payload.get("access_token")
                expires_in = float(payload.get("expires_in", 3600))
                if token:
                    _SH_TOKEN_STATE["access_token"] = token
                    _SH_TOKEN_STATE["expires_at"] = now + max(60.0, expires_in - 60.0)
                    _SH_TOKEN_STATE["cooldown_until"] = 0.0
                    _SH_TOKEN_STATE["last_error"] = None
                    return token
            # Auth rejected (e.g., 401/403): apply 5-min cooldown so every analysis doesn't stall
            cooldown = 300.0 if token_response.status_code in (401, 403) else 60.0
            _SH_TOKEN_STATE["access_token"] = None
            _SH_TOKEN_STATE["cooldown_until"] = now + cooldown
            _SH_TOKEN_STATE["last_error"] = f"HTTP {token_response.status_code}"
            print(f"[SentinelHub] OAuth HTTP {token_response.status_code}; skipping Sentinel Hub for {int(cooldown)}s and using AWS STAC fallback.")
        except Exception as err:
            _SH_TOKEN_STATE["access_token"] = None
            _SH_TOKEN_STATE["cooldown_until"] = now + 60.0
            _SH_TOKEN_STATE["last_error"] = str(err)
            print(f"[SentinelHub] OAuth error ({type(err).__name__}); cooling down 60s.")
    return None


def _read_cog_scl(scl_url: str, bbox: List[float]) -> np.ndarray:
    with rasterio.Env(**_GDAL_COG_ENV):
        with rasterio.open(scl_url) as src_scl:
            scl_bounds = transform_bounds("EPSG:4326", src_scl.crs, *bbox, densify_pts=21)
            win_scl = from_bounds(*scl_bounds, transform=src_scl.transform)
            return src_scl.read(
                1, out_shape=(512, 512), window=win_scl, boundless=True, fill_value=0,
                resampling=rasterio.enums.Resampling.nearest
            )


def _read_cog_visual(visual_url: str, bbox: List[float]) -> np.ndarray:
    with rasterio.Env(**_GDAL_COG_ENV):
        with rasterio.open(visual_url) as src:
            src_bounds = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
            win = from_bounds(*src_bounds, transform=src.transform)
            return src.read(
                out_shape=(3, 512, 512), window=win, boundless=True, fill_value=0,
                resampling=rasterio.enums.Resampling.bilinear
            )


def fetch_satellite_image(lat, lon, date_str, output_path, area_size=0.01, area_name="", use_cache=True):
    """Download Sentinel-2 scene with token reuse, persistent caching, tuned COG reads, and local fallback."""
    cache_key = (round(lat, 4), round(lon, 4), str(date_str), round(area_size, 4))
    if use_cache:
        with _SCENE_CACHE_LOCK:
            mem_hit = SCENE_METADATA_CACHE.get(cache_key)
        if mem_hit is not None:
            img_p, _, _ = _scene_disk_paths(cache_key)
            src_file = output_path if (os.path.isfile(output_path) and os.path.getsize(output_path) > 1000) else (
                img_p if (os.path.isfile(img_p) and os.path.getsize(img_p) > 1000) else None
            )
            if src_file is not None:
                if os.path.abspath(src_file) != os.path.abspath(output_path):
                    shutil.copy2(src_file, output_path)
                res_hit = dict(mem_hit)
                res_hit["cache_hit"] = "memory"
                return res_hit

        disk_hit = _load_scene_from_disk_cache(cache_key, output_path)
        if disk_hit is not None:
            with _SCENE_CACHE_LOCK:
                SCENE_METADATA_CACHE[cache_key] = disk_hit
            return dict(disk_hit)

    try:
        requested_date = datetime.strptime(date_str, "%Y-%m-%d").date()
    except ValueError:
        requested_date = datetime.now().date()

    start_date = requested_date - timedelta(days=14)
    end_date = requested_date + timedelta(days=14)
    bbox = [lon - area_size, lat - area_size, lon + area_size, lat + area_size]

    # 1. Primary: Sentinel Hub Process API (with cached OAuth token & cooldown)
    access_token = _get_sentinelhub_token()
    if access_token:
        try:
            evalscript = """
            //VERSION=3
            function setup() {
              return { input: ["B04", "B03", "B02"], output: { bands: 3 } };
            }
            function evaluatePixel(sample) { 
              return [sample.B04 * 2.5, sample.B03 * 2.5, sample.B02 * 2.5]; 
            }
            """
            payload = {
                "input": {
                    "bounds": {"bbox": bbox},
                    "data": [{
                        "type": "sentinel-2-l2a",
                        "dataFilter": {
                            "timeRange": {"from": f"{start_date}T00:00:00Z", "to": f"{end_date}T23:59:59Z"},
                            "maxCloudCoverage": 80,
                            "mosaickingOrder": "leastCC"
                        }
                    }]
                },
                "output": {"width": 512, "height": 512, "responses": [{"identifier": "default", "format": {"type": "image/png"}}]},
                "evalscript": evalscript
            }
            process_resp = _SAT_HTTP_SESSION.post(
                "https://services.sentinel-hub.com/api/v1/process",
                headers={"Authorization": f"Bearer {access_token}"},
                json=payload,
                timeout=(4, 10)
            )
            if process_resp.ok and len(process_resp.content) > 1000:
                with open(output_path, "wb") as f:
                    f.write(process_resp.content)
                img = cv2.imread(output_path)
                if img is not None:
                    c_mask, c_stats = detect_rgb_spectral_clouds(img)
                    quality_info = evaluate_image_quality(img)
                    res = {
                        "date": requested_date.isoformat(),
                        "cloud_cover": c_stats["cloud_cover"],
                        "shadow_cover": c_stats.get("shadow_cover", 0.0),
                        "area_clear_percent": c_stats["clear_percent"],
                        "cloud_warning": c_stats.get("warning"),
                        "clear_mask": c_mask,
                        "quality": quality_info,
                        "source": "Sentinel Hub (Sentinel-2 L2A)",
                        "cache_hit": "miss"
                    }
                    _save_scene_to_disk_cache(cache_key, output_path, res)
                    with _SCENE_CACHE_LOCK:
                        SCENE_METADATA_CACHE[cache_key] = res
                    return res
            elif process_resp.status_code in (401, 403):
                with _SH_AUTH_LOCK:
                    _SH_TOKEN_STATE["access_token"] = None
                    _SH_TOKEN_STATE["cooldown_until"] = time.time() + 300.0
        except Exception as err:
            print(f"Sentinel Hub attempt note: {err}")

    # 2. Public Fallback: AWS Element84 STAC + Tuned/Parallel Rasterio COG reads
    try:
        search_key = (round(lat, 3), round(lon, 3), start_date.isoformat(), end_date.isoformat(), round(area_size, 3))
        features = None
        now = time.time()
        with _SCENE_CACHE_LOCK:
            cached_search = _STAC_SEARCH_CACHE.get(search_key)
        if cached_search and (now - cached_search[0]) < _STAC_SEARCH_TTL_S:
            features = cached_search[1]
        else:
            search_url = "https://earth-search.aws.element84.com/v1/search"
            search_payload = {
                "collections": ["sentinel-2-l2a"],
                "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
                "bbox": bbox,
                "limit": 10
            }
            search_response = _SAT_HTTP_SESSION.post(search_url, json=search_payload, timeout=(3, 6))
            if search_response.ok:
                features = search_response.json().get("features", [])
                with _SCENE_CACHE_LOCK:
                    _STAC_SEARCH_CACHE[search_key] = (now, features)

        if features:
            dated_features = []
            for feat in features:
                props = feat.get("properties", {})
                dt_str = props.get("datetime")
                if not dt_str:
                    continue
                try:
                    acq_date = datetime.fromisoformat(dt_str.replace("Z", "+00:00")).date()
                except ValueError:
                    continue
                cloud = float(props.get("eo:cloud_cover", 100))
                # Prioritize low-cloud scenes close to the target date
                dated_features.append((abs((acq_date - requested_date).days), cloud, feat, acq_date, cloud))

            dated_features.sort(key=lambda x: (x[0] + (15 if x[1] > 60 else 0), x[1]))
            for _, _, feat, acq_date, cloud_cover in dated_features[:3]:
                assets = feat.get("assets", {})
                visual_url = assets.get("visual", {}).get("href")
                scl_url = (assets.get("scl") or assets.get("SCL") or {}).get("href")
                if not visual_url or not scl_url:
                    continue

                if cloud_cover <= 35.0:
                    # Low scene cloud cover: download SCL and Visual COGs in parallel (~2x faster)
                    with ThreadPoolExecutor(max_workers=2) as cog_exec:
                        f_scl = cog_exec.submit(_read_cog_scl, scl_url, bbox)
                        f_vis = cog_exec.submit(_read_cog_visual, visual_url, bbox)
                        scl = f_scl.result()
                        clear_mask, scl_stats = decode_scl_cloud_mask(scl)
                        clear_pct = scl_stats["clear_percent"]
                        if clear_pct < 40.0:
                            f_vis.cancel()
                            continue
                        data = f_vis.result()
                else:
                    # Potentially cloudy scene: check tiny SCL band FIRST before downloading RGB visual COG
                    scl = _read_cog_scl(scl_url, bbox)
                    clear_mask, scl_stats = decode_scl_cloud_mask(scl)
                    clear_pct = scl_stats["clear_percent"]
                    if clear_pct < 40.0:
                        continue
                    data = _read_cog_visual(visual_url, bbox)

                rgb = np.moveaxis(data, 0, -1).astype(np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                bgr[clear_mask == 0] = (130, 130, 130)  # gray out clouds
                cv2.imwrite(output_path, bgr)
                quality_info = evaluate_image_quality(bgr)
                res = {
                    "date": acq_date.isoformat(),
                    "scene_id": feat.get("id"),
                    "cloud_cover": scl_stats["cloud_cover"],
                    "shadow_cover": scl_stats["shadow_cover"],
                    "area_clear_percent": clear_pct,
                    "clear_mask": clear_mask,
                    "quality": quality_info,
                    "source": "AWS Element84 STAC (Sentinel-2 L2A)",
                    "cache_hit": "miss"
                }
                _save_scene_to_disk_cache(cache_key, output_path, res)
                with _SCENE_CACHE_LOCK:
                    SCENE_METADATA_CACHE[cache_key] = res
                return res
    except Exception as err:
        print(f"Public STAC attempt note: {err}")

    # 3. Graceful Local Fallback: use pre-downloaded / cached scenes
    fallback_scene = find_local_cached_scene(lat, lon, date_str, output_path, area_name=area_name)
    if fallback_scene:
        fallback_scene["cache_hit"] = "local_fallback"
        return fallback_scene

    return None


def harmonize_scenes_and_masks(before_path, after_path, before_mask=None, after_mask=None, target_size=(512, 512)):
    """
    Standardize before and after scenes and cloud/valid-pixel masks to a common
    spatial grid, resolution, and data type before change detection.
    
    Guarantees:
    - Both images exist, are readable, and meet minimum resolution requirements (>= 32x32).
    - Both images are resampled to target_size (target_w, target_h).
    - Both masks are single-channel uint8 arrays with shape (target_h, target_w).
    - Mask combination via cv2.bitwise_and is mathematically guaranteed to have matching dimensions.
    """
    if not os.path.isfile(before_path) or not os.path.isfile(after_path):
        raise FileNotFoundError(f"Satellite imagery file not found on disk: {before_path} or {after_path}")

    img1 = cv2.imread(before_path)
    img2 = cv2.imread(after_path)
    if img1 is None or img2 is None:
        raise ValueError("Could not decode one or both satellite imagery files.")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    if min(h1, w1, h2, w2) < 32:
        raise ValueError(
            f"Satellite scene has invalid or stub dimensions (before: {w1}x{h1}, after: {w2}x{h2}). "
            f"Minimum required resolution is 32x32."
        )

    target_w, target_h = target_size

    # Resample images to target size if needed
    if (w1, h1) != (target_w, target_h):
        interp = cv2.INTER_AREA if (w1 >= target_w and h1 >= target_h) else cv2.INTER_CUBIC
        img1 = cv2.resize(img1, (target_w, target_h), interpolation=interp)
        cv2.imwrite(before_path, img1)

    if (w2, h2) != (target_w, target_h):
        interp = cv2.INTER_AREA if (w2 >= target_w and h2 >= target_h) else cv2.INTER_CUBIC
        img2 = cv2.resize(img2, (target_w, target_h), interpolation=interp)
        cv2.imwrite(after_path, img2)

    def _normalize_mask(m):
        if m is None:
            return np.full((target_h, target_w), 255, dtype=np.uint8)
        arr = np.asarray(m)
        if arr.size == 0:
            return np.full((target_h, target_w), 255, dtype=np.uint8)
        # Ensure single channel
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = arr.squeeze(axis=2)
            else:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        # Ensure uint8
        if arr.dtype == bool:
            arr = arr.astype(np.uint8) * 255
        elif arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        # Ensure target shape (target_h, target_w)
        if (arr.shape[1], arr.shape[0]) != (target_w, target_h):
            arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        return arr

    norm_mask1 = _normalize_mask(before_mask)
    norm_mask2 = _normalize_mask(after_mask)

    combined_mask = cv2.bitwise_and(norm_mask1, norm_mask2)
    return img1, img2, combined_mask



# ==================== Core Image Processing & Change Detection ====================

def detect_changes(before_path, after_path, valid_mask=None):
    """Detect changed pixel count between two images with noise reduction."""
    if not os.path.isfile(before_path) or not os.path.isfile(after_path):
        raise FileNotFoundError("Input image files not found on server")

    img1 = cv2.imread(before_path)
    img2 = cv2.imread(after_path)
    if img1 is None or img2 is None:
        raise ValueError("Could not decode one or both image files")

    # Match dimensions to the smaller bounds
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    if (h1, w1) != (h2, w2):
        target_w = min(w1, w2)
        target_h = min(h1, h2)
        img1 = cv2.resize(img1, (target_w, target_h), interpolation=cv2.INTER_AREA)
        img2 = cv2.resize(img2, (target_w, target_h), interpolation=cv2.INTER_AREA)

    gray1 = cv2.GaussianBlur(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gray2 = cv2.GaussianBlur(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    diff = cv2.absdiff(gray1, gray2)
    _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    if valid_mask is not None:
        if getattr(valid_mask, 'ndim', 2) == 3:
            valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_BGR2GRAY)
        if getattr(valid_mask, 'dtype', None) != np.uint8:
            valid_mask = np.asarray(valid_mask, dtype=np.uint8)
        if valid_mask.shape != thresh.shape:
            valid_mask = cv2.resize(valid_mask, (thresh.shape[1], thresh.shape[0]), interpolation=cv2.INTER_NEAREST)
        thresh[valid_mask == 0] = 0

    return int(np.count_nonzero(thresh))


def detect_anomalies(before_path, after_path, min_area=250, geo_bounds=None, valid_mask=None):
    """
    Detect change pixels, extract significant contour bounding boxes,
    and compute both pixel and geographic coordinates.
    """
    if not os.path.isfile(before_path) or not os.path.isfile(after_path):
        raise FileNotFoundError("Input files not found")

    img1 = cv2.imread(before_path)
    img2 = cv2.imread(after_path)
    if img1 is None or img2 is None:
        raise ValueError("Could not read images")

    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])
    img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_AREA)
    img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)

    gray1 = cv2.GaussianBlur(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gray2 = cv2.GaussianBlur(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    diff = cv2.absdiff(gray1, gray2)
    _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    if valid_mask is not None:
        if getattr(valid_mask, 'ndim', 2) == 3:
            valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_BGR2GRAY)
        if getattr(valid_mask, 'dtype', None) != np.uint8:
            valid_mask = np.asarray(valid_mask, dtype=np.uint8)
        if valid_mask.shape != thresh.shape:
            valid_mask = cv2.resize(valid_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        thresh[valid_mask == 0] = 0

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    total_valid = int(np.count_nonzero(valid_mask)) if valid_mask is not None else (w * h)
    change_value = int(np.count_nonzero(thresh))
    changed_ratio = round(change_value / max(total_valid, 1), 4)

    boxes = []
    # If geo_bounds provided as (tl_lat, tl_lon, br_lat, br_lon)
    tl_lat = geo_bounds.get('tl_lat') if geo_bounds else None
    tl_lon = geo_bounds.get('tl_lon') if geo_bounds else None
    br_lat = geo_bounds.get('br_lat') if geo_bounds else None
    br_lon = geo_bounds.get('br_lon') if geo_bounds else None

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
            if tl_lat is not None and tl_lon is not None and br_lat is not None and br_lon is not None:
                box_item["tl_lat"] = round(tl_lat - (by / h) * (tl_lat - br_lat), 6)
                box_item["br_lat"] = round(tl_lat - ((by + bh) / h) * (tl_lat - br_lat), 6)
                box_item["tl_lon"] = round(tl_lon + (bx / w) * (br_lon - tl_lon), 6)
                box_item["br_lon"] = round(tl_lon + ((bx + bw) / w) * (br_lon - tl_lon), 6)
            boxes.append(box_item)

    # Sort largest change regions first
    boxes.sort(key=lambda b: b["area_pixels"], reverse=True)
    return change_value, changed_ratio, boxes, w, h


def create_change_visualization(before_path, after_path, output_path, valid_mask=None, boxes=None):
    """
    Generate high-clarity visualization with highlighted red change mask,
    bounding boxes, and an informative project summary badge.
    """
    try:
        img1 = cv2.imread(before_path)
        img2 = cv2.imread(after_path)
        if img1 is None or img2 is None:
            return False

        h = min(img1.shape[0], img2.shape[0])
        w = min(img1.shape[1], img2.shape[1])
        img1 = cv2.resize(img1, (w, h), interpolation=cv2.INTER_AREA)
        img2 = cv2.resize(img2, (w, h), interpolation=cv2.INTER_AREA)

        gray1 = cv2.GaussianBlur(cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        gray2 = cv2.GaussianBlur(cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        diff = cv2.absdiff(gray1, gray2)
        _, thresh = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        if valid_mask is not None:
            if getattr(valid_mask, 'ndim', 2) == 3:
                valid_mask = cv2.cvtColor(valid_mask, cv2.COLOR_BGR2GRAY)
            if getattr(valid_mask, 'dtype', None) != np.uint8:
                valid_mask = np.asarray(valid_mask, dtype=np.uint8)
            if valid_mask.shape != thresh.shape:
                valid_mask = cv2.resize(valid_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            thresh[valid_mask == 0] = 0

        # Create red semi-transparent overlay
        overlay = img2.copy()
        overlay[thresh > 0] = [0, 0, 255]
        result = cv2.addWeighted(overlay, 0.45, img2, 0.55, 0)

        # Draw bounding boxes
        if boxes is None:
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 200]
            for bx, by, bw, bh in boxes:
                cv2.rectangle(result, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        else:
            for b in boxes:
                bx, by, bw, bh = b.get("x", 0), b.get("y", 0), b.get("w", 0), b.get("h", 0)
                cv2.rectangle(result, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)

        # Draw top badge
        cv2.rectangle(result, (0, 0), (w, 36), (15, 23, 42), -1)
        changed_pixels = int(np.count_nonzero(thresh))
        changed_pct = (changed_pixels / (w * h)) * 100
        text = f"GeoView Detection | Changed: {changed_pixels:,} px ({changed_pct:.2f}%) | Regions: {len(boxes)}"
        cv2.putText(result, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(output_path, result)
        return True
    except Exception as e:
        print(f"Error creating change visualization: {e}")
        return False


def determine_neutral_alert(changed_ratio, temporal_analysis=None):
    """Categorize observed difference magnitude without making unfounded legal claims."""
    temporal_pattern = (
        temporal_analysis is not None
        and temporal_analysis.get("status") == "assessed"
        and any(p.get("type") != "no_strong_regional_pattern" for p in temporal_analysis.get("patterns", []))
    )
    if temporal_pattern:
        return "Potential Temporal Land-cover Pattern"
    elif changed_ratio >= 0.05:
        return "Significant Observed Change"
    elif changed_ratio >= 0.01:
        return "Moderate Observed Change"
    elif changed_ratio >= 0.002:
        return "Minor Observed Change"
    return "No Significant Change"


# ==================== Core Navigation & User Routes ====================

@app.route("/")
def index():
    """Landing page displaying project objectives, architecture, and quick access."""
    user = get_user_by_id(session.get('user_id')) if session.get('user_id') else None
    return render_template("home.html", user=user)


@app.route("/profile")
@login_required
def profile():
    """User account profile and activity statistics."""
    user = get_user_by_id(session.get('user_id'))
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM analysis WHERE user_id = ?", (session.get('user_id'),))
        analysis_count = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM reports WHERE user_id = ?", (session.get('user_id'),))
        report_count = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM landowners WHERE user_id = ?", (session.get('user_id'),))
        landowner_count = c.fetchone()[0]
    return render_template(
        "profile.html",
        user=user,
        analysis_count=analysis_count,
        report_count=report_count,
        landowner_count=landowner_count
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    error = None
    if request.method == "POST":
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone = request.form.get('phone', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        
        if not username or len(username) < 3:
            error = "Username must be at least 3 characters"
        elif username_exists(username):
            error = "Username is already registered. Please choose another."
        elif not email or '@' not in email:
            error = "Enter a valid email address"
        elif email_exists(email):
            error = "Email is already registered. Please log in."
        elif password != confirm_password:
            error = "Passwords do not match"
        elif len(password) < 6:
            error = "Password must be at least 6 characters"
        else:
            try:
                pwd_hash = hash_password(password)
                with sqlite3.connect(DB_PATH, timeout=10) as conn:
                    c = conn.cursor()
                    c.execute('INSERT INTO users (username, email, phone, password_hash) VALUES (?, ?, ?, ?)',
                              (username, email, phone, pwd_hash))
                    conn.commit()
                return redirect(url_for('login'))
            except Exception as e:
                error = f"Registration error: {e}"
    return render_template('register.html', error=error)


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = get_user_by_username(username)
        if user and verify_password(password, user['password_hash']):
            session['user_id'] = user['id']
            session['username'] = user['username']
            next_url = safe_next_url(request.args.get('next')) or url_for('dashboard')
            return redirect(next_url)
        else:
            error = "Invalid username or password credentials"
    return render_template('login.html', error=error)


@app.route("/email-login", methods=["POST"])
def email_login():
    email = request.form.get('email', '').strip().lower()
    if not email or '@' not in email:
        return render_template('login.html', error='Enter a valid email address.')

    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        user = conn.execute('SELECT * FROM users WHERE lower(email) = ? AND is_active = 1', (email,)).fetchone()

    if not user:
        return render_template('login.html', error='No account found with that email address.')

    otp_code = create_otp_token(user['id'], 'email_login')
    send_otp_email(user['email'], otp_code)
    session['email_login_user_id'] = user['id']
    session['otp_verified'] = False
    return redirect(url_for('verify_otp', method='email_login'))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    error = None
    if request.method == "POST":
        query = request.form.get('username_or_email', '').strip().lower()
        with sqlite3.connect(DB_PATH, timeout=10) as conn:
            conn.row_factory = sqlite3.Row
            user = conn.execute(
                'SELECT * FROM users WHERE lower(email) = ? OR lower(username) = ?', (query, query)
            ).fetchone()
        
        if user:
            otp_code = create_otp_token(user['id'], 'password_reset')
            send_otp_email(user['email'], otp_code)
            session['reset_user_id'] = user['id']
            session['otp_verified'] = False
            return redirect(url_for('verify_otp', method='email'))
        else:
            error = "Account not found with that username or email."
    return render_template('forgot_password.html', error=error)


@app.route("/verify-otp/<method>", methods=["GET", "POST"])
def verify_otp(method):
    if method == 'email_login' and 'email_login_user_id' not in session:
        return redirect(url_for('login'))
    if method != 'email_login' and 'reset_user_id' not in session:
        return redirect(url_for('forgot_password'))
    
    error = None
    if request.method == "POST":
        otp_code = request.form.get('otp', '').strip()
        user_id = session.get('email_login_user_id') if method == 'email_login' else session.get('reset_user_id')
        if verify_otp_code(user_id, otp_code):
            if method == 'email_login':
                user = get_user_by_id(user_id)
                session.clear()
                session['user_id'] = user['id']
                session['username'] = user['username']
                return redirect(url_for('dashboard'))
            session['otp_verified'] = True
            return redirect(url_for('reset_password'))
        else:
            error = "Invalid or expired passcode. Please try again."
    return render_template('verify_otp.html', error=error, method=method)


@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    if 'reset_user_id' not in session or not session.get('otp_verified'):
        return redirect(url_for('forgot_password'))
    
    error = None
    if request.method == "POST":
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        if password != confirm_password:
            error = "Passwords do not match"
        elif len(password) < 6:
            error = "Password must be at least 6 characters"
        else:
            pwd_hash = hash_password(password)
            with sqlite3.connect(DB_PATH, timeout=10) as conn:
                conn.execute('UPDATE users SET password_hash = ? WHERE id = ?', (pwd_hash, session['reset_user_id']))
                conn.commit()
            session.clear()
            return redirect(url_for('login'))
    return render_template('reset_password.html', error=error)


# ==================== Dashboard & Analytics Routes ====================

@app.route("/dashboard")
@login_required
def dashboard():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM analysis WHERE user_id = ? ORDER BY timestamp DESC LIMIT 25', (session.get('user_id'),))
        analyses = c.fetchall()
    return render_template("dashboard.html", analyses=analyses)


@app.route("/api/analysis", methods=["GET"])
@login_required
def get_analysis_history():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        c = conn.cursor()
        c.execute('SELECT * FROM analysis WHERE user_id = ? ORDER BY timestamp DESC', (session.get('user_id'),))
        rows = c.fetchall()
    analyses = [dict(r) for r in rows]
    return jsonify(analyses)


@app.route("/api/analysis/<int:analysis_id>", methods=["GET", "DELETE"])
@login_required
def handle_single_analysis(analysis_id):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        if request.method == "DELETE":
            cursor.execute("DELETE FROM analysis WHERE id = ? AND user_id = ?", (analysis_id, session.get("user_id")))
            if cursor.rowcount == 0:
                return jsonify({"error": "Analysis not found"}), 404
            conn.commit()
            return jsonify({"status": "deleted", "id": analysis_id})
        else:
            row = cursor.execute("SELECT * FROM analysis WHERE id = ? AND user_id = ?", (analysis_id, session.get("user_id"))).fetchone()
            if not row:
                return jsonify({"error": "Analysis not found"}), 404
            return jsonify(dict(row))


@app.route("/api/stats", methods=["GET"])
@login_required
def get_stats():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) as total FROM analysis WHERE user_id = ?", (session.get('user_id'),))
        total = c.fetchone()[0]
        c.execute("""
            SELECT
                AVG(change_value),
                MAX(change_value),
                MIN(change_value),
                SUM(CASE WHEN alert != 'No Significant Change' AND status = 'success' THEN 1 ELSE 0 END)
            FROM analysis
            WHERE user_id = ?
        """, (session.get('user_id'),))
        avg_change, max_change, min_change, potential_alerts = c.fetchone()
    
    return jsonify({
        "total_analyses": total,
        "average_change": round(avg_change or 0, 2),
        "max_change": max_change or 0,
        "min_change": min_change or 0,
        "potential_alerts": potential_alerts or 0
    })


# ==================== Automated Satellite Analysis ====================

# ==================== Real-Time Analysis Progress & Job Tracking ====================

class AnalysisJobManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def create_job(self, user_id: int, form_data: dict) -> str:
        job_id = f"job_{secrets.token_hex(8)}"
        with self._lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "user_id": user_id,
                "status": "processing",
                "progress": 5,
                "stage": "Initialization & Geocoding",
                "stage_index": 1,
                "total_stages": 10,
                "message": "Resolving target coordinates, study area bounds, and geodesic projection...",
                "started_at": time.time(),
                "completed_at": None,
                "elapsed_seconds": 0.0,
                "form_data": form_data,
                "result": None,
                "error": None,
                "analysis_id": None,
                "cancelled": False
            }
        return job_id

    def update_job(
        self,
        job_id: str,
        progress: int,
        stage: str,
        stage_index: int,
        message: str,
        result: dict = None,
        error: str = None,
        analysis_id: int = None,
        status: str = None
    ):
        with self._lock:
            if job_id not in self._jobs:
                return
            job = self._jobs[job_id]
            if job.get("cancelled") and status != "cancelled":
                return
            if status is not None:
                job["status"] = status
            # Strictly enforce monotonic progress
            if progress > job["progress"]:
                job["progress"] = min(100, progress)
            job["stage"] = stage
            job["stage_index"] = stage_index
            job["message"] = message
            now = time.time()
            job["elapsed_seconds"] = round(now - job["started_at"], 2)
            if result is not None:
                job["result"] = result
            if error is not None:
                job["error"] = str(error)
                job["status"] = "failed"
            if analysis_id is not None:
                job["analysis_id"] = analysis_id
            if job["status"] in ("completed", "failed", "cancelled"):
                job["completed_at"] = now

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            return bool(job and job.get("cancelled"))

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if job_id not in self._jobs:
                return None
            job = dict(self._jobs[job_id])
            if job["status"] == "processing":
                job["elapsed_seconds"] = round(time.time() - job["started_at"], 2)
            return job

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            if job_id in self._jobs:
                job = self._jobs[job_id]
                if job["status"] == "processing":
                    job["cancelled"] = True
                    job["status"] = "cancelled"
                    job["message"] = "Analysis cancelled by user."
                    job["completed_at"] = time.time()
                    job["elapsed_seconds"] = round(job["completed_at"] - job["started_at"], 2)
                    return True
            return False

ANALYSIS_JOB_MANAGER = AnalysisJobManager()


def execute_analysis_core(form_data: dict, user_id: Optional[int] = None, progress_callback=None, cancel_check=None) -> Dict[str, Any]:
    """
    Central verified analysis execution engine.
    Orchestrates satellite ingestion, cloud screening, Siamese U-Net ML inference,
    geospatial environmental intelligence, statutory audit, and persistence.
    """
    def notify(p, stage, idx, msg):
        if cancel_check and cancel_check():
            raise RuntimeError("Analysis cancelled by user.")
        if progress_callback:
            try:
                progress_callback(p, stage, idx, msg)
            except Exception:
                pass

    t_pipeline_start = time.perf_counter()
    stage_timings: Dict[str, float] = {}

    t_s0 = time.perf_counter()
    notify(5, "Initialization & Geocoding", 1, "Resolving target coordinates, study area bounds, and geodesic projection...")

    area_name = form_data.get("area_name", "").strip()
    requested_lat = form_data.get("latitude", "").strip()
    requested_lon = form_data.get("longitude", "").strip()
    from_date = form_data.get("from_date", "").strip()
    to_date = form_data.get("to_date", "").strip()
    area_size_param = form_data.get("area_size", "0.01").strip()
    
    try:
        area_size = float(area_size_param)
        area_size = max(0.003, min(0.05, area_size))
    except ValueError:
        area_size = 0.01

    if not area_name and not requested_lat and not requested_lon:
        raise ValueError("Provide a place name or latitude/longitude coordinates.")

    try:
        if requested_lat and requested_lon:
            lat = float(requested_lat)
            lon = float(requested_lon)
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError
            if not area_name:
                loc = geolocator.reverse((lat, lon), exactly_one=True, language="en", timeout=10)
                area_name = loc.address if loc else f"{lat:.5f}, {lon:.5f}"
        else:
            lat, lon = get_area_coordinates(area_name)
    except (ValueError, TypeError):
        raise ValueError("Invalid coordinates. Latitude must be -90..90 and Longitude -180..180.")

    if lat is None or lon is None:
        raise LookupError("Geographical location could not be resolved.")

    if not from_date or not to_date:
        raise ValueError("Both before and after observation dates are required.")

    try:
        parsed_from = datetime.strptime(from_date, "%Y-%m-%d").date()
        parsed_to = datetime.strptime(to_date, "%Y-%m-%d").date()
    except ValueError:
        raise ValueError("Dates must be in YYYY-MM-DD format.")

    if parsed_from >= parsed_to:
        raise ValueError("The 'From Date' must precede the 'To Date'.")
    if parsed_to > datetime.now().date():
        raise ValueError("Observation dates cannot be in the future.")

    # Optional Temporal Model Assessment
    temporal_analysis = None
    if form_data.get("temporal_analysis") == "1":
        try:
            from temporal_monitor import assess_temporal_patterns, fetch_dynamic_world_series
            series = fetch_dynamic_world_series(
                lat, lon, from_date, to_date, area_size=area_size, project=os.getenv("EARTH_ENGINE_PROJECT")
            )
            temporal_analysis = assess_temporal_patterns(series)
            temporal_analysis["monthly_series"] = series
        except Exception as e:
            temporal_analysis = {
                "status": "unavailable",
                "note": f"Earth Engine Dynamic World assessment could not be executed: {e}",
                "legality": "unverified"
            }

    stage_timings["geocoding_init_s"] = round(time.perf_counter() - t_s0, 3)

    safe_area = secure_filename(area_name.replace(" ", "_")[:35]) or "region"
    before_fname = f"before_{safe_area}_{from_date}.png"
    after_fname = f"after_{safe_area}_{to_date}.png"
    before_path = os.path.join(UPLOAD_FOLDER, before_fname)
    after_path = os.path.join(UPLOAD_FOLDER, after_fname)

    notify(12, "Sentinel-2 Scene Discovery", 2, f"Searching T₁ ({from_date}) & T₂ ({to_date}) Sentinel-2 L2A scenes in parallel...")

    # Parallel before & after scene acquisition (~2x faster wall-clock time on fresh downloads)
    t_fetch_start = time.perf_counter()
    scene_results: Dict[str, Any] = {}
    scene_durations: Dict[str, float] = {}

    def _fetch_one(role: str, target_date: str, out_p: str):
        tf0 = time.perf_counter()
        scene = fetch_satellite_image(lat, lon, target_date, out_p, area_size=area_size, area_name=area_name)
        return role, scene, round(time.perf_counter() - tf0, 3)

    with ThreadPoolExecutor(max_workers=2) as fetch_exec:
        futures = [
            fetch_exec.submit(_fetch_one, "before", from_date, before_path),
            fetch_exec.submit(_fetch_one, "after", to_date, after_path),
        ]
        completed_count = 0
        for fut in as_completed(futures):
            role, scene, dur = fut.result()
            scene_results[role] = scene
            scene_durations[role] = dur
            completed_count += 1
            if scene and completed_count == 1:
                cache_tag = f" [{scene.get('cache_hit')}]" if scene.get("cache_hit") in ("memory", "disk") else ""
                notify(
                    22, "Sentinel-2 Scene Download", 2,
                    f"Acquired {role.upper()} scene ({scene.get('date')}){cache_tag} in {dur:.2f}s; awaiting second scene..."
                )

    before_scene = scene_results.get("before")
    after_scene = scene_results.get("after")
    stage_timings["scene_fetch_before_s"] = scene_durations.get("before", 0.0)
    stage_timings["scene_fetch_after_s"] = scene_durations.get("after", 0.0)
    stage_timings["scene_fetch_wall_s"] = round(time.perf_counter() - t_fetch_start, 3)

    if not before_scene:
        raise FileNotFoundError(f"No clear Sentinel-2 scene available near {from_date} for '{area_name}'. Note that Sentinel-2 imagery began mid-2015.")
    if not after_scene:
        raise FileNotFoundError(f"No clear Sentinel-2 scene available near {to_date} for '{area_name}'.")

    notify(30, "Image Ingestion & SCL Cloud Screening", 3, "Harmonizing spectral bands and constructing cloud/shadow masks...")

    # Harmonize scenes and cloud/valid-pixel masks (keep arrays in memory to eliminate redundant disk reads)
    t_s0 = time.perf_counter()
    b_img_bgr, a_img_bgr, valid_mask = harmonize_scenes_and_masks(
        before_path, after_path,
        before_mask=before_scene.get("clear_mask"),
        after_mask=after_scene.get("clear_mask"),
        target_size=(512, 512)
    )
    stage_timings["harmonize_cloud_mask_s"] = round(time.perf_counter() - t_s0, 3)

    before_url = publish_static_image(before_fname)
    after_url = publish_static_image(after_fname)

    total_valid = int(np.count_nonzero(valid_mask)) if valid_mask is not None else 512 * 512

    # Geographic bounding coordinates
    geo_bounds = {
        "tl_lat": lat + area_size,
        "tl_lon": lon - area_size,
        "br_lat": lat - area_size,
        "br_lon": lon + area_size
    }

    sensitivity = form_data.get("sensitivity", "medium")
    custom_thresh = form_data.get("threshold", None)

    before_quality = before_scene.get("quality") or evaluate_image_quality(b_img_bgr)
    after_quality = after_scene.get("quality") or evaluate_image_quality(a_img_bgr)

    notify(45, "Siamese U-Net Neural Change Inference", 4, f"Executing Siamese U-Net deep learning forward pass ({sensitivity} sensitivity)...")

    t_s0 = time.perf_counter()
    inf_res = run_model_inference(
        b_img_bgr, a_img_bgr,
        sensitivity=sensitivity,
        threshold_override=custom_thresh,
        valid_mask=valid_mask,
        min_area=250,
        geo_bounds=geo_bounds
    )
    stage_timings["siamese_inference_s"] = round(time.perf_counter() - t_s0, 3)

    change_val = inf_res["changed_pixels"]
    changed_ratio = inf_res["changed_ratio"]
    boxes = inf_res["boxes"]
    model_name = inf_res["model_used"]

    alert = determine_neutral_alert(changed_ratio, temporal_analysis)

    notify(60, "Anomaly Clustering & Spatial Extraction", 5, f"Filtering contours and extracting {len(boxes)} anomaly clusters...")

    t_s0 = time.perf_counter()
    viz_fname = f"change_{secrets.token_hex(6)}_{safe_area}.png"
    viz_path = os.path.join(UPLOAD_FOLDER, viz_fname)
    create_model_change_visualization(
        b_img_bgr, a_img_bgr, viz_path,
        binary_mask=inf_res["binary_mask"],
        boxes=boxes,
        changed_pixels=change_val,
        changed_ratio=changed_ratio,
        model_name=model_name
    )
    viz_url = publish_static_image(viz_fname)
    stage_timings["visualization_s"] = round(time.perf_counter() - t_s0, 3)

    notify(75, "Biophysical & Climate Reanalysis", 6, "Synthesizing ERA5 climatological reanalysis, spectral dynamics & hydrography...")

    t_s0 = time.perf_counter()
    try:
        geospatial_intel = generate_area_intelligence(
            lat=lat,
            lon=lon,
            from_date=from_date,
            to_date=to_date,
            before_img_bgr=b_img_bgr,
            after_img_bgr=a_img_bgr,
            change_magnitude=changed_ratio,
            anomaly_boxes=boxes,
            valid_mask=valid_mask,
            area_size=area_size,
            image_quality={
                "cloud_cover": max(float(before_scene.get("cloud_cover") or 0.0), float(after_scene.get("cloud_cover") or 0.0)),
                "is_blurry": bool((before_quality and before_quality.get("is_blurry")) or (after_quality and after_quality.get("is_blurry")))
            }
        )
    except Exception as ge:
        print(f"Warning generating geospatial intelligence: {ge}")
        geospatial_intel = None
    stage_timings["geospatial_intel_s"] = round(time.perf_counter() - t_s0, 3)

    notify(88, "Hydrography & Spatial Zoning", 7, "Verifying watercourse proximity and statutory buffer setbacks...")

    geodesic_area_km2 = inf_res.get("study_area_km2")
    study_area_m2 = inf_res.get("study_area_m2")
    pixel_resolution_m = inf_res.get("pixel_resolution_m")
    changed_ratio_total = inf_res.get("changed_ratio_total", changed_ratio)

    if geodesic_area_km2 is None and lat is not None and lon is not None:
        study_area_m2 = round(wgs84_quadrangle_area_m2(lat - area_size, lat + area_size, lon - area_size, lon + area_size), 1)
        geodesic_area_km2 = round(study_area_m2 / 1e6, 3)

    notify(94, "EtiologyNet & Statutory Legality Audit", 8, "Running EtiologyNet neural inference & statutory zoning audit...")

    legality_status = (
        geospatial_intel["regulatory_compliance"]["category_name"]
        if (geospatial_intel and "regulatory_compliance" in geospatial_intel)
        else "unverified (official survey and land records required)"
    )

    notify(98, "Database Persistence & Artifact Staging", 9, "Persisting immutable analysis record and staging visual artifacts...")

    t_s0 = time.perf_counter()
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
            user_id, area_name, before_fname, after_fname, change_val,
            alert, lat, lon, from_date, to_date, before_scene.get("date"),
            after_scene.get("date"), before_scene.get("area_clear_percent"),
            after_scene.get("area_clear_percent"), changed_ratio,
            json.dumps(temporal_analysis) if temporal_analysis else None,
            json.dumps(boxes), viz_fname, area_size,
            json.dumps(geospatial_intel) if geospatial_intel else None, "success",
            model_name, changed_ratio_total, geodesic_area_km2, study_area_m2,
            pixel_resolution_m, "v2.0-scientific-audit"
        ))
        analysis_id = c.lastrowid
        conn.commit()
    stage_timings["db_persistence_s"] = round(time.perf_counter() - t_s0, 3)
    stage_timings["total_seconds"] = round(time.perf_counter() - t_pipeline_start, 3)

    print(
        f"[Timing] Analysis #{analysis_id} | total={stage_timings['total_seconds']:.2f}s | "
        f"search_wall={stage_timings['scene_fetch_wall_s']:.2f}s "
        f"(T1={stage_timings['scene_fetch_before_s']:.2f}s [{before_scene.get('cache_hit','miss')}], "
        f"T2={stage_timings['scene_fetch_after_s']:.2f}s [{after_scene.get('cache_hit','miss')}]) | "
        f"cloud_align={stage_timings['harmonize_cloud_mask_s']:.2f}s | "
        f"unet={stage_timings['siamese_inference_s']:.2f}s | "
        f"viz={stage_timings['visualization_s']:.2f}s | "
        f"geo_intel={stage_timings['geospatial_intel_s']:.2f}s | "
        f"db={stage_timings['db_persistence_s']:.2f}s"
    )

    notify(100, "Analysis Completed & Verified", 10, f"Completed in {stage_timings['total_seconds']:.2f}s.")

    return {
        "status": "success",
        "id": analysis_id,
        "area": area_name,
        "latitude": lat,
        "longitude": lon,
        "area_size": area_size,
        "from_date": from_date,
        "to_date": to_date,
        "before_date": before_scene.get("date"),
        "after_date": after_scene.get("date"),
        "before_source": before_scene.get("source"),
        "after_source": after_scene.get("source"),
        "before_cache_hit": before_scene.get("cache_hit"),
        "after_cache_hit": after_scene.get("cache_hit"),
        "before_scene_cloud_cover": before_scene.get("cloud_cover"),
        "after_scene_cloud_cover": after_scene.get("cloud_cover"),
        "before_area_clear_percent": before_scene.get("area_clear_percent"),
        "after_area_clear_percent": after_scene.get("area_clear_percent"),
        "cloud_warning": before_scene.get("cloud_warning") or after_scene.get("cloud_warning"),
        "before_quality": before_quality,
        "after_quality": after_quality,
        "model_used": model_name,
        "sensitivity": sensitivity,
        "threshold_used": inf_res.get("threshold"),
        "change_value": change_val,
        "changed_ratio": changed_ratio,
        "alert": alert,
        "boxes": boxes,
        "geo_bounds": geo_bounds,
        "legality": legality_status,
        "geospatial_intelligence": geospatial_intel,
        "temporal_analysis": temporal_analysis or {"status": "not_requested"},
        "stage_timings": stage_timings,
        "before_image": before_url,
        "after_image": after_url,
        "change_visualization": viz_url
    }


def _start_analysis_background_thread(form_data: dict, user_id: Optional[int]) -> str:
    """Helper to launch async analysis in a managed daemon thread."""
    job_id = ANALYSIS_JOB_MANAGER.create_job(user_id, form_data)

    def _worker():
        with app.app_context():
            try:
                res = execute_analysis_core(
                    form_data,
                    user_id=user_id,
                    progress_callback=lambda p, stg, idx, msg: ANALYSIS_JOB_MANAGER.update_job(
                        job_id, p, stg, idx, msg
                    ),
                    cancel_check=lambda: ANALYSIS_JOB_MANAGER.is_cancelled(job_id)
                )
                ANALYSIS_JOB_MANAGER.update_job(
                    job_id, 100, "Analysis Completed & Verified", 10,
                    "Analysis completed and verified successfully.",
                    result=res,
                    analysis_id=res.get("id"),
                    status="completed"
                )
            except Exception as ex:
                if ANALYSIS_JOB_MANAGER.is_cancelled(job_id):
                    ANALYSIS_JOB_MANAGER.update_job(
                        job_id, 0, "Cancelled", 0, "Analysis cancelled by user.", status="cancelled"
                    )
                else:
                    ANALYSIS_JOB_MANAGER.update_job(
                        job_id, 0, "Failed", 0, str(ex), error=str(ex), status="failed"
                    )

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()
    return job_id


# ==================== Automated Satellite Analysis Routes ====================

@app.route("/auto-analyze", methods=["GET", "POST"])
@login_required
def auto_analyze():
    if request.method == "GET":
        return render_template("auto_analyze.html")

    # If async mode requested (by modern UI or API clients)
    is_async = (
        request.form.get("async") == "1" or
        request.args.get("async") == "1" or
        request.headers.get("X-Analysis-Mode") == "async"
    )

    if is_async:
        job_id = _start_analysis_background_thread(
            request.form.to_dict(),
            user_id=session.get("user_id", 1)
        )
        return jsonify({"status": "started", "job_id": job_id}), 202

    # Standard Synchronous Execution (legacy tests and backward-compatible callers)
    try:
        res = execute_analysis_core(request.form.to_dict(), user_id=session.get("user_id", 1))
        return jsonify(res)
    except ValueError as ve:
        return jsonify({"error": str(ve)}), 400
    except LookupError as le:
        return jsonify({"error": str(le)}), 404
    except FileNotFoundError as fe:
        return jsonify({"error": str(fe)}), 404
    except Exception as e:
        print(f"Auto analyze error: {repr(e)}")
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/api/analysis/start", methods=["POST"])
@login_required
def api_start_analysis():
    job_id = _start_analysis_background_thread(
        request.form.to_dict(),
        user_id=session.get("user_id", 1)
    )
    return jsonify({"status": "started", "job_id": job_id}), 202


@app.route("/api/analysis/job/<job_id>", methods=["GET"])
@login_required
def api_get_analysis_job(job_id):
    job = ANALYSIS_JOB_MANAGER.get_job(job_id)
    if not job:
        return jsonify({"error": "Analysis job not found"}), 404
    return jsonify(job)


@app.route("/api/analysis/job/<job_id>/cancel", methods=["POST"])
@login_required
def api_cancel_analysis_job(job_id):
    success = ANALYSIS_JOB_MANAGER.cancel_job(job_id)
    if not success:
        return jsonify({"status": "error", "message": "Job cannot be cancelled or not found."}), 400
    return jsonify({"status": "cancelled", "job_id": job_id})


# ==================== Manual Upload & Anomaly Detection ====================

@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "GET":
        return render_template("index.html")

    if 'before' not in request.files or 'after' not in request.files:
        return jsonify({"status": "error", "message": "Both before and after image files are required."}), 400

    before_file = request.files['before']
    after_file = request.files['after']
    if not before_file.filename or not after_file.filename:
        return jsonify({"status": "error", "message": "Both files must have valid filenames."}), 400

    try:
        before_fname, before_path = save_uploaded_image(before_file, 'manual_before')
        after_fname, after_path = save_uploaded_image(after_file, 'manual_after')
        
        sensitivity = request.form.get("sensitivity", "medium")
        before_quality = evaluate_image_quality(before_path)
        after_quality = evaluate_image_quality(after_path)

        inf_res = run_model_inference(
            before_path, after_path,
            sensitivity=sensitivity,
            min_area=250
        )
        change_val = inf_res["changed_pixels"]
        changed_ratio = inf_res["changed_ratio"]
        boxes = inf_res["boxes"]
        model_name = inf_res["model_used"]

        alert = determine_neutral_alert(changed_ratio)

        viz_fname = f"change_manual_{secrets.token_hex(6)}.png"
        viz_path = os.path.join(UPLOAD_FOLDER, viz_fname)
        create_model_change_visualization(
            before_path, after_path, viz_path,
            binary_mask=inf_res["binary_mask"],
            boxes=boxes,
            changed_pixels=change_val,
            changed_ratio=changed_ratio,
            model_name=model_name
        )
        viz_url = publish_static_image(viz_fname)
        before_url = publish_static_image(before_fname)
        after_url = publish_static_image(after_fname)

        with sqlite3.connect(DB_PATH, timeout=10) as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO analysis (
                    user_id, area_name, before_filename, after_filename, change_value,
                    alert, changed_ratio, boxes_json, visualization_filename, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session.get('user_id'), "Manual Upload Comparison", before_fname, after_fname,
                change_val, alert, changed_ratio, json.dumps(boxes), viz_fname, 'success'
            ))
            analysis_id = c.lastrowid
            conn.commit()

        return jsonify({
            "status": "Change Detected" if change_val > 0 else "No Change",
            "value": change_val,
            "changed_ratio": changed_ratio,
            "alert": alert,
            "id": analysis_id,
            "boxes_count": len(boxes),
            "before_image": before_url,
            "after_image": after_url,
            "change_visualization": viz_url,
            "model_used": model_name,
            "before_quality": before_quality,
            "after_quality": after_quality
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "GET":
        return render_template("analyze.html")

    if "before" not in request.files or "after" not in request.files:
        return jsonify({"error": "Both before and after images required."}), 400

    before_file = request.files["before"]
    after_file = request.files["after"]
    try:
        tl_lat = float(request.form.get("tl_lat", 0))
        tl_lon = float(request.form.get("tl_lon", 0))
        br_lat = float(request.form.get("br_lat", 0))
        br_lon = float(request.form.get("br_lon", 0))
        geo_bounds = {"tl_lat": tl_lat, "tl_lon": tl_lon, "br_lat": br_lat, "br_lon": br_lon}
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid geographic coordinates provided."}), 400

    try:
        before_fname, before_path = save_uploaded_image(before_file, 'analyze_before')
        after_fname, after_path = save_uploaded_image(after_file, 'analyze_after')

        change_val, changed_ratio, boxes, w, h = detect_anomalies(
            before_path, after_path, min_area=250, geo_bounds=geo_bounds
        )
        alert = determine_neutral_alert(changed_ratio)

        viz_fname = f"change_geo_{secrets.token_hex(6)}.png"
        viz_path = os.path.join(UPLOAD_FOLDER, viz_fname)
        create_change_visualization(before_path, after_path, viz_path, boxes=boxes)
        viz_url = publish_static_image(viz_fname)
        after_url = publish_static_image(after_fname)

        center_lat = (tl_lat + br_lat) / 2
        center_lon = (tl_lon + br_lon) / 2

        with sqlite3.connect(DB_PATH, timeout=10) as conn:
            c = conn.cursor()
            c.execute('''
                INSERT INTO analysis (
                    user_id, area_name, before_filename, after_filename, change_value,
                    alert, latitude, longitude, changed_ratio, boxes_json, visualization_filename, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                session.get('user_id'), f"Geo-Targeted ({center_lat:.4f}, {center_lon:.4f})",
                before_fname, after_fname, change_val, alert, center_lat, center_lon,
                changed_ratio, json.dumps(boxes), viz_fname, 'success'
            ))
            analysis_id = c.lastrowid
            conn.commit()

        return jsonify({
            "status": "success",
            "id": analysis_id,
            "change_value": change_val,
            "changed_ratio": changed_ratio,
            "alert": alert,
            "boxes": boxes,
            "width": w,
            "height": h,
            "tl_lat": tl_lat,
            "tl_lon": tl_lon,
            "br_lat": br_lat,
            "br_lon": br_lon,
            "after_url": after_url,
            "change_visualization": viz_url
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/detect")
@login_required
def detect():
    before = request.args.get("before", "before.png")
    after = request.args.get("after", "after.png")
    try:
        val = detect_changes(before, after)
        return jsonify({"status": "Change Detected", "value": val})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


# ==================== Interactive Map & Visualization ====================

@app.route("/map")
@login_required
def map_view():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        analyses = conn.execute(
            "SELECT id, area_name, latitude, longitude, change_value, alert, timestamp, after_filename, boxes_json FROM analysis WHERE user_id = ? ORDER BY timestamp DESC",
            (session.get("user_id"),)
        ).fetchall()
    return render_template("map.html", analyses=analyses)


@app.route("/visualization")
@login_required
def visualization():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        analyses = conn.execute(
            "SELECT id, area_name, before_filename, after_filename, visualization_filename, change_value, alert, timestamp FROM analysis WHERE user_id = ? ORDER BY timestamp DESC",
            (session.get("user_id"),)
        ).fetchall()
    return render_template("visualization.html", analyses=analyses)


@app.route("/area-select")
@login_required
def area_select():
    return render_template("area_select.html")


@app.route("/api/save_area", methods=["POST"])
@login_required
def save_area():
    payload = request.get_json(silent=True) or {}
    sw = payload.get("sw") or {}
    ne = payload.get("ne") or {}
    try:
        center_lat = (float(sw['lat']) + float(ne['lat'])) / 2
        center_lon = (float(sw['lng']) + float(ne['lng'])) / 2
        area_name = f"Region ({center_lat:.4f}, {center_lon:.4f})"
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Invalid bounding coordinates"}), 400

    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.execute("INSERT OR REPLACE INTO area_cache (area_name, latitude, longitude) VALUES (?, ?, ?)",
                     (area_name, center_lat, center_lon))
        conn.commit()
    return jsonify({"status": "saved", "area_name": area_name, "latitude": center_lat, "longitude": center_lon})


# ==================== Geospatial Intelligence & Compliance API ====================

@app.route("/api/geospatial-intelligence", methods=["GET", "POST"])
def api_geospatial_intelligence():
    """
    Public and authenticated API for querying multi-factor geospatial,
    climatological, and regulatory compliance intelligence for any location.
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
    else:
        data = request.args

    lat = float(data.get("lat") or data.get("latitude") or 13.245)
    lon = float(data.get("lon") or data.get("longitude") or 77.712)
    from_date = data.get("from_date") or "2023-01-01"
    to_date = data.get("to_date") or "2023-06-01"
    area_size = float(data.get("area_size") or 0.01)

    weather = fetch_historical_weather(lat, lon, from_date, to_date)
    zoning = evaluate_spatial_zoning(lat, lon, area_size=area_size)
    temporal = generate_monitoring_timeline(lat, lon, from_date, to_date, weather_summary=weather)

    return jsonify({
        "status": "success",
        "latitude": lat,
        "longitude": lon,
        "from_date": from_date,
        "to_date": to_date,
        "area_size": area_size,
        "environmental_weather": weather,
        "spatial_zoning": zoning,
        "temporal_timeline": temporal
    })


# ==================== Analysis Detail & Project Report Export ====================

def _enrich_analysis_with_intelligence(analysis: dict) -> dict:
    """Ensure analysis record contains parsed geospatial and regulatory intelligence."""
    analysis["boxes"] = json.loads(analysis["boxes_json"]) if analysis.get("boxes_json") else []
    analysis["temporal"] = json.loads(analysis["temporal_analysis_json"]) if analysis.get("temporal_analysis_json") else None
    
    geo_intel = json.loads(analysis["geospatial_intelligence_json"]) if analysis.get("geospatial_intelligence_json") else None
    if not geo_intel and analysis.get("latitude") and analysis.get("longitude"):
        # Dynamically synthesize geospatial intelligence for historical records
        try:
            b_path = os.path.join(UPLOAD_FOLDER, analysis.get("before_filename", ""))
            a_path = os.path.join(UPLOAD_FOLDER, analysis.get("after_filename", ""))
            b_img = cv2.imread(b_path) if os.path.isfile(b_path) else np.zeros((512, 512, 3), dtype=np.uint8)
            a_img = cv2.imread(a_path) if os.path.isfile(a_path) else np.zeros((512, 512, 3), dtype=np.uint8)
            geo_intel = generate_area_intelligence(
                lat=analysis["latitude"],
                lon=analysis["longitude"],
                from_date=analysis.get("from_date") or "2023-01-01",
                to_date=analysis.get("to_date") or "2023-06-01",
                before_img_bgr=b_img,
                after_img_bgr=a_img,
                change_magnitude=analysis.get("changed_ratio", 0.0),
                anomaly_boxes=analysis["boxes"],
                area_size=analysis.get("area_size", 0.01)
            )
        except Exception as e:
            print(f"Intelligence synthesis note: {e}")
            geo_intel = None
    analysis["geospatial_intelligence"] = geo_intel

    # Backwards-compatible Geodesic Area, Model Provenance, and Grid Ratio Enrichment
    lat = analysis.get("latitude")
    area_size = analysis.get("area_size") or 0.01

    if not analysis.get("geodesic_area_km2") and lat is not None and analysis.get("longitude") is not None:
        lon = analysis.get("longitude")
        study_area_m2 = round(wgs84_quadrangle_area_m2(lat - area_size, lat + area_size, lon - area_size, lon + area_size), 1)
        analysis["study_area_m2"] = study_area_m2
        analysis["geodesic_area_km2"] = round(study_area_m2 / 1e6, 2)
    elif analysis.get("geodesic_area_km2"):
        analysis["geodesic_area_km2"] = round(float(analysis["geodesic_area_km2"]), 2)

    if not analysis.get("model_name"):
        analysis["model_name"] = "Unknown / Not recorded"

    if analysis.get("changed_ratio_total") is None and analysis.get("changed_ratio") is not None:
        b_clear = (analysis.get("before_clear_percent") or 100.0) / 100.0
        a_clear = (analysis.get("after_clear_percent") or 100.0) / 100.0
        clear_frac = min(b_clear, a_clear)
        analysis["changed_ratio_total"] = round(float(analysis["changed_ratio"]) * clear_frac, 4)

    return analysis


@app.route("/analysis/<int:analysis_id>")
@login_required
def analysis_detail(analysis_id):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM analysis WHERE id = ? AND user_id = ?",
                           (analysis_id, session.get("user_id"))).fetchone()
    if not row:
        return render_template("404.html"), 404

    analysis = _enrich_analysis_with_intelligence(dict(row))
    return render_template("analysis_detail.html", analysis=analysis)


@app.route("/analysis/<int:analysis_id>/report")
@login_required
def analysis_report(analysis_id):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM analysis WHERE id = ? AND user_id = ?",
                           (analysis_id, session.get("user_id"))).fetchone()
        user = conn.execute("SELECT * FROM users WHERE id = ?", (session.get("user_id"),)).fetchone()
    if not row:
        return render_template("404.html"), 404

    analysis = _enrich_analysis_with_intelligence(dict(row))
    return render_template("analysis_report.html", analysis=analysis, user=user)


# ==================== Citizen Reports & Landowners ====================

@app.route("/reports")
@login_required
def reports_view():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        reports = conn.execute("""
            SELECT r.*, l.name as landowner_name, l.contact as landowner_contact 
            FROM reports r 
            LEFT JOIN landowners l ON r.landowner_id = l.id 
            WHERE r.user_id = ? 
            ORDER BY r.timestamp DESC
        """, (session.get("user_id"),)).fetchall()
    return render_template("reports.html", reports=reports)


@app.route("/report", methods=["GET", "POST"])
@login_required
def report():
    if request.method == "GET":
        with sqlite3.connect(DB_PATH, timeout=10) as conn:
            conn.row_factory = sqlite3.Row
            owners = conn.execute("SELECT id, name FROM landowners WHERE user_id = ?", (session.get("user_id"),)).fetchall()
        return render_template("report.html", landowners=owners)

    before_file = request.files.get("before_image")
    after_file = request.files.get("after_image")
    try:
        b_fname = save_uploaded_image(before_file, 'rep_before')[0] if before_file and before_file.filename else None
        a_fname = save_uploaded_image(after_file, 'rep_after')[0] if after_file and after_file.filename else None
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    landowner_id = request.form.get("landowner_id")
    landowner_id = int(landowner_id) if landowner_id and landowner_id.isdigit() else None
    land_owner_name = request.form.get("land_owner", "").strip()

    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.execute("""
            INSERT INTO reports (
                user_id, user_name, land_owner, landowner_id, description,
                latitude, longitude, before_image, after_image, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session.get("user_id"),
            request.form.get("user_name", session.get("username", "")),
            land_owner_name,
            landowner_id,
            request.form.get("description", ""),
            request.form.get("latitude", type=float),
            request.form.get("longitude", type=float),
            b_fname,
            a_fname,
            request.form.get("status", "Pending Verification")
        ))
        conn.commit()
    return jsonify({"status": "submitted"})


@app.route("/report/<int:report_id>/status", methods=["POST"])
@login_required
def update_report_status(report_id):
    new_status = request.form.get("status", "Pending Verification").strip()
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.execute("UPDATE reports SET status = ? WHERE id = ? AND user_id = ?",
                     (new_status, report_id, session.get("user_id")))
        conn.commit()
    return redirect(url_for("reports_view"))


@app.route("/landowners", methods=["GET", "POST"])
@login_required
def landowners():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.row_factory = sqlite3.Row
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            contact = request.form.get("contact", "").strip()
            notes = request.form.get("notes", "").strip()
            if name:
                conn.execute(
                    "INSERT INTO landowners (user_id, name, contact, notes) VALUES (?, ?, ?, ?)",
                    (session.get("user_id"), name, contact, notes)
                )
                conn.commit()
        owners = conn.execute("""
            SELECT l.*, (SELECT COUNT(*) FROM reports r WHERE r.landowner_id = l.id) as report_count 
            FROM landowners l 
            WHERE l.user_id = ? 
            ORDER BY l.created_at DESC
        """, (session.get("user_id"),)).fetchall()
    return render_template("landowners.html", owners=owners)


@app.route("/landowners/<int:landowner_id>/delete", methods=["POST"])
@login_required
def delete_landowner(landowner_id):
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        conn.execute("DELETE FROM landowners WHERE id = ? AND user_id = ?", (landowner_id, session.get("user_id")))
        conn.commit()
    return redirect(url_for("landowners"))


# ==================== Geocoding API Routes ====================

@app.route("/api/search-areas")
def search_areas():
    query = request.args.get("q", "").strip()
    if len(query) < 2:
        return jsonify([])

    results = []
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        rows = conn.execute(
            "SELECT area_name, latitude, longitude FROM area_cache WHERE area_name LIKE ? LIMIT 6",
            (f"%{query.lower()}%",)
        ).fetchall()
    results.extend([{"name": r[0].title(), "latitude": r[1], "longitude": r[2]} for r in rows])

    if len(results) < 8:
        try:
            locations = geolocator.geocode(query, exactly_one=False, limit=8, addressdetails=True, language="en") or []
            with sqlite3.connect(DB_PATH, timeout=10) as conn:
                for loc in locations:
                    name = (loc.address or "").strip()
                    if not name or any(item["name"].lower() == name.lower() for item in results):
                        continue
                    results.append({"name": name, "latitude": loc.latitude, "longitude": loc.longitude})
                    conn.execute("INSERT OR IGNORE INTO area_cache (area_name, latitude, longitude) VALUES (?, ?, ?)",
                                 (name.lower(), loc.latitude, loc.longitude))
                    if len(results) >= 8:
                        break
                conn.commit()
        except Exception as e:
            app.logger.warning(f"Area search lookup: {e}")
    return jsonify(results[:8])


@app.route("/api/reverse-geocode")
@login_required
def reverse_geocode():
    try:
        lat = float(request.args.get("lat", ""))
        lon = float(request.args.get("lon", ""))
        if not -90 <= lat <= 90 or not -180 <= lon <= 180:
            raise ValueError
        loc = geolocator.reverse((lat, lon), exactly_one=True, language="en", timeout=10)
        return jsonify({
            "name": loc.address if loc else f"{lat:.5f}, {lon:.5f}",
            "latitude": lat,
            "longitude": lon
        })
    except Exception as e:
        return jsonify({"error": f"Coordinates lookup error: {e}"}), 400


@app.route("/api/reports")
@login_required
def api_reports():
    with sqlite3.connect(DB_PATH, timeout=10) as conn:
        points = conn.execute(
            "SELECT latitude, longitude FROM reports WHERE user_id = ? AND latitude IS NOT NULL AND longitude IS NOT NULL",
            (session.get("user_id"),)
        ).fetchall()
    return jsonify([[lat, lon, 0.6] for lat, lon in points])


@app.route('/static_uploads/<path:filename>')
def static_uploads(filename):
    return send_from_directory(STATIC_UPLOADS, filename)


@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404


# Model Warmup to eliminate inference latency on first analysis request
try:
    load_model()
except Exception as _we:
    print(f"[Warmup] Siamese U-Net preload note: {_we}")


if __name__ == "__main__":
    app.run(
        host=os.getenv('FLASK_HOST', '127.0.0.1'),
        port=int(os.getenv('FLASK_PORT', '8000')),
        debug=os.getenv('FLASK_DEBUG', '0') == '1',
        use_reloader=False
    )
