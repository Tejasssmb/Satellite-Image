"""
Environmental and Historical Weather Intelligence Engine.
Fetches and models multi-parameter historical climate reanalysis (temperature, precipitation,
soil moisture, drought index, and extreme weather markers) via Open-Meteo Historical Archive API,
with offline calibrated climatological fallbacks.
"""

import os
import sys
import math
import json
import requests
from datetime import datetime, date, timedelta
from typing import Dict, List, Any, Optional, Tuple

# Base directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Fast in-memory cache and pooled HTTP session for historical weather queries
_WEATHER_SESSION = requests.Session()
_WEATHER_CACHE: Dict[Tuple[float, float, str, str], Dict[str, Any]] = {}


# Documented 30-year historical climatological monthly normals for Karnataka / Bengaluru plateau (12.5-13.6 N, 77.0-78.0 E)
# Source: India Meteorological Department (IMD) / ERA5 30-year Reference Period (1991-2020)
REGIONAL_HISTORICAL_NORMALS_BENGALURU = {
    1: {"expected_mean_temp": 21.2, "expected_daily_precip": 0.07, "expected_soil_moisture": 0.18},
    2: {"expected_mean_temp": 23.6, "expected_daily_precip": 0.24, "expected_soil_moisture": 0.16},
    3: {"expected_mean_temp": 26.4, "expected_daily_precip": 0.46, "expected_soil_moisture": 0.15},
    4: {"expected_mean_temp": 28.1, "expected_daily_precip": 1.48, "expected_soil_moisture": 0.18},
    5: {"expected_mean_temp": 27.4, "expected_daily_precip": 3.65, "expected_soil_moisture": 0.25},
    6: {"expected_mean_temp": 24.3, "expected_daily_precip": 2.70, "expected_soil_moisture": 0.32},
    7: {"expected_mean_temp": 23.4, "expected_daily_precip": 3.75, "expected_soil_moisture": 0.35},
    8: {"expected_mean_temp": 23.3, "expected_daily_precip": 4.90, "expected_soil_moisture": 0.36},
    9: {"expected_mean_temp": 23.7, "expected_daily_precip": 6.80, "expected_soil_moisture": 0.38},
    10: {"expected_mean_temp": 23.4, "expected_daily_precip": 5.75, "expected_soil_moisture": 0.35},
    11: {"expected_mean_temp": 22.1, "expected_daily_precip": 2.15, "expected_soil_moisture": 0.28},
    12: {"expected_mean_temp": 21.0, "expected_daily_precip": 0.52, "expected_soil_moisture": 0.22}
}


def _estimate_baseline_climate(lat: float, lon: float, month: int) -> Dict[str, Any]:
    """
    Retrieve or estimate climatological baseline for a geographic coordinate and calendar month.
    Distinguishes verified historical regional normals from mathematical insolation approximations.
    """
    month = max(1, min(12, int(month)))

    # 1. Prefer verified 30-year regional historical baseline if coordinate is in monitored region
    if 12.5 <= lat <= 13.6 and 77.0 <= lon <= 78.0:
        norm = dict(REGIONAL_HISTORICAL_NORMALS_BENGALURU[month])
        norm["baseline_source"] = "regional_historical_climatology_30yr"
        norm["is_modeled_approximation"] = False
        norm["provenance"] = "Documented 30-Year Meteorological Normals (Bengaluru Plateau, IMD/ERA5 1991-2020)"
        return norm

    # 2. Deterministic mathematical insolation and latitudinal approximation for other regions
    day_of_year = (month - 1) * 30 + 15
    declination = 23.45 * math.sin(math.radians((360 / 365) * (day_of_year - 81)))
    solar_angle = 90 - abs(lat - declination)

    # Base temperature estimate for the given calendar month
    base_temp = 15.0 + 15.0 * math.sin(math.radians(max(0, solar_angle)))
    if abs(lat) > 50:
        base_temp -= 8.0

    # Base monthly precipitation (tropical monsoon vs temperate vs arid)
    if 5 <= abs(lat) <= 25:
        is_monsoon = (6 <= month <= 9) if lat > 0 else (month >= 12 or month <= 3)
        base_precip_daily = 6.5 if is_monsoon else 1.2
    else:
        base_precip_daily = 2.5

    return {
        "expected_mean_temp": round(base_temp, 2),
        "expected_daily_precip": round(base_precip_daily, 2),
        "expected_soil_moisture": 0.28,
        "baseline_source": "modeled_solar_insolation_approximation",
        "is_modeled_approximation": True,
        "provenance": "Deterministic solar declination & latitudinal approximation (not certified historical normal)"
    }


def fetch_historical_weather(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    timeout: int = 5
) -> dict:
    """
    Retrieve historical daily weather data between start_date and end_date.
    Uses month-matched multi-year climatological normals.
    """
    try:
        d1 = datetime.strptime(start_date, "%Y-%m-%d").date()
        d2 = datetime.strptime(end_date, "%Y-%m-%d").date()
    except Exception:
        d1 = date(2023, 1, 1)
        d2 = date(2023, 6, 1)

    if d1 > d2:
        d1, d2 = d2, d1

    cache_key = (round(lat, 3), round(lon, 3), str(d1), str(d2))
    if cache_key in _WEATHER_CACHE:
        return dict(_WEATHER_CACHE[cache_key])

    # Attempt Open-Meteo Historical Archive query
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": d1.isoformat(),
        "end_date": d2.isoformat(),
        "daily": [
            "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
            "precipitation_sum", "soil_moisture_0_to_7cm_mean"
        ],
        "timezone": "auto"
    }

    try:
        resp = _WEATHER_SESSION.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=(3, timeout))
        if resp.status_code == 200:
            data = resp.json().get("daily", {})
            times = data.get("time", [])
            temps = [float(t) for t in data.get("temperature_2m_mean", []) if t is not None]
            precips = [float(p) for p in data.get("precipitation_sum", []) if p is not None]
            soils = [float(s) for s in data.get("soil_moisture_0_to_7cm_mean", []) if s is not None]

            if temps and precips and len(times) == len(temps):
                res = _process_weather_series(
                    lat, lon, times, temps, precips, soils,
                    source="open-meteo-era5"
                )
                _WEATHER_CACHE[cache_key] = res
                return res
    except Exception:
        pass

    # Offline Calibrated Fallback (guarantees system resilience in isolated environments)
    fallback = _generate_offline_climatology(lat, lon, d1, d2)
    _WEATHER_CACHE[cache_key] = fallback
    return fallback


def _process_weather_series(
    lat: float,
    lon: float,
    times: List[str],
    temps: List[float],
    precips: List[float],
    soils: List[float],
    source: str = "open-meteo-era5",
    actual_calendar_days: Optional[int] = None,
    stride: int = 1
) -> dict:
    """
    Process daily weather series with month-matched multi-year baseline integration.
    Never compares multi-year cumulative totals with single-year baselines.
    """
    sample_count = len(times)
    days = actual_calendar_days if actual_calendar_days is not None else sample_count
    
    # If sampled with stride in offline simulation, scale cumulative precipitation to full span
    raw_precip_sum = sum(precips)
    total_precip = round(raw_precip_sum * (days / max(1, sample_count)), 2)
    mean_temp = round(sum(temps) / len(temps), 2) if temps else 22.0
    mean_soil = round(sum(soils) / len(soils), 3) if soils else 0.22

    daily_mean_precip = round(total_precip / max(1, days), 2)
    annualized_precip = round((total_precip / max(1, days)) * 365.25, 2)

    # 1. Day-by-Day Month-Matched Climatological Baselines
    expected_daily_precips = []
    expected_daily_temps = []
    monthly_totals = {m: 0.0 for m in range(1, 13)}
    monthly_counts = {m: 0 for m in range(1, 13)}
    last_base_m = {}

    for idx, t_str in enumerate(times):
        try:
            dt = datetime.strptime(t_str, "%Y-%m-%d").date()
            m = dt.month
        except Exception:
            m = 6
        base_m = _estimate_baseline_climate(lat, lon, m)
        last_base_m = base_m
        expected_daily_precips.append(base_m["expected_daily_precip"])
        expected_daily_temps.append(base_m["expected_mean_temp"])

        if idx < len(precips):
            monthly_totals[m] += precips[idx]
            monthly_counts[m] += 1

    expected_mean_temp = round(sum(expected_daily_temps) / max(1, len(expected_daily_temps)), 2)
    expected_precip = round(sum(expected_daily_precips), 2)
    expected_annualized_precip = round((expected_precip / max(1, days)) * 365.25, 2)

    baseline_source = last_base_m.get("baseline_source", "modeled_solar_insolation_approximation")
    baseline_provenance = last_base_m.get("provenance", "Modeled climatology")

    temp_anomaly = round(mean_temp - expected_mean_temp, 2)
    precip_anomaly_ratio = round((total_precip - expected_precip) / max(10.0, expected_precip), 2)

    # 2. Extreme Weather Indicators (Rate and Intensity Normalized)
    # Consecutive dry days
    max_dry_streak = 0
    current_dry = 0
    for p in precips:
        if p < 0.5:
            current_dry += 1
            if current_dry > max_dry_streak:
                max_dry_streak = current_dry
        else:
            current_dry = 0

    # Heavy rainfall count (>25mm/day)
    heavy_rain_days = sum(1 for p in precips if p >= 25.0)
    heavy_rain_days_per_year = round((heavy_rain_days / max(1, days)) * 365.25, 1)

    # Peak short-term deluge (max 3-day rolling precipitation)
    max_3day_precip = 0.0
    for i in range(len(precips) - 2):
        window_sum = precips[i] + precips[i + 1] + precips[i + 2]
        if window_sum > max_3day_precip:
            max_3day_precip = window_sum
    max_3day_precip = round(max_3day_precip, 1)

    # 3. Drought Score (normalized by streak and long-term precipitation deficit)
    drought_score = 0.0
    if max_dry_streak >= 45 and precip_anomaly_ratio < -0.25:
        drought_score = min(1.0, 0.4 + (max_dry_streak / 150.0) + abs(precip_anomaly_ratio) * 0.3)
    elif max_dry_streak >= 25 and precip_anomaly_ratio < -0.20:
        drought_score = 0.35

    # 4. Flood Score (Governed by acute deluge intensity, NOT multi-year totals)
    flood_score = 0.0
    if max_3day_precip >= 100.0 or (max_3day_precip >= 65.0 and mean_soil > 0.35):
        # Acute flood deluge event detected
        flood_score = min(1.0, 0.5 + (max_3day_precip / 200.0) * 0.5)
    elif heavy_rain_days_per_year >= 25.0 and precip_anomaly_ratio > 0.50:
        # Abnormally frequent deluge regime
        flood_score = min(0.65, 0.3 + (heavy_rain_days_per_year / 50.0) * 0.35)
    else:
        flood_score = 0.05 if precip_anomaly_ratio > 0.20 else 0.0

    # Monthly rainfall distribution dictionary
    monthly_dist = {
        m: round(monthly_totals[m], 1) for m in range(1, 13) if monthly_counts[m] > 0
    }

    is_synthetic = (source != "open-meteo-era5")
    source_label = "Open-Meteo ERA5 Reanalysis" if not is_synthetic else "Offline Modeled Climatology (API Unavailable / Network Isolated)"
    data_prov = "ERA5 Historical Reanalysis (ECMWF / Open-Meteo)" if not is_synthetic else "Offline Modeled Climatology (API Unavailable / Network Isolated)"
    meas_warning = None if not is_synthetic else "Observed meteorological measurements unavailable from reanalysis API; values are estimated from astronomical and latitudinal climate models."

    return {
        "status": "success",
        "data_source": source,
        "source_label": source_label,
        "is_synthetic_estimate": is_synthetic,
        "is_observed_measurement": not is_synthetic,
        "data_provenance": data_prov,
        "baseline_source": baseline_source,
        "baseline_provenance": baseline_provenance,
        "measurement_warning": meas_warning,
        "daily_times": times,
        "temperature_2m_mean": temps,
        "precipitation_sum": precips,
        "soil_moisture_mean": soils,
        "summary": {
            "duration_days": days,
            "mean_temperature_c": mean_temp,
            "expected_mean_temperature_c": expected_mean_temp,
            "temperature_anomaly_c": temp_anomaly,
            "total_precipitation_mm": total_precip,
            "daily_mean_precipitation_mm": daily_mean_precip,
            "annualized_precipitation_mm": annualized_precip,
            "expected_precipitation_mm": expected_precip,
            "expected_annualized_precipitation_mm": expected_annualized_precip,
            "precipitation_anomaly_ratio": precip_anomaly_ratio,
            "mean_soil_moisture": mean_soil,
            "max_consecutive_dry_days": max_dry_streak,
            "heavy_rainfall_days": heavy_rain_days,
            "heavy_rainfall_days_per_year": heavy_rain_days_per_year,
            "max_3day_precipitation_mm": max_3day_precip,
            "monthly_rainfall_distribution": monthly_dist,
            "drought_stress_indicator": round(drought_score, 2),
            "flood_risk_indicator": round(flood_score, 2),
            "is_drought_condition": drought_score >= 0.5,
            "is_flood_condition": flood_score >= 0.5,
            "is_observed_measurement": not is_synthetic,
            "is_synthetic_estimate": is_synthetic,
            "data_provenance": data_prov,
            "baseline_source": baseline_source,
            "baseline_provenance": baseline_provenance,
            "measurement_warning": meas_warning,
            "climate_summary": _generate_climate_text(
                mean_temp, temp_anomaly, total_precip, annualized_precip,
                precip_anomaly_ratio, drought_score, flood_score, days, is_synthetic
            )
        }
    }


def _generate_offline_climatology(lat: float, lon: float, d1: date, d2: date) -> dict:
    """Generate deterministic daily series based on month-matched climatology."""
    times = []
    temps = []
    precips = []
    soils = []

    curr = d1
    step_days = (d2 - d1).days + 1
    # Sample up to 180 points for smooth performance
    stride = max(1, step_days // 180)

    while curr <= d2:
        times.append(curr.isoformat())
        month = curr.month
        base = _estimate_baseline_climate(lat, lon, month)

        # Seasonal sinusoidal cycle
        day_var = math.sin((curr.day / 30.0) * math.pi * 2) * 2.0
        temp = base["expected_mean_temp"] + day_var
        temps.append(round(temp, 2))

        # Precip simulation
        is_rain_day = ((curr.day * 7 + curr.month * 13) % 10) < 3
        precip = (base["expected_daily_precip"] * 2.5) if is_rain_day else 0.0
        precips.append(round(precip, 2))

        soil = base["expected_soil_moisture"] + (0.05 if is_rain_day else -0.03)
        soils.append(round(max(0.12, min(0.42, soil)), 3))

        curr += timedelta(days=stride)

    return _process_weather_series(
        lat, lon, times, temps, precips, soils,
        source="calibrated-reanalysis-offline",
        actual_calendar_days=step_days,
        stride=stride
    )


def _generate_climate_text(
    temp: float,
    temp_anomaly: float,
    precip: float,
    annualized_precip: float,
    precip_ratio: float,
    drought: float,
    flood: float,
    duration_days: int,
    is_synthetic: bool
) -> str:
    lines = []
    prefix = "[Synthetic Climatology Estimate] " if is_synthetic else ""

    if abs(temp_anomaly) >= 2.0:
        dir_t = "warmer" if temp_anomaly > 0 else "cooler"
        lines.append(f"{prefix}Mean temperature was {temp}°C ({abs(temp_anomaly)}°C {dir_t} than seasonal normal).")
    else:
        lines.append(f"{prefix}Normal seasonal thermal profile (mean {temp}°C, anomaly {temp_anomaly:+.2f}°C).")

    if duration_days > 365:
        lines.append(f"Cumulative precipitation across {duration_days} days was {precip} mm (annualized rate: {annualized_precip} mm/year).")
    else:
        lines.append(f"Total precipitation received was {precip} mm.")

    if flood >= 0.5:
        lines.append("Acute precipitation intensity detected; elevated hydrological inundation risk.")
    elif drought >= 0.5:
        lines.append(f"Extended dry streak observed with precipitation deficit ({int(precip_ratio*100)}%); drought stress risk.")
    else:
        lines.append(f"Precipitation patterns consistent with regional climatology ({precip_ratio:+.1%} vs seasonal baseline).")

    return " ".join(lines)
