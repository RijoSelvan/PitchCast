"""
Open-Meteo meteorological telemetry client for PitchCast (Objective 1).

Fetches live hourly/current weather conditions for any stadium's GPS coordinates
from Open-Meteo (free, no API key required). If network access is unavailable
(e.g., offline college lab evaluation), gracefully falls back to calibrated
seasonal snapshots so the live demo remains reliable.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Dict

import httpx

from backend.app.config import (
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_TIMEOUT_SEC,
    WEATHER_SNAPSHOTS_PATH,
)


@lru_cache(maxsize=1)
def _load_snapshots() -> Dict:
    with open(WEATHER_SNAPSHOTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_offline_snapshot(venue_id: str, reason: str = "Using calibrated offline snapshot") -> Dict:
    data = _load_snapshots()
    snap = data["snapshots"].get(venue_id)
    if not snap:
        # Generic temperate default if venue missing
        snap = {
            "temperature_c": 24.0,
            "dew_point_c": 16.0,
            "relative_humidity_pct": 62.0,
            "surface_pressure_hpa": 1012.0,
            "cloud_cover_pct": 40.0,
            "wind_speed_kmh": 12.0,
            "wind_direction_deg": 180.0,
            "precipitation_mm": 0.0,
        }
    return {
        "venue_id": venue_id,
        "source": "offline-snapshot",
        "observed_at": data["metadata"]["observed_at"],
        **snap,
        "note": reason,
    }


def fetch_live_weather(venue: Dict, allow_fallback: bool = True) -> Dict:
    """Query Open-Meteo live forecast API for the venue's coordinates."""
    params = {
        "latitude": venue["latitude"],
        "longitude": venue["longitude"],
        "current": (
            "temperature_2m,relative_humidity_2m,dew_point_2m,"
            "precipitation,cloud_cover,surface_pressure,wind_speed_10m,wind_direction_10m"
        ),
        "timezone": "auto",
    }
    try:
        with httpx.Client(timeout=OPEN_METEO_TIMEOUT_SEC) as client:
            resp = client.get(OPEN_METEO_FORECAST_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
            current = payload["current"]
            return {
                "venue_id": venue["venue_id"],
                "source": "open-meteo-live",
                "observed_at": current.get("time") or datetime.now(timezone.utc).isoformat(),
                "temperature_c": float(current["temperature_2m"]),
                "dew_point_c": float(current["dew_point_2m"]),
                "relative_humidity_pct": float(current["relative_humidity_2m"]),
                "surface_pressure_hpa": float(current["surface_pressure"]),
                "cloud_cover_pct": float(current["cloud_cover"]),
                "wind_speed_kmh": float(current["wind_speed_10m"]),
                "wind_direction_deg": float(current["wind_direction_10m"]),
                "precipitation_mm": float(current.get("precipitation", 0.0)),
                "note": "Live telemetry fetched from Open-Meteo API.",
            }
    except Exception as exc:
        if not allow_fallback:
            raise
        return get_offline_snapshot(
            venue["venue_id"],
            reason=f"Open-Meteo unreachable ({type(exc).__name__}); using offline seasonal snapshot.",
        )
