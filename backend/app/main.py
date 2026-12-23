"""
PitchCast FastAPI Backend — Phase 1 (30% Milestone).

Endpoints:
  GET  /                            Interactive offline-ready Phase 1 preview dashboard
  GET  /api/health                  Service & artifact health check
  GET  /api/venues                  List & filter 18 venues in the Soil Knowledge Base
  GET  /api/venues/{venue_id}       Full venue soil profile
  GET  /api/venues/{venue_id}/weather  Live Open-Meteo telemetry (with offline fallback)
  POST /api/features/compute        Live atmospheric vs soil physics feature engineering
  POST /api/predict/baseline        Phase 1 baseline swing & bounce prediction
  GET  /api/dataset/summary         Fused dataset stats, split info, baseline metrics & charts
  GET  /api/figures/{filename}      Serve generated EDA / evaluation PNG charts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from backend.app.config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    DATASET_SUMMARY_PATH,
    FUSED_DATASET_PATH,
    PHASE_LABEL,
    REPORTS_FIGURES_DIR,
)
from backend.app.schemas import (
    BaselinePredictionResponse,
    DatasetSummaryResponse,
    EngineeredFeaturesResponse,
    SimulationInput,
    VenueSoilProfile,
    WeatherTelemetry,
)
from backend.app.services.predictor import compute_features_and_predict
from backend.app.services.venue_store import (
    get_soil_types,
    get_venue,
    list_venues,
)
from backend.app.services.weather_client import fetch_live_weather, get_offline_snapshot

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="PitchCast API",
    description=(
        "ML-Based Cricket Pitch Behavior Predictor — Phase 1 (30% Milestone). "
        "Provides Venue Soil Knowledge Base, Open-Meteo weather integration, "
        "domain-driven atmospheric/soil feature engineering, and baseline swing/bounce predictions."
    ),
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_weather(venue: Dict, sim: SimulationInput, live: bool = True) -> Dict:
    base_weather = (
        fetch_live_weather(venue, allow_fallback=True)
        if live
        else get_offline_snapshot(venue["venue_id"], "Manual override / offline mode.")
    )
    overrides = {
        "temperature_c": sim.temperature_c,
        "dew_point_c": sim.dew_point_c,
        "relative_humidity_pct": sim.relative_humidity_pct,
        "surface_pressure_hpa": sim.surface_pressure_hpa,
        "cloud_cover_pct": sim.cloud_cover_pct,
        "wind_speed_kmh": sim.wind_speed_kmh,
    }
    overridden_any = False
    for key, val in overrides.items():
        if val is not None:
            base_weather[key] = float(val)
            overridden_any = True
    if overridden_any:
        base_weather["source"] = f"{base_weather['source']}+override"
    # Keep physical sanity: dew point cannot exceed air temperature
    if base_weather["dew_point_c"] > base_weather["temperature_c"]:
        base_weather["dew_point_c"] = base_weather["temperature_c"]
    return base_weather


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_preview_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>PitchCast API Running</h1><p>Open <a href='/docs'>/docs</a> for Swagger UI.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "project": "PitchCast: ML-Based Cricket Pitch Behavior Predictor",
        "phase": PHASE_LABEL,
        "artifacts": {
            "fused_dataset_ready": FUSED_DATASET_PATH.exists(),
            "baseline_model_ready": BASELINE_MODEL_PATH.exists(),
            "baseline_metrics_ready": BASELINE_METRICS_PATH.exists(),
        },
        "venues_loaded": len(list_venues()),
        "soil_types": get_soil_types(),
    }


@app.get("/api/venues", response_model=List[VenueSoilProfile])
def get_venues(
    soil_type: Optional[str] = Query(None, description="Filter by soil type, e.g. 'Red Soil'"),
    country: Optional[str] = Query(None, description="Filter by country, e.g. 'India'"),
):
    return list_venues(soil_type=soil_type, country=country)


@app.get("/api/venues/{venue_id}", response_model=VenueSoilProfile)
def get_venue_detail(venue_id: str):
    venue = get_venue(venue_id)
    if not venue:
        raise HTTPException(status_code=404, detail=f"Venue '{venue_id}' not found in Soil Knowledge Base.")
    return venue


@app.get("/api/venues/{venue_id}/weather", response_model=WeatherTelemetry)
def get_venue_weather(
    venue_id: str,
    offline: bool = Query(False, description="Force calibrated offline snapshot for lab demos"),
):
    venue = get_venue(venue_id)
    if not venue:
        raise HTTPException(status_code=404, detail=f"Venue '{venue_id}' not found.")
    if offline:
        return get_offline_snapshot(venue_id, "Offline snapshot explicitly requested.")
    return fetch_live_weather(venue, allow_fallback=True)


@app.post("/api/features/compute", response_model=EngineeredFeaturesResponse)
def compute_features(sim: SimulationInput, live_weather: bool = Query(False)):
    venue = get_venue(sim.venue_id)
    if not venue:
        raise HTTPException(status_code=404, detail=f"Venue '{sim.venue_id}' not found.")
    weather = _resolve_weather(venue, sim, live=live_weather)
    atm, soil, _ = compute_features_and_predict(venue, weather, sim.model_dump())
    return {
        "venue_id": venue["venue_id"],
        "venue_name": venue["name"],
        "soil_type": venue["soil_type"],
        "weather_source": weather["source"],
        "atmospheric_features": atm,
        "soil_surface_features": soil,
        "context_features": {
            "elevation_m": venue["elevation_m"],
            "baseline_swing_index": venue["baseline_swing_index"],
            "baseline_bounce_index": venue["baseline_bounce_index"],
        },
    }


@app.post("/api/predict/baseline", response_model=BaselinePredictionResponse)
def predict_baseline(sim: SimulationInput, live_weather: bool = Query(False)):
    venue = get_venue(sim.venue_id)
    if not venue:
        raise HTTPException(status_code=404, detail=f"Venue '{sim.venue_id}' not found.")
    weather = _resolve_weather(venue, sim, live=live_weather)
    _, _, prediction = compute_features_and_predict(venue, weather, sim.model_dump())
    return prediction


@app.get("/api/dataset/summary", response_model=DatasetSummaryResponse)
def get_dataset_summary():
    figures = sorted(p.name for p in REPORTS_FIGURES_DIR.glob("*.png")) if REPORTS_FIGURES_DIR.exists() else []
    if not DATASET_SUMMARY_PATH.exists():
        return {"phase": PHASE_LABEL, "dataset_exists": False, "available_figures": figures}

    with open(DATASET_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    metrics = None
    if BASELINE_METRICS_PATH.exists():
        with open(BASELINE_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return {
        "phase": PHASE_LABEL,
        "dataset_exists": True,
        "total_records": summary.get("total_records"),
        "venue_count": summary.get("venue_count"),
        "soil_types": summary.get("soil_types"),
        "date_range": summary.get("date_range"),
        "missing_values": summary.get("missing_values"),
        "chronological_split": summary.get("chronological_split"),
        "baseline_metrics": metrics,
        "available_figures": figures,
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str):
    safe_name = Path(filename).name
    target = REPORTS_FIGURES_DIR / safe_name
    if not target.exists() or target.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail=f"Figure '{safe_name}' not found.")
    return FileResponse(target, media_type="image/png")
