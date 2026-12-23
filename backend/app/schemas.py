"""Pydantic schemas for the PitchCast Phase 1 FastAPI backend."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class VenueSoilProfile(BaseModel):
    venue_id: str
    name: str
    city: str
    country: str
    latitude: float
    longitude: float
    elevation_m: float
    soil_type: str
    clay_pct: float
    silt_pct: float
    sand_pct: float
    plasticity_index: float
    drainage_rating: float
    default_grass_cover_pct: float
    default_moisture_pct: float
    baseline_swing_index: float
    baseline_bounce_index: float
    climate_zone: str
    typical_characteristics: str


class WeatherTelemetry(BaseModel):
    venue_id: str
    source: str = Field(description="'open-meteo-live' or 'offline-snapshot'")
    observed_at: str
    temperature_c: float
    dew_point_c: float
    relative_humidity_pct: float
    surface_pressure_hpa: float
    cloud_cover_pct: float
    wind_speed_kmh: float
    wind_direction_deg: float
    precipitation_mm: float = 0.0
    note: Optional[str] = None


class SimulationInput(BaseModel):
    venue_id: str
    # Optional weather overrides (if omitted, live/fallback weather is fetched)
    temperature_c: Optional[float] = Field(None, ge=-5.0, le=55.0)
    dew_point_c: Optional[float] = Field(None, ge=-15.0, le=40.0)
    relative_humidity_pct: Optional[float] = Field(None, ge=5.0, le=100.0)
    surface_pressure_hpa: Optional[float] = Field(None, ge=850.0, le=1060.0)
    cloud_cover_pct: Optional[float] = Field(None, ge=0.0, le=100.0)
    wind_speed_kmh: Optional[float] = Field(None, ge=0.0, le=80.0)
    # Curator / match-state parameters
    grass_cover_pct: float = Field(35.0, ge=0.0, le=100.0)
    pitch_moisture_pct: float = Field(32.0, ge=0.0, le=100.0)
    match_day: int = Field(1, ge=1, le=5)
    innings: int = Field(1, ge=1, le=4)
    overs_bowled: float = Field(5.0, ge=0.0, le=150.0)
    ball_age_overs: float = Field(4.0, ge=0.0, le=80.0)
    match_format: str = Field("TEST", description="TEST, ODI, or T20")


class EngineeredFeaturesResponse(BaseModel):
    venue_id: str
    venue_name: str
    soil_type: str
    weather_source: str
    atmospheric_features: Dict[str, float]
    soil_surface_features: Dict[str, float]
    context_features: Dict[str, float]


class BaselinePredictionResponse(BaseModel):
    phase: str
    model_name: str
    venue_id: str
    venue_name: str
    soil_type: str
    weather_source: str
    predicted_swing_index: float
    predicted_bounce_index: float
    static_baseline_swing_index: float
    static_baseline_bounce_index: float
    swing_delta_vs_static: float
    bounce_delta_vs_static: float
    swing_rating: str
    bounce_rating: str
    tactical_summary: str
    atmospheric_features: Dict[str, float]
    soil_surface_features: Dict[str, float]
    next_phase_note: str


class DatasetSummaryResponse(BaseModel):
    phase: str
    dataset_exists: bool
    total_records: Optional[int] = None
    venue_count: Optional[int] = None
    soil_types: Optional[List[str]] = None
    date_range: Optional[Dict[str, str]] = None
    missing_values: Optional[int] = None
    chronological_split: Optional[Dict[str, object]] = None
    baseline_metrics: Optional[Dict[str, object]] = None
    available_figures: List[str] = []
