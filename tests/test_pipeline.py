"""Automated verification tests for PitchCast Phase 1 (30% Milestone)."""

from backend.app.config import CRICSHEET_SAMPLE_DIR, FUSED_DATASET_PATH
from backend.app.main import (
    get_dataset_summary,
    get_figure,
    get_venue_weather,
    get_venues,
    health_check,
    predict_baseline,
    serve_preview_dashboard,
)
from backend.app.schemas import SimulationInput
from backend.app.services.cricsheet_parser import parse_directory
from backend.ml.feature_engineering import (
    ATMOSPHERIC_FEATURE_NAMES,
    SOIL_SURFACE_FEATURE_NAMES,
    compute_air_density_kg_m3,
    compute_atmospheric_features,
    compute_dew_point_spread_c,
    compute_soil_surface_features,
)
from backend.ml.train_baseline import chronological_split
import pandas as pd


def test_dew_point_spread_and_air_density_physics():
    spread_humid = compute_dew_point_spread_c(20.0, 18.0)
    spread_dry = compute_dew_point_spread_c(35.0, 12.0)
    assert spread_humid < spread_dry

    # Cooler, higher-pressure air should be denser than hot, high-altitude air
    rho_lords = compute_air_density_kg_m3(15.0, 85.0, 1012.0)
    rho_johannesburg = compute_air_density_kg_m3(26.0, 40.0, 830.0)
    assert rho_lords > rho_johannesburg
    assert 1.18 < rho_lords < 1.26
    assert 0.90 < rho_johannesburg < 1.05


def test_feature_group_separation():
    atm = compute_atmospheric_features(
        temperature_c=16.0,
        dew_point_c=13.5,
        relative_humidity_pct=85.0,
        surface_pressure_hpa=1008.0,
        cloud_cover_pct=88.0,
        wind_speed_kmh=14.0,
        ball_age_overs=3.0,
    )
    soil = compute_soil_surface_features(
        clay_pct=60.0,
        silt_pct=22.0,
        sand_pct=18.0,
        plasticity_index=36.0,
        drainage_rating=8.4,
        grass_cover_pct=45.0,
        pitch_moisture_pct=30.0,
        match_day=1,
        innings=1,
        overs_bowled=4.0,
    )
    assert set(ATMOSPHERIC_FEATURE_NAMES) == set(atm.keys())
    assert set(SOIL_SURFACE_FEATURE_NAMES) == set(soil.keys())
    assert set(atm.keys()).isdisjoint(set(soil.keys()))


def test_surface_deterioration_increases_with_days():
    day1 = compute_soil_surface_features(
        clay_pct=50.0, silt_pct=25.0, sand_pct=25.0, plasticity_index=28.0,
        drainage_rating=7.5, grass_cover_pct=40.0, pitch_moisture_pct=36.0,
        match_day=1, innings=1, overs_bowled=5.0,
    )
    day5 = compute_soil_surface_features(
        clay_pct=50.0, silt_pct=25.0, sand_pct=25.0, plasticity_index=28.0,
        drainage_rating=7.5, grass_cover_pct=15.0, pitch_moisture_pct=18.0,
        match_day=5, innings=4, overs_bowled=95.0,
    )
    assert day5["surface_deterioration_index"] > day1["surface_deterioration_index"]
    assert day5["soil_bounce_proxy"] < day1["soil_bounce_proxy"]


def test_cricsheet_sample_parser():
    records = parse_directory(CRICSHEET_SAMPLE_DIR)
    assert len(records) >= 1
    rec = records[0]
    assert rec["venue_name"] == "Lord's Cricket Ground"
    assert 0 <= rec["empirical_swing_index"] <= 100
    assert 0 <= rec["empirical_bounce_index"] <= 100


def test_chronological_split_has_no_leakage():
    assert FUSED_DATASET_PATH.exists(), "Run build_dataset.py before tests."
    df = pd.read_csv(FUSED_DATASET_PATH)
    train_df, test_df = chronological_split(df, train_ratio=0.80)
    assert train_df["match_date"].max() <= test_df["match_date"].min()
    assert len(train_df) + len(test_df) == len(df)


def test_api_endpoints_end_to_end():
    health = health_check()
    assert health["status"] == "ok"
    assert health["venues_loaded"] == 18

    red_venues = get_venues(soil_type="Red Soil", country=None)
    assert len(red_venues) >= 4

    weather = get_venue_weather("lords_london", offline=True)
    assert weather["source"] == "offline-snapshot"

    sim = SimulationInput(
        venue_id="lords_london",
        grass_cover_pct=55,
        pitch_moisture_pct=42,
        match_day=1,
        innings=1,
        overs_bowled=5,
        ball_age_overs=3,
    )
    body = predict_baseline(sim, live_weather=False)
    assert 5 <= body["predicted_swing_index"] <= 98
    assert 5 <= body["predicted_bounce_index"] <= 98

    summary = get_dataset_summary()
    assert summary["dataset_exists"] is True
    assert len(summary["available_figures"]) == 4

    fig_resp = get_figure(summary["available_figures"][0])
    assert fig_resp.media_type == "image/png"

    home = serve_preview_dashboard()
    assert "PitchCast" in home.body.decode("utf-8")
