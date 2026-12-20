"""
Domain-Driven Feature Engineering for PitchCast (Objective 2).

Explicitly separates physical drivers into two distinct groups:
1. Atmospheric / Aerodynamic Features -> govern lateral SWING potential.
2. Soil / Surface Mechanics Features  -> govern vertical BOUNCE & SEAM movement.

Physics references:
- Magnus-Tetens saturation vapor pressure approximation for air density.
- Ideal gas law for moist air: rho = P_d / (R_d * T) + P_v / (R_v * T).
- Ball age swing curve: conventional swing peaks early (0-20 overs),
  reverse swing emerges for roughened older balls (>45 overs) in dry/dense conditions.
"""

from __future__ import annotations

import math
from typing import Dict

# Physical constants
R_DRY_AIR = 287.058       # J / (kg * K)
R_WATER_VAPOR = 461.495   # J / (kg * K)

# Explicit feature groups used by both Phase 1 baseline and Phase 2 LightGBM/CatBoost + SHAP
ATMOSPHERIC_FEATURE_NAMES = [
    "temperature_c",
    "dew_point_c",
    "dew_point_spread_c",
    "relative_humidity_pct",
    "surface_pressure_hpa",
    "air_density_kg_m3",
    "vapor_pressure_hpa",
    "cloud_cover_pct",
    "wind_speed_kmh",
    "ball_age_overs",
    "conventional_swing_potential",
    "reverse_swing_potential",
    "aerodynamic_swing_index",
]

SOIL_SURFACE_FEATURE_NAMES = [
    "clay_pct",
    "silt_pct",
    "sand_pct",
    "plasticity_index",
    "drainage_rating",
    "grass_cover_pct",
    "pitch_moisture_pct",
    "match_day",
    "innings",
    "overs_bowled",
    "surface_deterioration_index",
    "moisture_retention_ratio",
    "soil_bounce_proxy",
    "seam_grip_index",
]

MODEL_FEATURE_COLUMNS = ATMOSPHERIC_FEATURE_NAMES + SOIL_SURFACE_FEATURE_NAMES


def saturation_vapor_pressure_hpa(temp_c: float) -> float:
    """Magnus-Tetens equation for saturation vapor pressure (hPa)."""
    return 6.1078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def compute_air_density_kg_m3(
    temp_c: float,
    relative_humidity_pct: float,
    surface_pressure_hpa: float,
) -> float:
    """
    Moist air density using the ideal gas law (kg/m^3).
    Higher air density increases aerodynamic force magnitude on the ball.
    """
    temp_k = temp_c + 273.15
    p_total_pa = surface_pressure_hpa * 100.0
    p_sat_pa = saturation_vapor_pressure_hpa(temp_c) * 100.0
    p_vapor_pa = max(0.0, min(1.0, relative_humidity_pct / 100.0)) * p_sat_pa
    p_dry_pa = max(p_total_pa - p_vapor_pa, 1.0)
    return (p_dry_pa / (R_DRY_AIR * temp_k)) + (p_vapor_pa / (R_WATER_VAPOR * temp_k))


def compute_dew_point_spread_c(temp_c: float, dew_point_c: float) -> float:
    """Dew point spread (T - Td). Lower spread indicates near-saturation / damp air."""
    return max(0.0, temp_c - dew_point_c)


def compute_atmospheric_features(
    *,
    temperature_c: float,
    dew_point_c: float,
    relative_humidity_pct: float,
    surface_pressure_hpa: float,
    cloud_cover_pct: float,
    wind_speed_kmh: float,
    ball_age_overs: float,
) -> Dict[str, float]:
    """Compute physically separated atmospheric swing drivers."""
    dew_spread = compute_dew_point_spread_c(temperature_c, dew_point_c)
    vapor_pressure_hpa = (
        max(0.0, min(1.0, relative_humidity_pct / 100.0))
        * saturation_vapor_pressure_hpa(temperature_c)
    )
    air_density = compute_air_density_kg_m3(
        temperature_c, relative_humidity_pct, surface_pressure_hpa
    )

    # Normalized sub-factors [0, 1]
    humidity_factor = max(0.0, min(1.0, (relative_humidity_pct - 20.0) / 75.0))
    spread_factor = max(0.0, min(1.0, 1.0 - (dew_spread / 22.0)))
    cloud_factor = max(0.0, min(1.0, cloud_cover_pct / 100.0))
    # Gentle breeze helps laminar-to-turbulent asymmetry; excessive gale disrupts trajectory
    wind_factor = math.exp(-((wind_speed_kmh - 14.0) ** 2) / (2.0 * (12.0 ** 2)))
    density_factor = max(0.0, min(1.0, (air_density - 1.02) / 0.28))

    # Conventional swing peaks early when seam & shine are intact (0-20 overs)
    ball_conv_decay = math.exp(-ball_age_overs / 22.0)
    # Reverse swing grows after ~40 overs on roughened surface in warmer/drier air
    ball_rev_growth = 1.0 / (1.0 + math.exp(-(ball_age_overs - 48.0) / 9.0))
    dry_warm_factor = max(0.0, min(1.0, (temperature_c - 15.0) / 25.0)) * (1.0 - 0.5 * humidity_factor)

    conventional_potential = (
        0.30 * humidity_factor
        + 0.25 * spread_factor
        + 0.20 * cloud_factor
        + 0.13 * density_factor
        + 0.12 * wind_factor
    ) * (0.45 + 0.55 * ball_conv_decay)

    reverse_potential = ball_rev_growth * (0.45 * dry_warm_factor + 0.35 * density_factor + 0.20 * wind_factor)

    aerodynamic_index = min(100.0, max(0.0, (conventional_potential + 0.55 * reverse_potential) * 100.0))

    return {
        "temperature_c": round(float(temperature_c), 2),
        "dew_point_c": round(float(dew_point_c), 2),
        "dew_point_spread_c": round(float(dew_spread), 2),
        "relative_humidity_pct": round(float(relative_humidity_pct), 2),
        "surface_pressure_hpa": round(float(surface_pressure_hpa), 2),
        "air_density_kg_m3": round(float(air_density), 4),
        "vapor_pressure_hpa": round(float(vapor_pressure_hpa), 2),
        "cloud_cover_pct": round(float(cloud_cover_pct), 2),
        "wind_speed_kmh": round(float(wind_speed_kmh), 2),
        "ball_age_overs": round(float(ball_age_overs), 1),
        "conventional_swing_potential": round(float(conventional_potential), 4),
        "reverse_swing_potential": round(float(reverse_potential), 4),
        "aerodynamic_swing_index": round(float(aerodynamic_index), 2),
    }


def compute_soil_surface_features(
    *,
    clay_pct: float,
    silt_pct: float,
    sand_pct: float,
    plasticity_index: float,
    drainage_rating: float,
    grass_cover_pct: float,
    pitch_moisture_pct: float,
    match_day: int,
    innings: int,
    overs_bowled: float,
) -> Dict[str, float]:
    """Compute physically separated soil & surface bounce/seam drivers."""
    # Cumulative wear progresses across days, innings, and overs bowled
    day_progress = max(0.0, (match_day - 1) / 4.0)
    innings_progress = max(0.0, (innings - 1) / 3.0)
    overs_progress = min(1.0, overs_bowled / 120.0)

    # Low grass + lower moisture + higher plasticity amplify cracking & wear
    dryness_factor = 1.0 - max(0.0, min(1.0, pitch_moisture_pct / 70.0))
    exposed_soil = 1.0 - max(0.0, min(1.0, grass_cover_pct / 100.0))
    crack_tendency = max(0.0, min(1.0, plasticity_index / 40.0))

    deterioration_index = (
        (0.42 * day_progress + 0.30 * innings_progress + 0.28 * overs_progress)
        * (0.55 + 0.30 * exposed_soil + 0.15 * dryness_factor)
        * (0.75 + 0.25 * crack_tendency)
    )
    deterioration_index = max(0.0, min(1.0, deterioration_index))

    # Higher clay with lower drainage retains water longer (slowing bounce early if overly wet)
    moisture_retention = (clay_pct / 100.0) * (1.0 - 0.05 * (drainage_rating - 5.0))
    moisture_retention = max(0.05, min(1.0, moisture_retention))

    # Optimal firmness bounce: clay boosts restitution until excess wetness softens turf
    clay_norm = max(0.0, min(1.0, (clay_pct - 20.0) / 48.0))
    plasticity_norm = max(0.0, min(1.0, plasticity_index / 40.0))
    excess_wet_penalty = max(0.0, (pitch_moisture_pct - 34.0) / 55.0)
    wear_bounce_penalty = 0.55 * deterioration_index

    soil_bounce_proxy = (
        0.48 * clay_norm
        + 0.24 * plasticity_norm
        + 0.14 * (drainage_rating / 10.0)
        + 0.14 * (1.0 - excess_wet_penalty)
        - 0.30 * wear_bounce_penalty
    )
    soil_bounce_proxy = max(0.05, min(1.0, soil_bounce_proxy)) * 100.0

    # Seam grip increases with live grass cover, moderate moisture, and early wear
    moisture_optimal_seam = math.exp(-((pitch_moisture_pct - 38.0) ** 2) / (2.0 * (18.0 ** 2)))
    seam_grip_index = (
        0.45 * (grass_cover_pct / 100.0)
        + 0.25 * moisture_optimal_seam
        + 0.18 * (clay_pct / 100.0)
        + 0.12 * (1.0 - 0.4 * deterioration_index)
    )
    seam_grip_index = max(0.0, min(1.0, seam_grip_index)) * 100.0

    return {
        "clay_pct": round(float(clay_pct), 2),
        "silt_pct": round(float(silt_pct), 2),
        "sand_pct": round(float(sand_pct), 2),
        "plasticity_index": round(float(plasticity_index), 2),
        "drainage_rating": round(float(drainage_rating), 2),
        "grass_cover_pct": round(float(grass_cover_pct), 2),
        "pitch_moisture_pct": round(float(pitch_moisture_pct), 2),
        "match_day": int(match_day),
        "innings": int(innings),
        "overs_bowled": round(float(overs_bowled), 1),
        "surface_deterioration_index": round(float(deterioration_index), 4),
        "moisture_retention_ratio": round(float(moisture_retention), 4),
        "soil_bounce_proxy": round(float(soil_bounce_proxy), 2),
        "seam_grip_index": round(float(seam_grip_index), 2),
    }


def engineer_all_features(venue: Dict, weather: Dict, match_state: Dict) -> Dict[str, Dict[str, float]]:
    """Convenience wrapper returning cleanly separated atmospheric & soil feature dicts."""
    atmospheric = compute_atmospheric_features(
        temperature_c=weather["temperature_c"],
        dew_point_c=weather["dew_point_c"],
        relative_humidity_pct=weather["relative_humidity_pct"],
        surface_pressure_hpa=weather["surface_pressure_hpa"],
        cloud_cover_pct=weather["cloud_cover_pct"],
        wind_speed_kmh=weather["wind_speed_kmh"],
        ball_age_overs=match_state.get("ball_age_overs", 4.0),
    )
    soil = compute_soil_surface_features(
        clay_pct=venue["clay_pct"],
        silt_pct=venue["silt_pct"],
        sand_pct=venue["sand_pct"],
        plasticity_index=venue["plasticity_index"],
        drainage_rating=venue["drainage_rating"],
        grass_cover_pct=match_state.get("grass_cover_pct", venue["default_grass_cover_pct"]),
        pitch_moisture_pct=match_state.get("pitch_moisture_pct", venue["default_moisture_pct"]),
        match_day=match_state.get("match_day", 1),
        innings=match_state.get("innings", 1),
        overs_bowled=match_state.get("overs_bowled", 5.0),
    )
    return {"atmospheric": atmospheric, "soil_surface": soil}
