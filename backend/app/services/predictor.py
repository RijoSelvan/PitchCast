"""Prediction & feature computation service for PitchCast Phase 1."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Tuple

import joblib
import pandas as pd

from backend.app.config import BASELINE_MODEL_PATH, PHASE_LABEL
from backend.ml.feature_engineering import MODEL_FEATURE_COLUMNS, engineer_all_features


@lru_cache(maxsize=1)
def _load_baseline_bundle() -> Optional[Dict]:
    if not BASELINE_MODEL_PATH.exists():
        return None
    return joblib.load(BASELINE_MODEL_PATH)


def clear_model_cache() -> None:
    _load_baseline_bundle.cache_clear()


def _rate_index(val: float) -> str:
    if val >= 78:
        return "Very High"
    if val >= 64:
        return "High"
    if val >= 48:
        return "Moderate"
    if val >= 32:
        return "Low"
    return "Minimal"


def _build_tactical_summary(swing: float, bounce: float, deterioration: float) -> str:
    parts = []
    if swing >= 68:
        parts.append("Expect pronounced lateral air movement; consider seam-up swing bowlers early.")
    elif swing >= 52:
        parts.append("Noticeable swing window with the newer ball under current atmospheric conditions.")
    else:
        parts.append("Limited atmospheric swing; hitting the deck and surface variation matter more.")

    if bounce >= 74:
        parts.append("Firm, steep bounce favors hard-length pace bowlers and back-foot strokeplay.")
    elif bounce >= 56:
        parts.append("Balanced, predictable carry suitable for both pacers and attacking batters.")
    else:
        parts.append("Lower, slower bounce encourages cutters, cross-seam, and spin bowling.")

    if deterioration >= 0.45:
        parts.append("Elevated surface wear signals increasing uneven bounce and turn.")
    return " ".join(parts)


def compute_features_and_predict(
    venue: Dict,
    weather: Dict,
    match_state: Dict,
) -> Tuple[Dict[str, float], Dict[str, float], Dict]:
    """Compute separated physical feature groups and run Phase 1 baseline prediction."""
    engineered = engineer_all_features(venue, weather, match_state)
    atm = engineered["atmospheric"]
    soil = engineered["soil_surface"]

    bundle = _load_baseline_bundle()
    if bundle is not None:
        combined = {**atm, **soil}
        row_df = pd.DataFrame([[combined[c] for c in MODEL_FEATURE_COLUMNS]], columns=MODEL_FEATURE_COLUMNS)
        pred = bundle["pipeline"].predict(row_df)[0]
        swing_pred = round(float(max(5.0, min(98.0, pred[0]))), 2)
        bounce_pred = round(float(max(5.0, min(98.0, pred[1]))), 2)
        model_name = bundle.get("model_name", "Phase 1 Multi-Output Ridge Regression")
    else:
        # Physics-only fallback if model artifact hasn't been trained yet
        swing_pred = round(0.65 * atm["aerodynamic_swing_index"] + 0.35 * venue["baseline_swing_index"], 2)
        bounce_pred = round(0.60 * soil["soil_bounce_proxy"] + 0.40 * venue["baseline_bounce_index"], 2)
        model_name = "Physics Proxy Fallback (run train_baseline.py)"

    static_swing = float(venue["baseline_swing_index"])
    static_bounce = float(venue["baseline_bounce_index"])

    prediction = {
        "phase": PHASE_LABEL,
        "model_name": model_name,
        "venue_id": venue["venue_id"],
        "venue_name": venue["name"],
        "soil_type": venue["soil_type"],
        "weather_source": weather.get("source", "unknown"),
        "predicted_swing_index": swing_pred,
        "predicted_bounce_index": bounce_pred,
        "static_baseline_swing_index": static_swing,
        "static_baseline_bounce_index": static_bounce,
        "swing_delta_vs_static": round(swing_pred - static_swing, 2),
        "bounce_delta_vs_static": round(bounce_pred - static_bounce, 2),
        "swing_rating": _rate_index(swing_pred),
        "bounce_rating": _rate_index(bounce_pred),
        "tactical_summary": _build_tactical_summary(
            swing_pred, bounce_pred, soil["surface_deterioration_index"]
        ),
        "atmospheric_features": atm,
        "soil_surface_features": soil,
        "next_phase_note": (
            "Phase 2 (40%-70%) upgrades this Ridge baseline to Multi-Output LightGBM & CatBoost "
            "with SHAP atmospheric-vs-soil attribution charts."
        ),
    }
    return atm, soil, prediction
