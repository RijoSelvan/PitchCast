"""Central configuration for PitchCast backend and ML pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
DATA_DIR = BACKEND_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CRICSHEET_SAMPLE_DIR = RAW_DATA_DIR / "cricsheet_sample"

VENUES_KB_PATH = RAW_DATA_DIR / "venues_soil_kb.json"
WEATHER_SNAPSHOTS_PATH = RAW_DATA_DIR / "weather_snapshots.json"
FUSED_DATASET_PATH = PROCESSED_DATA_DIR / "pitchcast_fused_dataset.csv"
DATASET_SUMMARY_PATH = PROCESSED_DATA_DIR / "dataset_summary.json"

ML_ARTIFACTS_DIR = BACKEND_DIR / "ml" / "artifacts"
BASELINE_MODEL_PATH = ML_ARTIFACTS_DIR / "phase1_baseline_ridge.joblib"
BASELINE_METRICS_PATH = ML_ARTIFACTS_DIR / "phase1_baseline_metrics.json"
REPORTS_FIGURES_DIR = BACKEND_DIR / "reports" / "figures"

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_TIMEOUT_SEC = 6.0

PHASE_LABEL = "Phase 1 — 30% Milestone (Data Fusion, Feature Engineering & Baseline)"
