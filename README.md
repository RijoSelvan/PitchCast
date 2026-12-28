# PitchCast: ML-Based Cricket Pitch Behavior Predictor

**Course:** 20MCA246 Main Project  
**Student:** RIJO SR (`KTE25MCA-2047`)  
**Current Status:** **Phase 1 — 30% Milestone Complete** (Data Fusion, Feature Engineering, Baseline ML, FastAPI Backend & Interactive Preview UI)

---

## What Is Built in This 30% Milestone

| Synopsis Objective | Phase 1 Status | Delivered Files |
|---|---|---|
| **1. Multi-Source Data Fusion** | **Done (Core Pipeline)** | `backend/data/raw/venues_soil_kb.json` (18 global venues), `backend/app/services/weather_client.py` (live Open-Meteo API + offline fallback), `backend/app/services/cricsheet_parser.py` (Cricsheet v1.0.0 JSON parser), `backend/ml/build_dataset.py` (1,800-row fused chronological dataset) |
| **2. Domain-Driven Feature Engineering** | **Done** | `backend/ml/feature_engineering.py` — 27 engineered features cleanly separated into **13 Atmospheric (Swing)** and **14 Soil/Surface (Bounce & Seam)** drivers |
| **3. Multi-Output Prediction** | **Baseline Done (30%)** | `backend/ml/train_baseline.py` — Leak-free chronological 80/20 split, Static Venue-Average baseline vs Multi-Output Ridge regression baseline + 4 EDA charts. *(LightGBM & CatBoost scheduled for Phase 2)* |
| **4. SHAP Explainability** | **Planned (Phase 2)** | Feature groups already cleanly separated for plug-in SHAP atmospheric-vs-soil decomposition |
| **5. FastAPI + React Web App** | **API + Preview UI Done** | `backend/app/main.py` (8 REST endpoints + Swagger `/docs`), `backend/app/static/index.html` (offline-ready interactive Phase 1 dashboard), `frontend/` (React + Vite scaffold ready for Phase 2) |

---

## Quick Start (Run Tomorrow's Demo in 30 Seconds)

From the project root (`MAIN PROJECT/`):

```powershell
# 1. Build the fused dataset (already pre-generated, re-run anytime)
.\.venv\Scripts\python.exe -m backend.ml.build_dataset

# 2. Train Phase 1 baseline & generate EDA charts (already pre-generated)
.\.venv\Scripts\python.exe -m backend.ml.train_baseline

# 3. Start the FastAPI server + Interactive Dashboard
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```

Then open in your browser:
- **Interactive Dashboard:** `http://localhost:8000/`
- **Swagger API Documentation:** `http://localhost:8000/docs`

### Run Automated Verification Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Optional: React + Vite Frontend Scaffold (`frontend/`)
For Phase 2 migration to the full React dashboard:
```powershell
cd frontend
npm install
npm run dev
```

## Optional: Plug In Real Cricsheet Matches
Download any Cricsheet JSON match bundle (v1.0.0 format), drop the `.json` files into `backend/data/raw/cricsheet_real/`, and re-run `python -m backend.ml.build_dataset` — the parser automatically ingests them.

## Documentation
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System design, data dictionary, physics equations & 30% → 100% roadmap
- [docs/GUIDE_EVALUATION_PREP.md](docs/GUIDE_EVALUATION_PREP.md) — Step-by-step presentation script, live demo flow & likely guide Q&A
