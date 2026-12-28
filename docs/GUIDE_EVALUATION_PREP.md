# PitchCast — Tomorrow's Guide Evaluation Prep (30% Milestone)

**Student:** RIJO SR (`KTE25MCA-2047`)  
**Course:** 20MCA246 Main Project  
**Title:** PitchCast: ML-Based Cricket Pitch Behavior Predictor  

---

## 1. 5-Minute Presentation Script (What to Say Step-by-Step)

### Minute 0:00 – 0:45 · Problem & Opening Hook
> "Good morning/afternoon. My project is **PitchCast: ML-Based Cricket Pitch Behavior Predictor**. Currently, pre-match pitch analysis relies on static stadium averages or manual curator inspection, while Hawk-Eye is expensive and only works *after* a delivery is bowled. In cricket physics, **swing** is driven by atmospheric aerodynamics, while **bounce** is driven by pitch soil mechanics. PitchCast separates those two physical systems and predicts both jointly using machine learning."

### Minute 0:45 – 1:45 · What Is Completed for 30% (Phase 1 Scope)
Show the project folder structure and emphasize discipline:
> "For the **30% first evaluation**, I focused on completing the entire foundational pipeline cleanly before moving to advanced tree models and SHAP:
> 1. **Venue Soil Knowledge Base** — 18 international & Indian venues (`Red Soil`, `Black Cotton Clay`, `Alluvial Loam`, `Drop-in High-Clay`, `Clay Loam`) with GPS coordinates, clay/silt/sand %, plasticity index, drainage rating, and elevation.
> 2. **Weather Telemetry Client** — live integration with the free **Open-Meteo API**, plus automatic offline seasonal snapshots so the system degrades gracefully without internet.
> 3. **Cricsheet JSON Parser** — parses ball-by-ball Cricsheet v1.0.0 match logs to derive empirical swing and bounce proxy targets.
> 4. **Domain-Driven Feature Engineering** — **27 engineered features** strictly split into **13 atmospheric swing drivers** (dew point spread, Magnus-Tetens moist air density, conventional vs reverse swing curves) and **14 soil/surface bounce drivers** (surface deterioration index across days/innings/overs, moisture retention ratio, seam grip index).
> 5. **Leak-Free Baseline ML & EDA** — 1,800-row chronological dataset (`2019–2025`, 0 missing values), strict chronological **80/20 split** (`1,440` train / `360` test), baseline comparison, and 4 diagnostic charts.
> 6. **FastAPI Backend & Interactive Preview UI** — 8 REST endpoints with Swagger docs (`/docs`), an offline-ready interactive Phase 1 dashboard, and a React + Vite frontend scaffold ready for Phase 2."

### Minute 1:45 – 3:30 · Live Demo Flow (Show This Exact Order!)
Start the server before your turn:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --port 8000
```
Open **`http://localhost:8000/`**:
1. **Tab 1 — Live Pitch Simulator:**
   - Select **Lord's Cricket Ground** (`Day 1`, Grass `55%`, Moisture `42%`, Ball Age `3`) → click **Run Phase 1 Pitch Prediction**.
     - Point out: **Swing ~80.7 (Very High)** because of high humidity, overcast cloud cover, and small dew point spread; **Bounce ~54.4 (Moderate)** due to moist green clay loam.
   - Switch to **The Gabba** (`Day 1`, Grass `48%`, Moisture `32%`) → Run Prediction.
     - Point out: **Bounce jumps to ~82.7 (Very High)** because of `62%` high-plasticity black cotton clay!
   - Switch to **M. A. Chidambaram Stadium (Chepauk)** and drag sliders to **Day 5, 4th Innings, 95 Overs Bowled, Low Grass (12%), Low Moisture (16%), Ball Age 55**.
     - Point out: **Surface Deterioration Index jumps to ~0.77**, **Bounce drops to ~36 (Low)**, and **reverse swing potential emerges** for the older ball!
2. **Tab 2 — Venue Soil Knowledge Base:**
   - Use the **Soil Type filter** dropdown to show `Red Soil` vs `Black Cotton Clay` vs `Drop-in High-Clay`. Point out clay %, plasticity index, elevation, and drainage rating.
3. **Tab 3 — Data Pipeline, Split & EDA Evaluation:**
   - Show KPI cards: `1,800 records`, `18 venues`, `0 missing values`, `27 engineered features`.
   - Highlight the **Static Venue-Average vs Phase 1 Ridge** table and **4 generated matplotlib charts**:
     - Chart 1 (`Bounce by Soil Type`): proves soil composition separates bounce regimes.
     - Chart 2 (`Dew Point Spread vs Swing`): proves lower spread + high RH elevates swing.
     - Chart 3 (`Correlation Matrix`): proves **clean physical separation** (atmospheric correlates with swing; soil correlates with bounce!).
     - Chart 4 (`RMSE Bar + Chronological Split`): proves leak-free temporal validation and major improvement over static averages.
4. **Open `http://localhost:8000/docs` (30 seconds):**
   - Briefly show the auto-generated **Swagger UI** documenting all REST endpoints cleanly.

### Minute 3:30 – 4:15 · Phase 2 Plan (Next 40% → 70%)
> "For Phase 2, I will:
> 1. Ingest bulk historical **Cricsheet** ball-by-ball archives + **Open-Meteo historical archive** weather into the exact same pipeline.
> 2. Upgrade from the Phase 1 **Ridge baseline** to **Multi-Output LightGBM and CatBoost** with hyperparameter tuning.
> 3. Integrate **SHAP** explanations showing exact percentage contribution of *atmospheric vs soil* features for every prediction.
> 4. Migrate the preview dashboard into the scaffolded **React + Vite** frontend (`frontend/`) with rich interactive SHAP charts."

---

## 2. Exact Numbers to Remember (Cheat Sheet)

| Metric | Static Venue Baseline | Phase 1 Multi-Output Ridge | Improvement |
|---|---:|---:|---:|
| **Swing MAE** | `6.274` | `3.192` | **-49.1%** |
| **Swing RMSE** | `7.867` | `4.059` | **-48.4%** |
| **Swing R²** | `0.7282` | `0.9277` | **+0.1995** |
| **Bounce MAE** | `4.987` | `3.596` | **-27.9%** |
| **Bounce RMSE** | `6.124` | `4.551` | **-25.7%** |
| **Bounce R²** | `0.7801` | `0.8785` | **+0.0984** |

- Dataset: **1,800 records**, **18 stadiums**, **5 soil types**, **0 missing values**
- Chronological split: **Train = 1,440** (`2019-01-06` → `2024-07-18`), **Test = 360** (`2024-07-18` → `2025-12-19`)
- Features: **27 total** (**13 Atmospheric** + **14 Soil/Surface**)

---

## 3. Tough Questions Your Guide Might Ask (and Strong Honest Answers)

**Q1: "Is this real Cricsheet data or synthetic data?"**
> "Our Cricsheet v1.0.0 JSON parser (`cricsheet_parser.py`) and live Open-Meteo API client (`weather_client.py`) are both implemented and verified with automated tests. For the 30% milestone, we used a 1,800-row **physically calibrated dataset** explicitly tagged `calibrated-physics-simulation` alongside our parsed Cricsheet sample so the full pipeline, chronological split, API, and baseline benchmarks are validated end-to-end. In Phase 2, we drop the real multi-year Cricsheet match archives into `data/raw/cricsheet_real/` and plug in Open-Meteo historical archives using the exact same pipeline."

**Q2: "Why did you use Ridge Regression instead of LightGBM/CatBoost now?"**
> "Good ML engineering starts with a simple, interpretable baseline (Ridge) against the existing-system benchmark (static venue averages) before jumping to complex gradient-boosted ensembles. That gives us a verified error floor on a leak-free split so when we train LightGBM and CatBoost in Phase 2, we can prove their non-linear gains rigorously."

**Q3: "What is temporal data leakage and how did you prevent it?"**
> "In cricket, a random `train_test_split` mixes future matches into training and leaks evolving venue trends or pitch patterns into the past. Instead, we sorted all records strictly by `match_date` and used the oldest 80% (`2019–mid-2024`) to train and the newest 20% (`mid-2024–2025`) to test."

**Q4: "How do you physically separate swing and bounce?"**
> "In `feature_engineering.py`, swing features come strictly from atmospheric aerodynamics (`dew_point_spread_c`, Magnus-Tetens `air_density_kg_m3`, `relative_humidity_pct`, `cloud_cover_pct`, `wind_speed_kmh`, plus conventional vs reverse ball-age curves). Bounce features come strictly from soil mechanics (`clay_pct`, `plasticity_index`, `drainage_rating`, `grass_cover_pct`, `pitch_moisture_pct`, and `surface_deterioration_index`). Our automated unit tests even assert the two feature sets are strictly disjoint, and the correlation matrix confirms atmospheric features drive swing while soil features drive bounce."

**Q5: "Your synopsis mentions React — why is the preview UI served from FastAPI?"**
> "The modular React + Vite app is already scaffolded in `frontend/` and proxied to `/api`. For tomorrow's 30% evaluation, FastAPI also serves a zero-dependency offline preview dashboard at `/` so the demo works instantaneously even without internet or Node packages in the lab. In Phase 2, the full dashboard moves cleanly into the React app with SHAP visualization components."

**Q6: "What happens if Open-Meteo internet fails during your live demo?"**
> "Inside `weather_client.py`, the live API call has a 6-second timeout and automatically falls back to calibrated seasonal snapshots (`offline-snapshot`) per stadium, clearly displaying the telemetry source in the UI so the user always knows whether data is live or offline."

---

## 4. Pre-Demo Checklist Tonight
- [ ] Run `.\.venv\Scripts\python.exe -m pytest -v` and confirm **6/6 passed**
- [ ] Start `uvicorn` and open `http://localhost:8000/` to test all 3 tabs
- [ ] Keep `docs/ARCHITECTURE.md` and `Synopsis.pdf` open in a second tab for quick reference
- [ ] Practice switching **Lord's → Gabba → Chepauk Day 5** once so your demo feels effortless!
