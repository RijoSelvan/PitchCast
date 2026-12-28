# PitchCast Architecture & 30% → 100% Roadmap

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    subgraph S1["Source Layer (Phase 1 Done)"]
        V["Venue Soil KB\n(18 Stadiums JSON)"]
        W["Open-Meteo API\n(+ Offline Snapshots)"]
        C["Cricsheet JSON Parser\n(Ball-by-Ball Proxy Targets)"]
    end

    subgraph S2["Data & Physics Layer (Phase 1 Done)"]
        F["Unified Data Fusion\n(1,800 Chronological Records)"]
        FE["Domain Feature Engineering\n13 Atmospheric | 14 Soil/Surface"]
    end

    subgraph S3["Modeling Layer"]
        B["Phase 1: Multi-Output Ridge\nvs Static Venue Baseline (DONE)"]
        M["Phase 2: LightGBM & CatBoost\nMulti-Output + SHAP (NEXT)"]
    end

    subgraph S4["Serving & UI Layer"]
        API["FastAPI Backend\n(/api/* + Swagger /docs) (DONE)"]
        UI1["Offline Preview Dashboard\n(http://localhost:8000/) (DONE)"]
        UI2["React + Vite Full Dashboard\n(frontend/ scaffolded) (NEXT)"]
    end

    V --> F
    W --> F
    C --> F
    F --> FE
    FE --> B
    FE -.-> M
    B --> API
    M -.-> API
    API --> UI1
    API -.-> UI2
```

## 2. Physics-Grounded Feature Engineering (27 Features)

### Group A — Atmospheric / Aerodynamic Swing Drivers (13 features)
| Feature | Formula / Definition | Physical Effect on Swing |
|---|---|---|
| `dew_point_spread_c` | `T - Td` (°C) | Lower spread = near-saturation damp air → stronger swing conditions |
| `vapor_pressure_hpa` | `(RH / 100) × e_s(T)` via Magnus-Tetens | Water vapor partial pressure in boundary layer |
| `air_density_kg_m3` | `P_d / (R_d · T_K) + P_v / (R_v · T_K)` | Denser cool/low-altitude air increases aerodynamic force |
| `conventional_swing_potential` | Weighted RH, spread, cloud, density, wind × early-ball decay | Peaks overs 0–20 when shine & seam are fresh |
| `reverse_swing_potential` | Sigmoid growth (>40 overs) × warm/dry/dense factor | Captures late-innings reverse swing |
| `aerodynamic_swing_index` | Combined normalized aerodynamic swing driver (0–100) | Composite atmospheric predictor |
| Raw meteorological context | `temperature_c`, `dew_point_c`, `relative_humidity_pct`, `surface_pressure_hpa`, `cloud_cover_pct`, `wind_speed_kmh`, `ball_age_overs` | Direct Open-Meteo inputs + ball state |

### Group B — Soil / Surface Mechanics Drivers (14 features)
| Feature | Formula / Definition | Physical Effect on Bounce & Seam |
|---|---|---|
| `clay_pct`, `silt_pct`, `sand_pct` | Venue Soil KB granulometry (%) | High clay = firmer, steeper bounce & slower drying |
| `plasticity_index` | Atterberg PI proxy | Governs swell/shrink & late-match cracking |
| `drainage_rating` | 1–10 stadium sub-air/surface drainage | Controls moisture clearance speed |
| `surface_deterioration_index` | Non-linear wear across day, innings, overs, exposed soil, dryness, PI | Models Day 1 → Day 5 pitch breakup |
| `moisture_retention_ratio` | `(clay% / 100) × (1 - 0.05 × (drainage - 5))` | Higher clay retains water longer |
| `soil_bounce_proxy` | Weighted clay, PI, drainage, excess-moisture penalty, wear penalty | Composite physical bounce index (0–100) |
| `seam_grip_index` | Optimal moisture bell curve + grass cover + clay | Models seam deviation off the turf |
| Match surface state | `grass_cover_pct`, `pitch_moisture_pct`, `match_day`, `innings`, `overs_bowled` | Adjustable curator simulation inputs |

## 3. Data Provenance Note (Academic Transparency)
- **Venue Soil Knowledge Base**: Manually curated agronomic profiles + exact GPS coordinates for 18 major international stadiums across India, England, Australia, South Africa, and New Zealand.
- **Weather Telemetry**: Live integration with the Open-Meteo API (`https://api.open-meteo.com/v1/forecast`) with calibrated offline snapshots for zero-internet demo safety.
- **Match Dataset (Phase 1)**: Cricsheet v1.0.0 parser is built and verified on `sample_match_001.json`. To benchmark the full end-to-end pipeline and leak-free chronological split for Review 1 (30%), 1,800 physically calibrated match-innings records (`2019–2025`) are tagged with `data_origin = "calibrated-physics-simulation"`. In Phase 2, real multi-year Cricsheet archives + Open-Meteo historical telemetry plug straight into the same pipeline.

## 4. Milestone Roadmap
- **Phase 1 — 30% (DONE · Current Evaluation):** Architecture, Venue Soil KB, Open-Meteo client, Cricsheet parser, unified data fusion, 27 domain features, chronological split, EDA plots, Static vs Ridge baseline, FastAPI backend, interactive preview UI, automated tests.
- **Phase 2 — 70% (Next Evaluation):** Bulk real Cricsheet + Open-Meteo historical ingestion, Multi-Output **LightGBM** & **CatBoost** training + hyperparameter tuning, **SHAP** atmospheric-vs-soil force/waterfall plots, full **React + Vite** dashboard migration with interactive Recharts/SVG visualizations.
- **Phase 3 — 100% (Final Submission):** Model ablations & cross-format evaluation (Test vs ODI vs T20), deployment packaging, final report & viva presentation.
