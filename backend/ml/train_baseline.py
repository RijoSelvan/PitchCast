"""
Phase 1 Baseline Training, Chronological Split & EDA Report Generator.

Compares:
1. Static Venue-Average Baseline (represents conventional Existing System)
2. Multi-Output Ridge Regression Baseline (Phase 1 ML Proof-of-Concept)

Uses a strict CHRONOLOGICAL train/test split (oldest 80% -> train, newest 20% -> test)
to prevent temporal data leakage as specified in the project synopsis.

Note: Multi-Output LightGBM, CatBoost, and SHAP explainability are scheduled
for Phase 2 (40%-70% milestone).
"""

from __future__ import annotations

import json
from typing import Dict, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.config import (
    BASELINE_METRICS_PATH,
    BASELINE_MODEL_PATH,
    DATASET_SUMMARY_PATH,
    FUSED_DATASET_PATH,
    ML_ARTIFACTS_DIR,
    REPORTS_FIGURES_DIR,
)
from backend.ml.build_dataset import build_fused_dataset
from backend.ml.feature_engineering import (
    ATMOSPHERIC_FEATURE_NAMES,
    MODEL_FEATURE_COLUMNS,
    SOIL_SURFACE_FEATURE_NAMES,
)


def chronological_split(df: pd.DataFrame, train_ratio: float = 0.80) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sort by match_date and split without shuffling to prevent temporal leakage."""
    ordered = df.sort_values("match_date").reset_index(drop=True)
    split_idx = int(len(ordered) * train_ratio)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(rmse, 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _generate_eda_figures(df: pd.DataFrame, train_df: pd.DataFrame, test_df: pd.DataFrame, metrics: Dict) -> None:
    """Create 4 crisp evaluation & EDA charts for tomorrow's guide presentation."""
    REPORTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Soil Type vs Bounce Index distribution
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    soil_order = df.groupby("soil_type")["target_bounce_index"].median().sort_values(ascending=False).index
    data_groups = [df.loc[df["soil_type"] == s, "target_bounce_index"].values for s in soil_order]
    bp = ax.boxplot(data_groups, tick_labels=soil_order, patch_artist=True)
    colors = ["#0ea5e9", "#10b981", "#f59e0b", "#6366f1", "#ef4444"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_title("Bounce Index Distribution by Pitch Soil Type (n = 1,800)")
    ax.set_ylabel("Bounce Index (0–100)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(REPORTS_FIGURES_DIR / "01_bounce_by_soil_type.png")
    plt.close(fig)

    # 2. Atmospheric Swing Drivers: Dew Point Spread vs Swing Index
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    sample = df.sample(min(600, len(df)), random_state=42)
    sc = ax.scatter(
        sample["dew_point_spread_c"],
        sample["target_swing_index"],
        c=sample["relative_humidity_pct"],
        cmap="viridis",
        alpha=0.72,
        s=26,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Relative Humidity (%)")
    ax.set_title("Atmospheric Physics: Dew Point Spread vs Swing Index")
    ax.set_xlabel("Dew Point Spread: T - Td (°C)  [Lower = Damper Air]")
    ax.set_ylabel("Swing Index (0–100)")
    fig.tight_layout()
    fig.savefig(REPORTS_FIGURES_DIR / "02_dew_spread_vs_swing.png")
    plt.close(fig)

    # 3. Feature Group Correlation Heatmap (Selected Key Atmospheric + Soil Features)
    key_cols = [
        "relative_humidity_pct",
        "dew_point_spread_c",
        "cloud_cover_pct",
        "air_density_kg_m3",
        "aerodynamic_swing_index",
        "clay_pct",
        "plasticity_index",
        "grass_cover_pct",
        "surface_deterioration_index",
        "soil_bounce_proxy",
        "target_swing_index",
        "target_bounce_index",
    ]
    corr = df[key_cols].corr()
    fig, ax = plt.subplots(figsize=(9.0, 7.2))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = [c.replace("_", " ").replace(" pct", " %").title() for c in key_cols]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(key_cols)):
        for j in range(len(key_cols)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="#111827")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Physical Feature Separation: Atmospheric vs Soil Correlations")
    fig.tight_layout()
    fig.savefig(REPORTS_FIGURES_DIR / "03_feature_correlation_matrix.png")
    plt.close(fig)

    # 4. Chronological Split & Baseline Comparison Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    labels_cmp = ["Static Venue\nBaseline", "Phase 1 Ridge\nMulti-Output"]
    swing_rmse = [metrics["static_venue_baseline"]["swing"]["rmse"], metrics["phase1_ridge_baseline"]["swing"]["rmse"]]
    bounce_rmse = [metrics["static_venue_baseline"]["bounce"]["rmse"], metrics["phase1_ridge_baseline"]["bounce"]["rmse"]]

    x = np.arange(len(labels_cmp))
    w = 0.34
    b1 = ax1.bar(x - w / 2, swing_rmse, w, label="Swing RMSE", color="#0284c7")
    b2 = ax1.bar(x + w / 2, bounce_rmse, w, label="Bounce RMSE", color="#059669")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_cmp)
    ax1.set_ylabel("RMSE (Lower is Better)")
    ax1.set_ylim(0, max(swing_rmse + bounce_rmse) * 1.18)
    ax1.set_title("Test-Set Error: Static vs Phase 1 ML")
    ax1.legend()

    # Right panel: timeline split visualization
    monthly_counts = df.assign(month=pd.to_datetime(df["match_date"]).dt.to_period("M").dt.to_timestamp())
    cutoff = pd.to_datetime(test_df["match_date"].min())
    tr_m = monthly_counts[monthly_counts["match_date"] < test_df["match_date"].min()].groupby("month").size()
    te_m = monthly_counts[monthly_counts["match_date"] >= test_df["match_date"].min()].groupby("month").size()
    ax2.plot(tr_m.index, tr_m.values, color="#2563eb", linewidth=1.6, label=f"Train ({len(train_df)})")
    ax2.plot(te_m.index, te_m.values, color="#f97316", linewidth=1.6, label=f"Test ({len(test_df)})")
    ax2.axvline(cutoff, color="#dc2626", linestyle="--", linewidth=1.2, label="Chronological Cutoff")
    ax2.set_title("Leak-Free Chronological Train/Test Split")
    ax2.set_xlabel("Match Date")
    ax2.set_ylabel("Records / Month")
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORTS_FIGURES_DIR / "04_baseline_comparison_and_split.png")
    plt.close(fig)


def train_and_evaluate() -> Dict:
    if not FUSED_DATASET_PATH.exists():
        build_fused_dataset()

    df = pd.read_csv(FUSED_DATASET_PATH)
    train_df, test_df = chronological_split(df, train_ratio=0.80)

    X_train = train_df[MODEL_FEATURE_COLUMNS]
    y_train = train_df[["target_swing_index", "target_bounce_index"]].values
    X_test = test_df[MODEL_FEATURE_COLUMNS]
    y_test = test_df[["target_swing_index", "target_bounce_index"]].values

    # 1. Static Venue-Average Baseline (existing-system benchmark)
    venue_means = (
        train_df.groupby("venue_id")[["target_swing_index", "target_bounce_index"]]
        .mean()
        .to_dict(orient="index")
    )
    global_mean_swing = float(train_df["target_swing_index"].mean())
    global_mean_bounce = float(train_df["target_bounce_index"].mean())
    static_preds = np.array(
        [
            [
                venue_means.get(vid, {}).get("target_swing_index", global_mean_swing),
                venue_means.get(vid, {}).get("target_bounce_index", global_mean_bounce),
            ]
            for vid in test_df["venue_id"]
        ]
    )

    # 2. Phase 1 Multi-Output Ridge Baseline
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", MultiOutputRegressor(Ridge(alpha=1.5))),
        ]
    )
    pipeline.fit(X_train, y_train)
    ridge_preds = np.clip(pipeline.predict(X_test), 5.0, 98.0)

    metrics = {
        "split": {
            "strategy": "Chronological (oldest 80% train / newest 20% test — zero temporal leakage)",
            "train_records": int(len(train_df)),
            "test_records": int(len(test_df)),
            "train_date_range": [str(train_df["match_date"].min()), str(train_df["match_date"].max())],
            "test_date_range": [str(test_df["match_date"].min()), str(test_df["match_date"].max())],
        },
        "feature_groups": {
            "atmospheric_count": len(ATMOSPHERIC_FEATURE_NAMES),
            "soil_surface_count": len(SOIL_SURFACE_FEATURE_NAMES),
            "total_features": len(MODEL_FEATURE_COLUMNS),
        },
        "static_venue_baseline": {
            "swing": _metrics(y_test[:, 0], static_preds[:, 0]),
            "bounce": _metrics(y_test[:, 1], static_preds[:, 1]),
        },
        "phase1_ridge_baseline": {
            "swing": _metrics(y_test[:, 0], ridge_preds[:, 0]),
            "bounce": _metrics(y_test[:, 1], ridge_preds[:, 1]),
        },
    }

    ML_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": MODEL_FEATURE_COLUMNS,
            "model_name": "Phase 1 Multi-Output Ridge Regression",
        },
        BASELINE_MODEL_PATH,
    )
    with open(BASELINE_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    _generate_eda_figures(df, train_df, test_df, metrics)

    # Update dataset summary with split reference if present
    if DATASET_SUMMARY_PATH.exists():
        with open(DATASET_SUMMARY_PATH, "r", encoding="utf-8") as f:
            summary = json.load(f)
        summary["chronological_split"] = metrics["split"]
        with open(DATASET_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return metrics


if __name__ == "__main__":
    result = train_and_evaluate()
    print("[PitchCast] Phase 1 baseline training complete.")
    print(json.dumps(result, indent=2))
