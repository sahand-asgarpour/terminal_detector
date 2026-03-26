"""
Comprehensive multi-model training and crane estimation pipeline.

This script performs two major tasks:
  Part 1: Trains 4×2 regression models (4 feature configs × Linear + Poly Deg 2)
           using training_terminals_enriched.geojson and predicts cranes for
           non-training terminals in enriched_terminals.geojson.
  Part 2: Trains a 14-point Port of Rotterdam model using only the 14 PoR
           terminals and predicts cranes similarly.

Both parts generate scientific HTML reports with full methodology documentation.

Usage:
    python preprocessing/run_all_models.py
"""

import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import PolynomialFeatures

from preprocessing.capacity_estimation import estimate_hourly_capacity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
OUTPUT_DIR = ROOT_DIR / "model_building"

# The 4 feature configurations for Part 1
FEATURE_CONFIGS: dict[str, list[str]] = {
    "area_quay_rail_total": [
        "terminal_area_effective",
        "waterway_length",
        "rail_length",
        "total_crane_length",
    ],
    "area_quay_rail": [
        "terminal_area_effective",
        "waterway_length",
        "rail_length",
    ],
    "quay_rail": [
        "waterway_length",
        "rail_length",
    ],
    "total_quay_rail": [
        "total_crane_length",
        "waterway_length",
        "rail_length",
    ],
}

# The 14 Port of Rotterdam terminal names (from the PoR document)
POR_14_NAMES: list[str] = [
    "Rotterdam World Gateway",
    "APM Terminals Maasvlakte",
    "Hutchison Ports ECT Euromax",
    "Rotterdam Container Terminal",
    "APM Terminals Rotterdam",
    "Delta Container Services",
    "Hutchison Ports ECT Delta",
    "Hutchison Ports ECT Delta Barge",
    "Broekman Distriport",
    "Waalhaven Botlek Terminal",
    "CTT Rotterdam",
    "Matrans",
    "Rotterdam Short Sea",
    "Barge Center Waalhaven",
]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _match_por_terminal(name: str) -> bool:
    """Check if a terminal name matches one of the 14 PoR terminals."""
    if not isinstance(name, str):
        return False
    name_lower = name.lower()
    return any(por.lower() in name_lower for por in POR_14_NAMES)


def _safe_to_geojson(gdf: gpd.GeoDataFrame, path: Path) -> None:
    """
    Write a GeoDataFrame to GeoJSON, handling type issues.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        The dataframe to write.
    path : Path
        Output file path.
    """
    out = gdf.copy()
    for col in out.columns:
        if col == "geometry":
            continue
        # Convert int32/int64 -> Python int to avoid pyogrio issues
        if out[col].dtype in ("int32", "int64"):
            out[col] = out[col].astype("Int64")
        # Ensure string columns have no NaN issues
        if out[col].dtype == "object":
            out[col] = out[col].fillna("")
    out.to_file(path, driver="GeoJSON")


def _train_model(
    x: np.ndarray,
    y: np.ndarray,
    model_type: str,
    feature_names: list[str],
) -> dict:
    """
    Train a single regression model and return comprehensive metrics.

    Parameters
    ----------
    x : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Target vector (n_samples,).
    model_type : str
        Either 'Linear' or 'Poly (Deg 2)'.
    feature_names : list[str]
        Names of the input features.

    Returns
    -------
    dict
        Dictionary with model object, metrics, predictions, and metadata.
    """
    if model_type == "Poly (Deg 2)":
        poly = PolynomialFeatures(degree=2)
        x_transformed = poly.fit_transform(x)
        model = LinearRegression()
        model.fit(x_transformed, y)
        y_pred = model.predict(x_transformed)
        coef_names = list(poly.get_feature_names_out(feature_names))
    else:
        poly = None
        x_transformed = x
        model = LinearRegression()
        model.fit(x_transformed, y)
        y_pred = model.predict(x_transformed)
        coef_names = list(feature_names)

    r2 = r2_score(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    mse = mean_squared_error(y, y_pred)
    rmse = math.sqrt(mse)
    n = len(y)
    p = x_transformed.shape[1]
    # Adjusted R² = 1 - (1-R²) * (n-1) / (n-p-1)
    adj_r2 = 1 - (1 - r2) * (n - 1) / max(n - p - 1, 1)

    return {
        "model": model,
        "poly": poly,
        "model_type": model_type,
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
        "n_samples": n,
        "n_features": p,
        "intercept": float(model.intercept_),
        "coefficients": {
            name: float(coef) for name, coef in zip(coef_names, model.coef_)
        },
        "y_pred": y_pred,
        "y_actual": y,
        "feature_names": feature_names,
        "coef_names": coef_names,
    }


def _predict_cranes(
    model_result: dict,
    x_new: np.ndarray,
) -> np.ndarray:
    """
    Predict crane counts using a fitted model.

    Parameters
    ----------
    model_result : dict
        Output from _train_model.
    x_new : np.ndarray
        Feature matrix for prediction.

    Returns
    -------
    np.ndarray
        Predicted crane counts (clipped to >= 1, rounded).
    """
    model = model_result["model"]
    poly = model_result["poly"]

    if poly is not None:
        x_transformed = poly.transform(x_new)
    else:
        x_transformed = x_new

    y_pred = model.predict(x_transformed)
    # Clip to minimum 1 crane and round
    y_pred = np.maximum(y_pred, 1.0)
    y_pred = np.round(y_pred).astype(float)
    return y_pred


def _save_comparison_plot(
    results: dict[str, dict],
    output_path: Path,
    title_prefix: str = "",
) -> None:
    """Save an actual-vs-predicted comparison plot for all models."""
    n_models = len(results)
    cols = min(n_models, 4)
    rows = math.ceil(n_models / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    fig.suptitle(
        f"{title_prefix}Model Comparison: Actual vs Predicted Cranes",
        fontsize=14,
        fontweight="bold",
    )

    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax, (name, res) in zip(axes, results.items()):
        y_act = res["y_actual"]
        y_pred = res["y_pred"]
        ax.scatter(y_act, y_pred, alpha=0.6, edgecolors="k", s=40)

        lims = [
            min(y_act.min(), y_pred.min()) - 1,
            max(y_act.max(), y_pred.max()) + 1,
        ]
        ax.plot(lims, lims, "r--", alpha=0.7, label="Perfect Fit")

        ax.set_title(
            f"{name}\nR²={res['r2']:.3f}  MAE={res['mae']:.2f}",
            fontsize=10,
        )
        ax.set_xlabel("Actual Cranes")
        ax.set_ylabel("Predicted Cranes")
        ax.legend(fontsize=8)

    # Hide unused axes
    for i in range(len(results), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved plot: {output_path}")


# ---------------------------------------------------------------------------
# Part 1: 4×2 Model Training
# ---------------------------------------------------------------------------
def run_part1(
    training_path: Path,
    enriched_path: Path,
    output_dir: Path,
) -> tuple[dict, dict | None]:
    """
    Train 4×2 models and predict cranes for non-training terminals.

    Parameters
    ----------
    training_path : Path
        Path to training_terminals_enriched.geojson.
    enriched_path : Path
        Path to enriched_terminals.geojson.
    output_dir : Path
        Base output directory.

    Returns
    -------
    tuple[dict, dict | None]
        (all_results, best_model_result) or (all_results, None).
    """
    logger.info("=" * 60)
    logger.info("PART 1: 4×2 Model Training")
    logger.info("=" * 60)

    # Load training data
    train_df = gpd.read_file(training_path)
    train_mask = train_df["cranes"].notna() & (train_df["cranes"] > 0)
    train_df = train_df[train_mask].copy()
    logger.info(f"Training terminals: {len(train_df)}")

    y_all = train_df["cranes"].values.astype(float)

    # Store all results keyed by "config_name/model_type"
    all_results: dict[str, dict] = {}

    for config_name, feature_cols in FEATURE_CONFIGS.items():
        logger.info(f"\n--- Config: {config_name} ---")

        # Ensure subfolder exists without overwriting
        sub_dir = output_dir / config_name
        if sub_dir.exists():
            # Append timestamp to avoid overwriting
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sub_dir = output_dir / f"{config_name}_{timestamp}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        # Prepare feature matrix (fill NaN/missing with 0)
        available = [c for c in feature_cols if c in train_df.columns]
        if not available:
            logger.warning(f"No features available for {config_name}, skipping.")
            continue

        x = train_df[available].fillna(0.0).values.astype(float)
        y = y_all.copy()

        config_results: dict[str, dict] = {}

        for model_type in ["Linear", "Poly (Deg 2)"]:
            key = f"{config_name}/{model_type}"
            logger.info(f"Training: {key}  (n={len(y)}, features={available})")

            result = _train_model(x, y, model_type, available)
            result["config_name"] = config_name
            result["subfolder"] = str(sub_dir)
            all_results[key] = result
            config_results[model_type] = result

            logger.info(
                f"  R²={result['r2']:.4f}  Adj.R²={result['adj_r2']:.4f}  "
                f"MAE={result['mae']:.2f}  RMSE={result['rmse']:.2f}"
            )

        # Save metrics JSON per subfolder
        metrics_json = {}
        for model_type, res in config_results.items():
            metrics_json[model_type] = {
                "r2": res["r2"],
                "adj_r2": res["adj_r2"],
                "mae": res["mae"],
                "mse": res["mse"],
                "rmse": res["rmse"],
                "n_samples": res["n_samples"],
                "intercept": res["intercept"],
                "coefficients": res["coefficients"],
            }

        with open(sub_dir / "model_metrics.json", "w") as f:
            json.dump(metrics_json, f, indent=4)

        # Save comparison plot per subfolder
        _save_comparison_plot(
            config_results,
            sub_dir / "model_comparison.png",
            title_prefix=f"{config_name}: ",
        )

    if not all_results:
        logger.error("No models were trained.")
        return {}, None

    # Find best model by R²
    best_key = max(all_results, key=lambda k: all_results[k]["r2"])
    best_result = all_results[best_key]
    logger.info(f"\nBest model: {best_key}  (R²={best_result['r2']:.4f})")

    # Save combined metrics to root output
    combined_metrics = {}
    for key, res in all_results.items():
        combined_metrics[key] = {
            "r2": res["r2"],
            "adj_r2": res["adj_r2"],
            "mae": res["mae"],
            "mse": res["mse"],
            "rmse": res["rmse"],
            "n_samples": res["n_samples"],
            "intercept": res["intercept"],
            "coefficients": res["coefficients"],
        }
    combined_metrics["_best_model"] = best_key

    with open(output_dir / "all_models_metrics.json", "w") as f:
        json.dump(combined_metrics, f, indent=4)

    # --- Prediction ---
    logger.info("\n--- Predicting cranes for non-training terminals ---")
    enriched_df = gpd.read_file(enriched_path)

    # Identify prediction targets:
    # Exclude training data (crane_number_given == 1)
    # Exclude data with given capacity (capacity_given == 1)
    # Predict for everything else.
    
    pred_features = best_result["feature_names"]
    logger.info(f"Best model features: {pred_features}")

    predicted_count = 0
    for idx in enriched_df.index:
        row = enriched_df.loc[idx]
        
        # User Rule: Exclude training data
        if row.get("crane_number_given", 0) == 1:
            continue
            
        # User Rule: Exclude data that have given capacity
        if row.get("capacity_given", 0) == 1:
            continue
        # Check if at least area and one quay length exist
        area_val = row.get("terminal_area_effective", 0.0)
        quay_val = row.get("waterway_length", 0.0)
        if pd.isna(area_val):
            area_val = 0.0
        if pd.isna(quay_val):
            quay_val = 0.0

        # Build feature vector
        x_vals = []
        has_features = False
        for feat in pred_features:
            val = row.get(feat, 0.0)
            if pd.isna(val):
                val = 0.0
            x_vals.append(val)
            if val > 0:
                has_features = True

        if not has_features:
            continue

        x_new = np.array([x_vals])
        pred_cranes = _predict_cranes(best_result, x_new)[0]

        enriched_df.at[idx, "cranes"] = pred_cranes
        enriched_df.at[idx, "crane_calculation_method"] = f"4x2_best_{best_key}"

        # Update capacities
        caps = estimate_hourly_capacity(pred_cranes)
        enriched_df.at[idx, "terminal_cap_teu_per_hr"] = caps[
            "terminal_cap_teu_per_hr"
        ]
        enriched_df.at[idx, "terminal_cap_ton_per_hr"] = caps[
            "terminal_cap_ton_per_hr"
        ]
        predicted_count += 1

    logger.info(f"Predicted cranes for {predicted_count} terminals")

    # Save updated enriched_terminals
    out_path = ROOT_DIR / "enriched_terminals_4x2_model.geojson"
    _safe_to_geojson(enriched_df, out_path)
    logger.info(f"Saved predictions to: {out_path}")

    return all_results, best_result


# ---------------------------------------------------------------------------
# Part 2: 14-Point PoR Model Training
# ---------------------------------------------------------------------------
def run_part2(
    training_path: Path,
    enriched_path: Path,
    output_dir: Path,
) -> tuple[dict, dict | None]:
    """
    Train models using only the 14 PoR terminals and predict cranes.

    Parameters
    ----------
    training_path : Path
        Path to training_terminals_enriched.geojson.
    enriched_path : Path
        Path to enriched_terminals.geojson.
    output_dir : Path
        Base output directory.

    Returns
    -------
    tuple[dict, dict | None]
        (all_results, best_model_result) or (all_results, None).
    """
    logger.info("\n" + "=" * 60)
    logger.info("PART 2: 14-Point PoR Model Training")
    logger.info("=" * 60)

    # Load training data and filter to 14 PoR terminals
    train_df = gpd.read_file(training_path)
    train_mask = train_df["cranes"].notna() & (train_df["cranes"] > 0)
    train_df = train_df[train_mask].copy()

    por_mask = train_df["terminal_name"].apply(_match_por_terminal)
    por_df = train_df[por_mask].copy()
    logger.info(f"14 PoR terminals matched: {len(por_df)}")
    logger.info("Terminals used:")
    for _, row in por_df.iterrows():
        logger.info(
            f"  {row['terminal_name']}: cranes={row['cranes']}, "
            f"quay={row.get('waterway_length', 0)}, "
            f"area={row.get('terminal_area_effective', 0)}"
        )

    if len(por_df) < 5:
        logger.error("Too few PoR terminals found for modeling.")
        return {}, None

    # Feature config for 14-point: waterway_length + terminal_area_effective
    # (matching the PoR document which provides quay length and plot area)
    feature_cols = ["waterway_length", "terminal_area_effective"]
    available = [c for c in feature_cols if c in por_df.columns]

    x = por_df[available].fillna(0.0).values.astype(float)
    y = por_df["cranes"].values.astype(float)

    # Also train single-feature quay-only model for comparison
    quay_only_x = por_df[["waterway_length"]].fillna(0.0).values.astype(float)

    all_results: dict[str, dict] = {}
    sub_dir = output_dir / "14_point_por"
    if sub_dir.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        sub_dir = output_dir / f"14_point_por_{timestamp}"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Train models with quay + area
    for model_type in ["Linear", "Poly (Deg 2)"]:
        key = f"quay_area/{model_type}"
        result = _train_model(x, y, model_type, available)
        result["config_name"] = "14_point_quay_area"
        result["subfolder"] = str(sub_dir)
        all_results[key] = result
        logger.info(
            f"  {key}: R²={result['r2']:.4f}  Adj.R²={result['adj_r2']:.4f}  "
            f"MAE={result['mae']:.2f}  RMSE={result['rmse']:.2f}"
        )

    # Train quay-only models for comparison
    for model_type in ["Linear", "Poly (Deg 2)"]:
        key = f"quay_only/{model_type}"
        result = _train_model(quay_only_x, y, model_type, ["waterway_length"])
        result["config_name"] = "14_point_quay_only"
        result["subfolder"] = str(sub_dir)
        all_results[key] = result
        logger.info(
            f"  {key}: R²={result['r2']:.4f}  Adj.R²={result['adj_r2']:.4f}  "
            f"MAE={result['mae']:.2f}  RMSE={result['rmse']:.2f}"
        )

    # Save metrics
    metrics_json = {}
    for key, res in all_results.items():
        metrics_json[key] = {
            "r2": res["r2"],
            "adj_r2": res["adj_r2"],
            "mae": res["mae"],
            "mse": res["mse"],
            "rmse": res["rmse"],
            "n_samples": res["n_samples"],
            "intercept": res["intercept"],
            "coefficients": res["coefficients"],
        }

    best_key = max(all_results, key=lambda k: all_results[k]["r2"])
    best_result = all_results[best_key]
    metrics_json["_best_model"] = best_key

    with open(sub_dir / "model_metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=4)

    # Save plot
    _save_comparison_plot(
        all_results,
        sub_dir / "model_comparison.png",
        title_prefix="14-Point PoR: ",
    )

    logger.info(f"\nBest 14-point model: {best_key}  (R²={best_result['r2']:.4f})")

    # --- Prediction ---
    logger.info("\n--- Predicting cranes for non-training terminals (14-point) ---")
    enriched_df = gpd.read_file(enriched_path)

    # Get names of training terminals to exclude
    training_names = set(por_df["terminal_name"].tolist())

    pred_features = best_result["feature_names"]
    predicted_count = 0

    for idx in enriched_df.index:
        row = enriched_df.loc[idx]
        name = row.get("terminal_name", "")

        # Skip training terminals (PoR 14)
        if _match_por_terminal(name):
            continue
            
        # User Rule: Exclude training data (flag)
        if row.get("crane_number_given", 0) == 1:
            continue

        # User Rule: Exclude data that have given capacity
        if row.get("capacity_given", 0) == 1:
            continue

        # Build feature vector
        x_vals = []
        has_features = False
        for feat in pred_features:
            val = row.get(feat, 0.0)
            if pd.isna(val):
                val = 0.0
            x_vals.append(val)
            if val > 0:
                has_features = True

        if not has_features:
            continue

        x_new = np.array([x_vals])
        pred_cranes = _predict_cranes(best_result, x_new)[0]

        enriched_df.at[idx, "cranes"] = pred_cranes
        enriched_df.at[idx, "crane_calculation_method"] = (
            f"14_point_{best_key}"
        )

        caps = estimate_hourly_capacity(pred_cranes)
        enriched_df.at[idx, "terminal_cap_teu_per_hr"] = caps[
            "terminal_cap_teu_per_hr"
        ]
        enriched_df.at[idx, "terminal_cap_ton_per_hr"] = caps[
            "terminal_cap_ton_per_hr"
        ]
        predicted_count += 1

    logger.info(f"Predicted cranes for {predicted_count} terminals")

    out_path = ROOT_DIR / "enriched_terminals_14_point_model.geojson"
    _safe_to_geojson(enriched_df, out_path)
    logger.info(f"Saved 14-point predictions to: {out_path}")

    return all_results, best_result


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _generate_report_html(
    part1_results: dict,
    part1_best: dict | None,
    part2_results: dict,
    part2_best: dict | None,
    output_path: Path,
    report_title: str = "Crane Estimation Model Report",
) -> None:
    """
    Generate a comprehensive scientific HTML report.

    Parameters
    ----------
    part1_results : dict
        All 4×2 model results.
    part1_best : dict or None
        Best model from Part 1.
    part2_results : dict
        All 14-point model results.
    part2_best : dict or None
        Best model from Part 2.
    output_path : Path
        Where to save the HTML file.
    report_title : str
        Title for the report.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # --- Build the Part 1 results table ---
    part1_table_rows = ""
    for key, res in sorted(part1_results.items(), key=lambda x: -x[1]["r2"]):
        is_best = "★ " if part1_best and key == f"{res.get('config_name', '')}/{res['model_type']}" else ""
        # Check if this is the best
        best_marker = ""
        if part1_best and abs(res["r2"] - part1_best["r2"]) < 1e-9 and res["model_type"] == part1_best["model_type"]:
            best_marker = ' style="background-color: #d4edda; font-weight: bold;"'

        part1_table_rows += f"""
        <tr{best_marker}>
            <td>{key}</td>
            <td>{res['r2']:.4f}</td>
            <td>{res['adj_r2']:.4f}</td>
            <td>{res['mae']:.3f}</td>
            <td>{res['mse']:.3f}</td>
            <td>{res['rmse']:.3f}</td>
            <td>{res['n_samples']}</td>
        </tr>"""

    # --- Build Part 1 coefficient tables ---
    part1_coeff_sections = ""
    for key, res in sorted(part1_results.items(), key=lambda x: -x[1]["r2"]):
        coeff_rows = ""
        for cname, cval in res["coefficients"].items():
            coeff_rows += f"<tr><td>{cname}</td><td>{cval:.8f}</td></tr>\n"
        part1_coeff_sections += f"""
        <div class="model-detail">
            <h4>{key}</h4>
            <p><strong>Intercept:</strong> {res['intercept']:.6f}</p>
            <table class="coef-table">
                <thead><tr><th>Feature</th><th>Coefficient</th></tr></thead>
                <tbody>{coeff_rows}</tbody>
            </table>
        </div>"""

    # --- Build Part 2 results table ---
    part2_table_rows = ""
    for key, res in sorted(part2_results.items(), key=lambda x: -x[1]["r2"]):
        best_marker = ""
        if part2_best and abs(res["r2"] - part2_best["r2"]) < 1e-9 and res["model_type"] == part2_best["model_type"]:
            best_marker = ' style="background-color: #d4edda; font-weight: bold;"'

        part2_table_rows += f"""
        <tr{best_marker}>
            <td>{key}</td>
            <td>{res['r2']:.4f}</td>
            <td>{res['adj_r2']:.4f}</td>
            <td>{res['mae']:.3f}</td>
            <td>{res['mse']:.3f}</td>
            <td>{res['rmse']:.3f}</td>
            <td>{res['n_samples']}</td>
        </tr>"""

    # --- Build Part 2 coefficient tables ---
    part2_coeff_sections = ""
    for key, res in sorted(part2_results.items(), key=lambda x: -x[1]["r2"]):
        coeff_rows = ""
        for cname, cval in res["coefficients"].items():
            coeff_rows += f"<tr><td>{cname}</td><td>{cval:.8f}</td></tr>\n"
        part2_coeff_sections += f"""
        <div class="model-detail">
            <h4>{key}</h4>
            <p><strong>Intercept:</strong> {res['intercept']:.6f}</p>
            <table class="coef-table">
                <thead><tr><th>Feature</th><th>Coefficient</th></tr></thead>
                <tbody>{coeff_rows}</tbody>
            </table>
        </div>"""

    # --- Build the 14 PoR training data table ---
    por_training_rows = ""
    if part2_best:
        for i, (y_act, y_pred) in enumerate(
            zip(part2_best["y_actual"], part2_best["y_pred"])
        ):
            por_training_rows += f"""
            <tr>
                <td>{i + 1}</td>
                <td>{y_act:.0f}</td>
                <td>{y_pred:.1f}</td>
                <td>{abs(y_act - y_pred):.1f}</td>
            </tr>"""

    # Best model formulas
    best_p1_formula = ""
    if part1_best:
        terms = [f"{part1_best['intercept']:.6f}"]
        for name, coef in part1_best["coefficients"].items():
            terms.append(f"({coef:.8f} × {name})")
        best_p1_formula = "Cranes = " + " + ".join(terms)

    best_p2_formula = ""
    if part2_best:
        terms = [f"{part2_best['intercept']:.6f}"]
        for name, coef in part2_best["coefficients"].items():
            terms.append(f"({coef:.8f} × {name})")
        best_p2_formula = "Cranes = " + " + ".join(terms)

    # Pre-compute comparison section values to avoid f-string ternary issues
    p1_r2 = f"{part1_best['r2']:.4f}" if part1_best else "N/A"
    p1_rmse = f"{part1_best['rmse']:.2f}" if part1_best else "N/A"
    p1_model_type = part1_best["model_type"] if part1_best else "N/A"
    p1_feat_str = ", ".join(part1_best["feature_names"]) if part1_best else "N/A"
    p2_r2 = f"{part2_best['r2']:.4f}" if part2_best else "N/A"
    p2_rmse = f"{part2_best['rmse']:.2f}" if part2_best else "N/A"
    p2_model_type = part2_best["model_type"] if part2_best else "N/A"
    p2_feat_str = ", ".join(part2_best["feature_names"]) if part2_best else "N/A"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{report_title}</title>
    <style>
        :root {{
            --primary: #2c3e50;
            --accent: #2980b9;
            --success: #27ae60;
            --bg: #f8f9fa;
            --card-bg: #ffffff;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            color: var(--primary);
            background: var(--bg);
            line-height: 1.6;
            padding: 2rem;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{
            color: var(--primary);
            border-bottom: 3px solid var(--accent);
            padding-bottom: 0.5rem;
            margin-bottom: 1.5rem;
        }}
        h2 {{
            color: var(--accent);
            margin-top: 2rem;
            margin-bottom: 1rem;
            border-left: 4px solid var(--accent);
            padding-left: 0.8rem;
        }}
        h3 {{
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
            color: var(--primary);
        }}
        h4 {{
            margin-top: 1rem;
            color: #555;
        }}
        .card {{
            background: var(--card-bg);
            border-radius: 8px;
            padding: 1.5rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }}
        th, td {{
            padding: 0.6rem 0.8rem;
            text-align: left;
            border-bottom: 1px solid #dee2e6;
        }}
        th {{
            background: var(--primary);
            color: white;
            font-weight: 600;
        }}
        tr:hover {{ background: #f1f3f5; }}
        .best-badge {{
            display: inline-block;
            background: var(--success);
            color: white;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.85rem;
            font-weight: bold;
        }}
        .formula {{
            background: #eef;
            border: 1px solid #ccd;
            border-radius: 4px;
            padding: 0.8rem;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            overflow-x: auto;
            white-space: pre-wrap;
            word-break: break-all;
        }}
        .model-detail {{
            margin: 1rem 0;
            padding: 1rem;
            background: #f8f8ff;
            border-radius: 6px;
            border-left: 3px solid var(--accent);
        }}
        .coef-table {{ width: auto; min-width: 300px; }}
        .coef-table th {{ background: #34495e; }}
        .section {{ margin-bottom: 2rem; }}
        .timestamp {{ color: #888; font-size: 0.85rem; }}
        ul {{ margin-left: 1.5rem; margin-bottom: 1rem; }}
        li {{ margin-bottom: 0.3rem; }}
        .highlight {{ background: #fffbe6; padding: 1rem; border-radius: 6px; border: 1px solid #ffe58f; margin: 1rem 0; }}
        img {{ max-width: 100%; height: auto; border-radius: 6px; margin: 1rem 0; }}
        .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }}
        @media (max-width: 768px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
    </style>
</head>
<body>
<div class="container">

<h1>{report_title}</h1>
<p class="timestamp">Generated: {timestamp}</p>

<!-- ====================================================== -->
<h2>1. Introduction &amp; Methodology</h2>
<div class="card">
    <h3>1.1 Objective</h3>
    <p>This report presents the results of regression-based crane count estimation
    for container terminals along the Rhine-Rotterdam corridor. Two modelling
    approaches are compared:</p>
    <ul>
        <li><strong>Part 1 (4×2 Models):</strong> 42 terminals with known crane
        counts are used to train 8 regression models (4 feature configurations
        × 2 model types: Linear and Polynomial Degree 2).</li>
        <li><strong>Part 2 (14-Point PoR Model):</strong> Only the 14 terminals
        from the official <em>Container Terminals and Depots in the Rotterdam
        Port Area</em> document (Port of Rotterdam Authority) are used as
        training data.</li>
    </ul>

    <h3>1.2 Data Sources</h3>
    <h4>Training Data Quality</h4>
    <p>Among the training terminals, the <strong>14 Port of Rotterdam (PoR)
    terminals</strong> have the most accurate data:</p>
    <ul>
        <li><strong>Quay length</strong> and <strong>terminal area (Plot)</strong>
        for these 13–14 terminals come directly from the official
        <em>"Container Terminals and Depots in the Rotterdam Port Area"</em>
        document published by the Port of Rotterdam (PoR) Authority. These
        values are highly reliable as they represent surveyed infrastructure
        data from the port operator.</li>
        <li><strong>Crane counts</strong> for these terminals are also sourced
        from the same PoR document and considered ground truth.</li>
    </ul>
    <p>The remaining training terminals (non-PoR) have their physical
    attributes extracted from <strong>OpenStreetMap (OSM)</strong> via the
    Overpass API. While OSM data is community-maintained and generally
    accurate for major infrastructure, it may have:</p>
    <ul>
        <li>Incomplete or outdated polygon boundaries</li>
        <li>Missing infrastructure elements (quay walls, rail lines)</li>
        <li>Boundary approximations that affect computed lengths and areas</li>
    </ul>

    <h3>1.3 Feature Extraction Process</h3>
    <ol>
        <li><strong>Terminal Polygon Retrieval:</strong> For each terminal, the
        nearest OSM polygon tagged as <code>landuse=industrial</code>,
        <code>man_made=quay</code>, or similar terminal-related tags is
        retrieved within a search radius of ±0.01° (~1.1 km).</li>
        <li><strong>Terminal Area (<code>terminal_area_effective</code>):</strong>
        If an official area value exists (e.g., from the PoR document or ETIS
        database), it is used directly. Otherwise, the area of the OSM polygon
        (projected to UTM for accurate m² calculation) is used.</li>
        <li><strong>Quay Length (<code>waterway_length</code>):</strong> OSM line
        features tagged <code>man_made=quay</code> or waterway-adjacent
        industrial boundaries within the terminal polygon are identified.
        Their total length (in metres) is computed in a projected CRS.</li>
        <li><strong>Rail Length (<code>rail_length</code>):</strong> OSM rail
        lines (<code>railway=rail</code>) intersecting the terminal polygon
        are clipped and their in-polygon length summed.</li>
        <li><strong>Total Crane Length (<code>total_crane_length</code>):</strong>
        Defined as <code>waterway_length + rail_length</code>, representing the
        total length along which cranes can potentially be placed (quay-side
        for ship-to-shore cranes, rail-side for rail-mounted gantry cranes).</li>
    </ol>

    <h3>1.4 Modelling Approach</h3>
    <ul>
        <li><strong>Linear Regression:</strong> <code>y = β₀ + β₁x₁ + β₂x₂ + …</code></li>
        <li><strong>Polynomial Regression (Degree 2):</strong>
        <code>y = β₀ + β₁x₁ + β₂x₂ + β₃x₁² + β₄x₂² + β₅x₁x₂ + …</code></li>
    </ul>
    <p>Models are fitted using Ordinary Least Squares (OLS) via scikit-learn's
    <code>LinearRegression</code>. Polynomial features are generated using
    <code>PolynomialFeatures(degree=2)</code>.</p>

    <h3>1.5 Assumptions</h3>
    <ul>
        <li>Crane count is a function of physical terminal dimensions.</li>
        <li>The relationship between features and crane count can be approximated
        by a linear or low-degree polynomial function.</li>
        <li>Training terminals are representative of the broader population.</li>
        <li>Missing feature values (e.g., zero quay length for inland rail-only
        terminals) are treated as zero in the regression.</li>
        <li>Predicted crane counts are rounded to the nearest integer and clipped
        to a minimum of 1.</li>
    </ul>

    <h3>1.6 Capacity Estimation</h3>
    <p>Capacity estimation (TEU/hr and Ton/hr) is updated <strong>only</strong> for
    terminals where crane counts are estimated by the model. The following
    exclusion rules apply:</p>
    <ul>
        <li><strong>Training Data:</strong> Terminals used for training (where
        crane counts are known ground truth) are excluded from updates.</li>
        <li><strong>Given Capacity:</strong> Terminals where capacity is already
        provided (ground truth) are excluded from updates.</li>
        <li><strong>Missing Features:</strong> Terminals lacking essential features
        (e.g., zero Area and Quay length) cannot have cranes estimated, and
        thus no capacity update is performed.</li>
    </ul>
    <p>For the remaining terminals, capacities are derived using:</p>
    <ul>
        <li><strong>TEU/hr</strong> = Predicted Cranes × 30 moves/hr × 1.75 TEU/move</li>
        <li><strong>Ton/hr</strong> = Predicted Cranes × 470 ton/hr/crane</li>
    </ul>
</div>

<!-- ====================================================== -->
<h2>2. Part 1: 4×2 Model Results (42-Terminal Training Set)</h2>
<div class="card">
    <h3>2.1 Model Performance Summary</h3>
    <p>Training set: <strong>42 terminals</strong> with known crane counts from
    <code>training_terminals_enriched.geojson</code>.</p>
    <table>
        <thead>
            <tr>
                <th>Model (Config / Type)</th>
                <th>R²</th>
                <th>Adj. R²</th>
                <th>MAE</th>
                <th>MSE</th>
                <th>RMSE</th>
                <th>n</th>
            </tr>
        </thead>
        <tbody>
            {part1_table_rows}
        </tbody>
    </table>
    <p><span class="best-badge">Best Model</span>
    Highlighted in green: highest R² value.</p>

    <h3>2.2 Best Model Formula (Part 1)</h3>
    <div class="formula">{best_p1_formula if best_p1_formula else "N/A"}</div>

    <h3>2.3 Model Coefficients (All 8 Models)</h3>
    {part1_coeff_sections}
</div>

<!-- ====================================================== -->
<h2>3. Part 2: 14-Point PoR Model Results</h2>
<div class="card">
    <h3>3.1 Training Data</h3>
    <p>Training set: <strong>14 terminals</strong> from the official Port of
    Rotterdam Authority document <em>"Container Terminals and Depots in the
    Rotterdam Port Area"</em>. These terminals have verified quay lengths,
    plot areas, and crane counts from the port operator's records.</p>

    <div class="highlight">
        <strong>Data Quality Note:</strong> The quay lengths and terminal areas
        for these 14 terminals are sourced from the official PoR document and
        represent the most accurate values in the dataset. Crane counts are
        verified ground truth from the same source.
    </div>

    <h3>3.2 Model Performance Summary</h3>
    <table>
        <thead>
            <tr>
                <th>Model (Config / Type)</th>
                <th>R²</th>
                <th>Adj. R²</th>
                <th>MAE</th>
                <th>MSE</th>
                <th>RMSE</th>
                <th>n</th>
            </tr>
        </thead>
        <tbody>
            {part2_table_rows}
        </tbody>
    </table>

    <h3>3.3 Best Model Formula (Part 2)</h3>
    <div class="formula">{best_p2_formula if best_p2_formula else "N/A"}</div>

    <h3>3.4 Training Fit (14-Point Model)</h3>
    <table>
        <thead>
            <tr>
                <th>#</th>
                <th>Actual Cranes</th>
                <th>Predicted Cranes</th>
                <th>|Error|</th>
            </tr>
        </thead>
        <tbody>
            {por_training_rows}
        </tbody>
    </table>

    <h3>3.5 Model Coefficients</h3>
    {part2_coeff_sections}
</div>

<!-- ====================================================== -->
<h2>4. Comparison &amp; Recommendations</h2>
<div class="card">
    <div class="two-col">
        <div>
            <h3>Part 1 (4×2, 42 terminals)</h3>
            <ul>
                <li>Best R²: <strong>{p1_r2}</strong></li>
                <li>Best RMSE: <strong>{p1_rmse}</strong></li>
                <li>Model: <strong>{p1_model_type}</strong></li>
                <li>Features: {p1_feat_str}</li>
            </ul>
        </div>
        <div>
            <h3>Part 2 (14-point PoR)</h3>
            <ul>
                <li>Best R²: <strong>{p2_r2}</strong></li>
                <li>Best RMSE: <strong>{p2_rmse}</strong></li>
                <li>Model: <strong>{p2_model_type}</strong></li>
                <li>Features: {p2_feat_str}</li>
            </ul>
        </div>
    </div>

    <h3>Key Observations</h3>
    <ul>
        <li>The 14-point PoR model uses fewer but higher-quality data points
        with verified measurements from the port authority.</li>
        <li>The 42-terminal model has more data points but includes
        OSM-extracted measurements which may introduce noise.</li>
        <li>Polynomial models may overfit with small sample sizes (especially
        the 14-point model); adjusted R² should be compared alongside R².</li>
        <li>Both models predict crane counts that are rounded to integers
        and clipped to a minimum of 1.</li>
    </ul>
</div>

<!-- ====================================================== -->
<h2>5. Output Files</h2>
<div class="card">
    <table>
        <thead><tr><th>File</th><th>Description</th></tr></thead>
        <tbody>
            <tr><td><code>enriched_terminals_4x2_model.geojson</code></td>
                <td>Terminals with crane predictions from the best 4×2 model</td></tr>
            <tr><td><code>enriched_terminals_14_point_model.geojson</code></td>
                <td>Terminals with crane predictions from the best 14-point model</td></tr>
            <tr><td><code>model_building/all_models_metrics.json</code></td>
                <td>Combined metrics for all 4×2 models</td></tr>
            <tr><td><code>model_building/&lt;subfolder&gt;/</code></td>
                <td>Per-config metrics and comparison plots</td></tr>
        </tbody>
    </table>
</div>

<footer style="margin-top:3rem; padding-top:1rem; border-top:1px solid #ccc; color:#888; font-size:0.85rem;">
    <p>Report generated by <code>run_all_models.py</code> | {timestamp}</p>
</footer>

</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    logger.info(f"Report saved to: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Run the complete multi-model training and prediction pipeline."""
    training_path = ROOT_DIR / "training_terminals_enriched.geojson"
    enriched_path = ROOT_DIR / "enriched_terminals.geojson"

    if not training_path.exists():
        logger.error(f"Training file not found: {training_path}")
        return
    if not enriched_path.exists():
        logger.error(f"Enriched file not found: {enriched_path}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Part 1: 4×2 Models
    part1_results, part1_best = run_part1(
        training_path, enriched_path, OUTPUT_DIR
    )

    # Part 2: 14-Point PoR Model
    part2_results, part2_best = run_part2(
        training_path, enriched_path, OUTPUT_DIR
    )

    # Generate combined report
    _generate_report_html(
        part1_results,
        part1_best,
        part2_results,
        part2_best,
        OUTPUT_DIR / "crane_estimation_report.html",
        report_title="Crane Estimation Regression Analysis",
    )

    # Also update the 14-point report
    _generate_report_html(
        {},  # No Part 1 data for this report
        None,
        part2_results,
        part2_best,
        OUTPUT_DIR / "14_point_estimation_report.html",
        report_title="14-Point Port of Rotterdam Model Report",
    )

    logger.info("\n" + "=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)

    # Print summary
    if part1_best:
        print(f"\nPart 1 Best: R²={part1_best['r2']:.4f}  "
              f"({part1_best['model_type']})")
    if part2_best:
        print(f"Part 2 Best: R²={part2_best['r2']:.4f}  "
              f"({part2_best['model_type']})")


if __name__ == "__main__":
    main()
