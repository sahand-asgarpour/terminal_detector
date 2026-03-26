"""
Standalone module for building terminal estimation models.
Includes targeted enrichment for training data and model training.
"""

import argparse
import json
import logging
import sys
import time
from typing import Tuple, List, Dict, Optional
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from preprocessing.enrichment_utils import (
    _fetch_terminal_polygon,
    _analyse_infrastructure,
    _clean_service_network,
    SEARCH_RADIUS_DEG,
)

# Constants
CRANE_ESTIMATION_DIR: str = "model_building"
# Columns that may need to be enriched for training terminals.
# Note: total infrastructure lengths (waterway_length, rail_length) 
# and terminal area are used as core model features.
_MULTI_COLS: list[str] = [
    "terminal_area_effective", "total_crane_length",
    "waterway_length_internal", "waterway_length_external",
    "rail_length_internal", "rail_length_external",
]
_FEATURE_SPECS: list[tuple[str, str]] = [
    ("terminal_area_effective", "Terminal Area (m²)"),
    ("total_crane_length", "Total Crane Placement Length (m)"),
    ("waterway_length_internal", "Waterway Length Internal (m)"),
    ("waterway_length_external", "Waterway Length External (m)"),
    ("rail_length_internal", "Rail Length Internal (m)"),
    ("rail_length_external", "Rail Length External (m)"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers for perform_targeted_enrichment
# ---------------------------------------------------------------------------

def _load_cached_geodataframe(
    path: str | Path | None,
    label: str,
) -> gpd.GeoDataFrame | None:
    """
    Load a GeoDataFrame from *path* if the file exists, else return None.

    Parameters
    ----------
    path : str | Path | None
        File path to a GeoJSON / GeoDataFrame-readable file.
    label : str
        Human-readable label used in log messages (e.g. "polygons", "enrichment cache").

    Returns
    -------
    gpd.GeoDataFrame | None
        Loaded GeoDataFrame, or None on failure / missing path.
    """
    if path is None:
        return None

    p = Path(path)
    if not p.exists():
        logger.warning(f"{label} file not found: {p}")
        return None

    try:
        gdf = gpd.read_file(p)
        logger.info(f"Loaded {len(gdf)} cached {label} from {p}")
        return gdf
    except Exception as exc:
        logger.warning(f"Failed to load cached {label} from {p}: {exc}")
        return None


def _try_fill_from_cache(
    df: gpd.GeoDataFrame,
    idx: int,
    row: pd.Series,
    features: list[str],
    cached_row: pd.Series | None,
) -> bool:
    """
    Try to fill missing feature values from a cached row.

    For every feature in *features* that is missing or ≤ 0 in *row*,
    copy the value from *cached_row* (if available and valid).

    Parameters
    ----------
    df : gpd.GeoDataFrame
        DataFrame to update in-place.
    idx : int
        Row index inside *df*.
    row : pd.Series
        Current row values.
    features : list[str]
        Feature column names to check.
    cached_row : pd.Series | None
        Previously-enriched row, or None.

    Returns
    -------
    bool
        True if any feature still needs enrichment via API.
    """
    needs_update = False
    for feat in features:
        val = row.get(feat, 0.0)
        if pd.isna(val) or val <= 0:
            if cached_row is not None and feat in cached_row:
                c_val = cached_row[feat]
                if pd.notna(c_val) and c_val > 0:
                    df.at[idx, feat] = c_val
                else:
                    needs_update = True
            else:
                needs_update = True
    return needs_update


def _enrich_single_terminal(
    df: gpd.GeoDataFrame,
    idx: int,
    row: pd.Series,
    cached_gdf: gpd.GeoDataFrame | None,
) -> None:
    """
    Fetch OSM polygon & infrastructure for one terminal and update *df* in-place.

    Parameters
    ----------
    df : gpd.GeoDataFrame
        DataFrame to update.
    idx : int
        Row index inside *df*.
    row : pd.Series
        Current row values (must have geometry & terminal_name).
    cached_gdf : gpd.GeoDataFrame | None
        Pre-fetched polygon cache (speeds up API calls).
    """
    lat = row.geometry.y
    lon = row.geometry.x
    name = row.get("terminal_name")

    # 1. Fetch polygon
    poly_data = _fetch_terminal_polygon(
        lat, lon, terminal_name=name, cached_gdf=cached_gdf,
    )

    osm_area = 0.0
    if poly_data:
        osm_area = poly_data.get("area_m2", 0.0)
        poly_gdf = gpd.GeoDataFrame([poly_data], crs="EPSG:4326")

        # 2. Infrastructure stats
        infra_stats = _analyse_infrastructure(poly_gdf, lat, lon)
        df.at[idx, "waterway_length"] = infra_stats.get("waterway_length", 0.0)
        df.at[idx, "rail_length"] = infra_stats.get("rail_length", 0.0)
        df.at[idx, "total_crane_length"] = infra_stats.get("total_crane_length", 0.0)

    # 3. Intelligent area — prefer user-supplied over OSM
    input_area = row.get("terminal_area", 0.0)
    if pd.isna(input_area) or input_area <= 0:
        df.at[idx, "terminal_area_effective"] = osm_area
    else:
        df.at[idx, "terminal_area_effective"] = input_area


def _save_cache(df: gpd.GeoDataFrame, cache_path: str | Path | None) -> None:
    """
    Persist the enriched GeoDataFrame to *cache_path* (GeoJSON).

    Parameters
    ----------
    df : gpd.GeoDataFrame
        Enriched DataFrame to save.
    cache_path : str | Path | None
        Destination path. If None the function is a no-op.
    """
    if cache_path is None:
        return
    try:
        df.to_file(cache_path, driver="GeoJSON")
        logger.info(f"Saved enriched data to cache: {cache_path}")
    except Exception as exc:
        logger.error(f"Failed to save enrichment cache to {cache_path}: {exc}")


# ---------------------------------------------------------------------------
# Helpers for build_and_evaluate_models
# ---------------------------------------------------------------------------

def _generate_subfolder_name(feature_cols: list[str]) -> str:
    """
    Map feature column names to short codes and join with underscores.

    Parameters
    ----------
    feature_cols : list[str]
        Feature column names.

    Returns
    -------
    str
        Short folder-friendly name, e.g. ``"quay_rail"``.
    """
    short_names: list[str] = []
    for feat in feature_cols:
        if "area" in feat:
            short_names.append("area")
        elif "quay" in feat:
            short_names.append("quay")
        elif "rail" in feat:
            short_names.append("rail")
        elif "crane" in feat:
            short_names.append("total")
        else:
            short_names.append(feat[:5])
    return "_".join(short_names)


def _prepare_training_data(
    df: gpd.GeoDataFrame,
    feature_cols: list[str],
    target_col: str = "cranes",
) -> tuple[gpd.GeoDataFrame, list[str]] | None:
    """
    Filter and prepare a training DataFrame from *df*.

    Steps:
    1. Keep only rows with ``cranes > 0``.
    2. Ensure ``terminal_area_effective`` exists (fallback to ``terminal_area``).
    3. Fill NaN infra columns with 0.
    4. Drop rows where area is NaN (if area is requested).
    5. Validate minimum sample count.

    Parameters
    ----------
    df : gpd.GeoDataFrame
        Full input DataFrame.
    feature_cols : list[str]
        Requested feature column names.
    crane_col : str
        Name of the crane column.

    Returns
    -------
    tuple[gpd.GeoDataFrame, list[str]] | None
        ``(train_df, available_features)`` or None on failure.
    """
    # Only include terminals where target is known and > 0
    train_df = df[df[target_col].notna() & (df[target_col] > 0)].copy()

    # Effective area fallback
    if "terminal_area_effective" not in train_df.columns:
        if "terminal_area" in train_df.columns:
            train_df["terminal_area_effective"] = train_df["terminal_area"]
        else:
            logger.warning("No area column found for modeling.")
            return None

    # Fill missing numericals with 0
    cols_to_fill = [c for c in feature_cols if c in train_df.columns]
    if cols_to_fill:
        train_df[cols_to_fill] = train_df[cols_to_fill].fillna(0.0)

    # Drop rows where area is missing (if used)
    if "terminal_area_effective" in feature_cols:
        train_df = train_df.dropna(subset=["terminal_area_effective"])

    if len(train_df) < 5:
        logger.warning(f"Insufficient training data: {len(train_df)} terminals.")
        return None

    # Identify available features
    available_features = [c for c in feature_cols if c in train_df.columns]
    if len(available_features) != len(feature_cols):
        missing = set(feature_cols) - set(available_features)
        logger.warning(f"Missing requested features in training data: {missing}")
        if not available_features:
            return None

    return train_df, available_features


def _fit_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    use_log: bool = True,
    use_log_features: bool = True
) -> Tuple[dict, dict, dict]:
    """
    Train models on training set and evaluate on both training and test sets.
    Applies log-transformation to target if use_log=True.
    Applies log-transformation to features if use_log_features=True.

    Returns
    -------
    Tuple[dict, dict, dict]
        ``(metrics, fitted_models, predictions)`` keyed by model name.
        ``metrics`` contains ``training`` and ``validation`` sub-dicts.
    """
    # Optional log transform for target
    y_train_fit = np.log1p(y_train) if use_log else y_train
    
    # Optional log transform for features
    X_train_fit = np.log1p(X_train) if use_log_features else X_train
    X_test_fit = np.log1p(X_test) if use_log_features else X_test

    metrics: dict[str, dict] = {}
    fitted_models: dict[str, tuple] = {}
    preds: dict[str, dict] = {}

    # 1. Linear (Ridge) model
    # RidgeCV automatically finds the best alpha via cross-validation
    lin_pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("regressor", RidgeCV(alphas=np.logspace(-3, 3, 10)))
    ])
    lin_pipe.fit(X_train_fit, y_train_fit)
    
    y_train_pred_raw = lin_pipe.predict(X_train_fit)
    y_test_pred_raw = lin_pipe.predict(X_test_fit)

    # Inverse log transform if needed
    if use_log:
        y_train_pred = np.expm1(y_train_pred_raw)
        y_test_pred = np.expm1(y_test_pred_raw)
    else:
        y_train_pred = y_train_pred_raw
        y_test_pred = y_test_pred_raw
    
    fitted_models["Linear"] = (lin_pipe, None)
    preds["Linear"] = {"train": y_train_pred, "test": y_test_pred}
    
    metrics["Linear"] = {
        "training": {
            "r2": r2_score(y_train, y_train_pred),
            "r2_log": r2_score(np.log1p(y_train), y_train_pred_raw) if use_log else None,
            "mae": mean_absolute_error(y_train, y_train_pred),
            "mse": mean_squared_error(y_train, y_train_pred),
        },
        "validation": {
            "r2": r2_score(y_test, y_test_pred),
            "r2_log": r2_score(np.log1p(y_test), y_test_pred_raw) if use_log else None,
            "mae": mean_absolute_error(y_test, y_test_pred),
            "mse": mean_squared_error(y_test, y_test_pred),
        }
    }

    # 2. Polynomial (degree 2) model
    # Lowered threshold to N=5 to allow models for small groups as requested
    if len(X_train) >= 5:
        poly = PolynomialFeatures(degree=2, include_bias=False)
        poly_pipe = Pipeline([
            ("poly", poly),
            ("scaler", RobustScaler()),
            ("regressor", RidgeCV(alphas=np.logspace(-3, 3, 10)))
        ])
        poly_pipe.fit(X_train_fit, y_train_fit)
        
        y_poly_train_pred_raw = poly_pipe.predict(X_train_fit)
        y_poly_test_pred_raw = poly_pipe.predict(X_test_fit)

        if use_log:
            y_poly_train_pred = np.expm1(y_poly_train_pred_raw)
            y_poly_test_pred = np.expm1(y_poly_test_pred_raw)
        else:
            y_poly_train_pred = y_poly_train_pred_raw
            y_poly_test_pred = y_poly_test_pred_raw
        
        fitted_models["Poly (Deg 2)"] = (poly_pipe, poly)
        preds["Poly (Deg 2)"] = {"train": y_poly_train_pred, "test": y_poly_test_pred}
        
        metrics["Poly (Deg 2)"] = {
            "training": {
                "r2": r2_score(y_train, y_poly_train_pred),
                "r2_log": r2_score(np.log1p(y_train), y_poly_train_pred_raw) if use_log else None,
                "mae": mean_absolute_error(y_train, y_poly_train_pred),
                "mse": mean_squared_error(y_train, y_poly_train_pred),
            },
            "validation": {
                "r2": r2_score(y_test, y_poly_test_pred),
                "r2_log": r2_score(np.log1p(y_test), y_poly_test_pred_raw) if use_log else None,
                "mae": mean_absolute_error(y_test, y_poly_test_pred),
                "mse": mean_squared_error(y_test, y_poly_test_pred),
            }
        }
    else:
        logger.info(f"Skipping Poly (Deg 2) for N={len(X_train)} (threshold=10)")

    return metrics, fitted_models, preds


def _export_metrics(
    metrics: dict[str, dict],
    fitted_models: dict[str, tuple],
    preds: dict[str, dict],
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_cols: list[str],
    output_dir: Path,
    sub_output_dir: Path,
    source_dataset: str = "unknown",
) -> dict:
    """
    Serialize model metrics to JSON and save to *output_dir* and *sub_output_dir*.
    """
    serializable_results: dict = {
        "metadata": {
            "source_dataset": source_dataset,
            "n_train": len(y_train),
            "n_validation": len(y_test),
        }
    }

    for name in metrics:
        m_obj, poly_obj = fitted_models[name]

        if poly_obj:
            names = list(poly_obj.get_feature_names_out(feature_cols))
        else:
            names = feature_cols

        serializable_results[name] = {
            "r2": float(metrics[name]["validation"]["r2"]),
            "training_metrics": metrics[name]["training"],
            "validation_metrics": metrics[name]["validation"],
            "intercept": float(m_obj.named_steps["regressor"].intercept_),
            "coefficients": {
                feat_name: float(coef)
                for feat_name, coef in zip(names, m_obj.named_steps["regressor"].coef_)
            },
        }

    # Save to both directories
    for directory in (output_dir, sub_output_dir):
        with open(directory / "model_metrics.json", "w") as f:
            json.dump(serializable_results, f, indent=4)

    logger.info(f"Model metrics saved to {output_dir / 'model_metrics.json'}")
    return serializable_results


def _plot_model_comparison(
    results: dict[str, float],
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    output_dir: Path,
    sub_output_dir: Path,
) -> None:
    """
    Generate and save an actual-vs-predicted comparison plot for each model.

    Parameters
    ----------
    results : dict[str, float]
        R² scores keyed by model name.
    preds : dict[str, np.ndarray]
        Predictions keyed by model name.
    y : np.ndarray
        True target values.
    output_dir : Path
        Primary output directory.
    sub_output_dir : Path
        Feature-specific sub-directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Comparison: Actual vs Predicted Cranes", fontsize=16)

    for ax, (name, y_pred_vals) in zip(axes.flatten(), preds.items()):
        ax.scatter(y, y_pred_vals, alpha=0.6, edgecolors="k")

        # Identity line
        lims = [min(y.min(), y_pred_vals.min()), max(y.max(), y_pred_vals.max())]
        ax.plot(lims, lims, "r--", alpha=0.7, label="Perfect Fit")

        r2_val = results[name]
        mae_val = mean_absolute_error(y, y_pred_vals)

        ax.set_title(f"{name}\nR²={r2_val:.3f}, MAE={mae_val:.2f}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend()

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    for directory in (output_dir, sub_output_dir):
        fig.savefig(directory / "model_comparison.png", dpi=100)

    plt.close(fig)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def perform_targeted_enrichment(
    df: gpd.GeoDataFrame,
    features_to_enrich: list[str] = None,
    polygon_file: str | Path = None,
    cache_path: str | Path = None
) -> gpd.GeoDataFrame:
    """
    Enrich only the terminals used for training (cranes > 0) with
    necessary features (area, quay, rail) to build the model.

    Parameters
    ----------
    df : gpd.GeoDataFrame
        Input DataFrame.
    features_to_enrich : list[str], optional
        List of columns to ensure exist / enrich.
    polygon_file : str | Path, optional
        Path to a GeoJSON of pre-fetched terminal polygons.
        If provided, speeds up enrichment by avoiding API calls.
    cache_path : str | Path, optional
        Path to save / load the *enriched* dataframe.
        This persists the calculated attributes (quay len, etc.) to disk.

    Returns
    -------
    gpd.GeoDataFrame
        Enriched DataFrame.
    """
    if features_to_enrich is None:
        features_to_enrich = _MULTI_COLS

    # Filter for terminals that have known target (we check both 'cranes' and 'capacity_teu' generally)
    # or just use the target_col logic if we had it here. For now, keep it simple.
    train_mask = (df["cranes"].notna()) & (df["cranes"] > 0)
    if "capacity_teu" in df.columns:
        train_mask |= (df["capacity_teu"].notna()) & (df["capacity_teu"] > 0)

    # Ensure feature columns exist
    for col in features_to_enrich:
        if col not in df.columns:
            df[col] = 0.0

    # Load cached data
    cached_gdf = _load_cached_geodataframe(polygon_file, "polygons")
    enriched_cache_df = _load_cached_geodataframe(cache_path, "enrichment cache")

    logger.info(
        f"Starting targeted enrichment for {train_mask.sum()} training terminals..."
    )

    enriched_count = 0
    for idx, row in df[train_mask].iterrows():
        # Try to resolve from enrichment cache first
        cached_row = None
        if enriched_cache_df is not None:
            match = enriched_cache_df[
                enriched_cache_df["terminal_name"] == row.get("terminal_name")
            ]
            if not match.empty:
                cached_row = match.iloc[0]

        needs_update = _try_fill_from_cache(
            df, idx, row, features_to_enrich, cached_row,
        )
        if not needs_update:
            continue

        # Enrich via OSM API
        _enrich_single_terminal(df, idx, row, cached_gdf)

        enriched_count += 1
        if enriched_count % 5 == 0:
            logger.info(f"Enriched {enriched_count} terminals...")

    logger.info("Targeted enrichment completed.")
    _save_cache(df, cache_path)
    return df


def build_and_evaluate_models(
    df: pd.DataFrame,
    output_dir: Path,
    feature_cols: list[str] = None,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
    target_col: str | None = None,
) -> tuple[dict, dict, list[str]]:
    """
    Train Linear and Polynomial models on enriched data.
    Save metrics and plots to output_dir and a subfolder based on features.

    Parameters
    ----------
    df : gpd.GeoDataFrame
        Input DataFrame with cranes and feature columns.
    output_dir : Path
    Build and evaluate capacity/crane models partitioned by service network groups.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reconstruct rail_total from internal/external parts depending on the region's column naming
    if "railway_internal" in df.columns and "railway_external" in df.columns:
        df["rail_total"] = df["railway_internal"] + df["railway_external"]
    elif "rail_length_internal" in df.columns and "rail_length_external" in df.columns:
        df["rail_total"] = df["rail_length_internal"] + df["rail_length_external"]
    else:
        df["rail_total"] = df.get("rail_length", 0.0)

    # In previous steps, 'rail_length' was overwritten to be purely internal. We explicitly map it.
    df["rail_internal"] = df.get("rail_length", 0.0)
    
    # Ensure waterway_length exists to avoid KeyErrors
    if "waterway_length" not in df.columns:
        df["waterway_length"] = 0.0
        
    df["total_infra_internal"] = df["waterway_length"] + df["rail_internal"]
    df["total_infra_total"] = df["waterway_length"] + df["rail_total"]

    feature_sets = {
        "Detailed_Internal": ["terminal_area_effective", "waterway_length", "rail_internal"],
        "Summed_Internal": ["terminal_area_effective", "total_infra_internal"],
        "Detailed_Total": ["terminal_area_effective", "waterway_length", "rail_total"],
        "Summed_Total": ["terminal_area_effective", "total_infra_total"]
    }
    
    if target_col is None:
        target_col = crane_col if crane_col in df.columns else capacity_col
    logger.info(f"Target column detected as: {target_col}")

    # Identify service network column (support plural from Rhine dataset)
    svc_col = "service_network"
    if svc_col not in df.columns and "service_networks" in df.columns:
        svc_col = "service_networks"
        
    if svc_col in df.columns:
        df["service_group"] = df[svc_col].apply(_clean_service_network)
        df["service_group"] = df["service_group"].fillna("general")
    else:
        df["service_group"] = "general"

    # We will build a set of models per group and feature set
    all_group_metrics = {}
    all_group_models = {}
    
    groups = sorted(df["service_group"].unique())
    # Ensure "Global" is not already a group name to avoid collision
    groups = [g for g in groups if g != "Global"]
    all_groups = list(groups) + ["Global"]

    for group in all_groups:
        if group == "Global":
            group_df = df.copy()
        else:
            group_df = df[df["service_group"] == group].copy()
            
        group_results = {}
        
        for set_name, f_cols in feature_sets.items():
            logger.info(f"--- Group: {group} | Set: {set_name} (n={len(group_df)}) ---")
            
            # Prepare data
            prep_result = _prepare_training_data(group_df, f_cols, target_col=target_col)
            
            if prep_result is None:
                continue
                
            train_df_prep, avail_features = prep_result
            
            # Minimum 5 samples to proceed
            if len(train_df_prep) < 5:
                continue

            # Train/Test Split
            X_all = train_df_prep[avail_features].values.astype(float)
            y_all = train_df_prep[target_col].values.astype(float)
            
            test_size = 0.3 if len(train_df_prep) >= 10 else 2
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y_all, test_size=test_size, random_state=42
            )
            
            # Fit models
            metrics, fitted, preds = _fit_models(X_train, X_test, y_train, y_test, use_log=True, use_log_features=True)
            metrics_nl, fitted_nl, preds_nl = _fit_models(X_train, X_test, y_train, y_test, use_log=False, use_log_features=False)
            
            for k in list(metrics_nl.keys()):
                new_k = f"{k} (No Log)"
                metrics[new_k] = metrics_nl[k]
                fitted[new_k] = fitted_nl[k]
                preds[new_k] = preds_nl[k]
            
            # Prefix model names for serialization
            prefixed_metrics = {f"{set_name}_{k}": v for k, v in metrics.items()}
            prefixed_fitted = {f"{set_name}_{k}": v for k, v in fitted.items()}
            prefixed_preds = {f"{set_name}_{k}": v for k, v in preds.items()}

            group_dir = output_dir / group
            group_dir.mkdir(parents=True, exist_ok=True)
            
            source_name = getattr(df, "_metadata_source", "unknown")
            if source_name == "unknown" and "name" in df.columns:
                 source_name = "provided_dataset"

            serial_res = _export_metrics(
                prefixed_metrics, prefixed_fitted, prefixed_preds, 
                y_train, y_test, avail_features, group_dir, group_dir,
                source_dataset=source_name
            )
            
            if "metadata" in serial_res:
                serial_res.pop("metadata")
            group_results.update(serial_res)
            
            # Plotting
            results_for_plot = {name: metrics[name]["validation"]["r2"] for name in metrics}
            preds_for_plot = {name: preds[name]["test"] for name in preds}
            _plot_model_comparison(results_for_plot, preds_for_plot, y_test, group_dir, group_dir)

        if group_results:
            all_group_metrics[group] = group_results
            all_group_models[group] = (group_results, avail_features)

    # Save summary
    with open(output_dir / "all_models_metrics.json", "w") as f:
        json.dump(all_group_metrics, f, indent=4)

    return all_group_metrics, all_group_models, list(feature_sets.keys())


def main() -> None:
    """CLI entry-point: parse arguments, enrich (optionally), and build models."""
    parser = argparse.ArgumentParser(description="Build specific estimation models.")
    parser.add_argument("input_file", help="Path to input GeoJSON with known cranes")
    parser.add_argument("--output-dir", default=CRANE_ESTIMATION_DIR, help="Output directory")
    parser.add_argument("--enrich", action="store_true", help="Run targeted enrichment before modeling")
    parser.add_argument("--polygons", help="Path to cached OSM polygons GeoJSON (speeds up enrichment)")
    parser.add_argument("--cache", help="Path to save/load enriched attributes (prevents re-fetching)")
    parser.add_argument("--features", help="Comma-separated list of features to use", default=None)
    parser.add_argument("--target-col", default="cranes", help="Target column for modeling (cranes or capacity_teu)")
    parser.add_argument("--capacity-col", default="terminal_cap_teu_per_hr", help="Capacity column name")
    parser.add_argument("--convert-input-capacity", action="store_true", help="Convert yearly capacity to hourly (365d/10h)")

    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return

    df = gpd.read_file(input_path)

    if args.enrich:
        df = perform_targeted_enrichment(df, polygon_file=args.polygons, cache_path=args.cache)

    if args.convert_input_capacity and args.target_col in df.columns:
        logger.info(f"Converting input column '{args.target_col}' to hourly rate (365d/10h)")
        df[args.target_col] = pd.to_numeric(df[args.target_col], errors='coerce') / (365 * 10)

    feats = args.features.split(",") if args.features else None
    results = build_and_evaluate_models(
        df, Path(args.output_dir), 
        feature_cols=feats,
        crane_col=args.target_col if "crane" in args.target_col else "cranes",
        capacity_col=args.target_col if "cap" in args.target_col else args.capacity_col
    )

    # Save the enriched data used for modeling
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    df.to_file(output_path / "enriched_training_data.geojson", driver="GeoJSON")
    logger.info(f"Enriched training data saved to: {output_path / 'enriched_training_data.geojson'}")

    if results:
        group_metrics, _, cols = results
        print(f"\nModeling successful using features: {cols}")
        for group, models in group_metrics.items():
            print(f"\n--- Group: {group} ---")
            for model_name, m_data in models.items():
                if model_name == "metadata":
                    continue
                r2_val = m_data.get("r2", 0)
                r2_log_val = m_data.get("validation_metrics", {}).get("r2_log")
                if r2_log_val is not None:
                    print(f"  {model_name}: R² = {r2_val:.3f} (Log-R² = {r2_log_val:.3f})")
                else:
                    print(f"  {model_name}: R² = {r2_val:.3f}")
    else:
        print("Modeling failed to produce valid results.")


if __name__ == "__main__":
    main()
