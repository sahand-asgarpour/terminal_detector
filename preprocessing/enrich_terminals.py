"""
Enrich terminal nodes from geodata (GeoJSON/GeoPackage) with OSM-derived properties.

For each terminal point, queries Overpass API for nearby port/terminal
polygons, matches the best polygon, then computes geometric properties
(area, quay length, rail length).  Finally, analyses the correlation
between crane count and these geometric properties.

Supports **both** traditional cleaned-GeoJSON input *and* node geodata
(GeoPackage / GeoJSON with point features).

Outputs
-------
- Enriched GeoJSON with added OSM columns
- Separate GeoJSON of extracted OSM polygons
- Folium HTML map showing terminals and polygons
- Scatter plots and multivariate regression analysis
"""

import json
import logging
import time
import webbrowser
from pathlib import Path
import sys

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
# import scipy.stats as stats (not used)
from shapely.geometry import Point, Polygon, MultiPolygon, mapping

from terminal_detector.geometry_processor import (
    intersect_terminals_with_infrastructure,
)
from terminal_detector.osm_query import (
    build_waterway_query,
    build_railway_query,
    fetch_osm_data,
)

import warnings
warnings.filterwarnings("ignore")

# sklearn imports for advanced modeling
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from preprocessing.model_building import build_and_evaluate_models, CRANE_ESTIMATION_DIR

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MULTI_COLS: list[str] = [
    "terminal_area_effective", "waterway_length", "rail_length",
    "total_crane_length", "waterway_length_internal", "waterway_length_external",
    "rail_length_internal", "rail_length_external",
]

# Formula constants for capacity estimation (defaults)
MIN_MOVE_CRANE_PER_HR: float = 18.0
MOVE_UNIT_TEU: float = 1.75
CAP_PER_CRANE_TON_PER_HR: float = 470.0 * (18.0 / 30.0)  # Scaled based on move rate

# Buffer around each terminal point (in degrees, ~500 m ≈ 0.005°)
SEARCH_RADIUS_DEG: float = 0.005

# Overpass API endpoint
OVERPASS_URL: str = "https://overpass.kumi.systems/api/interpreter"

# Delay between API calls to avoid rate-limiting (seconds)
API_DELAY: float = 10.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Overpass query helpers
# ---------------------------------------------------------------------------

from preprocessing.enrichment_utils import (
    _build_terminal_around_query,
    _build_enclosing_polygon_query,
    _fetch_terminal_polygon,
    _analyse_infrastructure,
    _fetch_and_measure,
    _clean_service_network,
    load_terminal_nodes,
)


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def _load_input_features(input_path: str) -> tuple[list[dict], dict]:
    """Load terminal features from GeoJSON or GeoPackage input.

    Auto-detects the file format:
    - ``.gpkg`` → load via ``load_terminal_nodes``
    - ``.geojson`` / ``.json`` → load as GeoJSON FeatureCollection

    Parameters
    ----------
    input_path : str
        Path to the input file.

    Returns
    -------
    tuple[list[dict], dict]
        ``(features, source_data)`` where *features* is a list of
        GeoJSON feature dicts and *source_data* is the original
        FeatureCollection (or a synthetic one for gpkg input).
    """
    path: Path = Path(input_path)
    suffix: str = path.suffix.lower()

    if suffix == ".gpkg":
        logger.info(f"Detected GeoPackage input: {path.name}")
        features: list[dict] = load_terminal_nodes(input_path)
        source_data: dict = {
            "type": "FeatureCollection",
            "features": features,
            "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
        }
        return features, source_data

    # Default: GeoJSON / JSON
    with open(input_path, "r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    # Check if it's a FeatureCollection with point features (node input)
    all_features: list[dict] = data.get("features", [])
    if all_features and _is_point_feature_collection(all_features):
        logger.info(f"Detected GeoJSON node input: {path.name}")
    else:
        logger.info(f"Detected standard GeoJSON input: {path.name}")

    return all_features, data


def _is_point_feature_collection(features: list[dict]) -> bool:
    """Check if all features are point geometries.

    Parameters
    ----------
    features : list[dict]
        GeoJSON feature dicts.

    Returns
    -------
    bool
        True if all features have Point geometry.
    """
    return all(
        f.get("geometry", {}).get("type") == "Point"
        for f in features[:5]  # Sample first 5 for efficiency
    )


# ---------------------------------------------------------------------------
# Folium map creation
# ---------------------------------------------------------------------------

def _create_enrichment_map(
    df: pd.DataFrame,
    polygon_records: list[dict],
    features: list[dict],
    output_dir: Path,
) -> None:
    """Create an interactive folium map with terminal points and polygons.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame (one row per terminal).
    polygon_records : list[dict]
        Polygon dicts with geometry, area, etc.
    features : list[dict]
        Original GeoJSON features (for coordinates).
    output_dir : Path
        Directory to save the HTML map.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    centre_lat, centre_lon = _compute_map_centre(features)
    m = folium.Map(location=[centre_lat, centre_lon], zoom_start=8)

    _add_polygon_layer(m, polygon_records)
    _add_point_layer(m, df, features)

    folium.LayerControl().add_to(m)

    map_path: Path = output_dir / "enrichment_map.html"
    m.save(str(map_path))
    logger.info(f"Saved folium map to {map_path}")

    try:
        webbrowser.open(f"file:///{map_path}")
    except Exception:
        pass


def _compute_map_centre(features: list[dict]) -> tuple[float, float]:
    """Compute the geographical centre of a list of point features.

    Parameters
    ----------
    features : list[dict]
        GeoJSON feature dicts with Point geometry.

    Returns
    -------
    tuple[float, float]
        ``(centre_lat, centre_lon)``.
    """
    lats: list[float] = []
    lons: list[float] = []
    for feat in features:
        coords: list = feat["geometry"]["coordinates"]
        lons.append(coords[0])
        lats.append(coords[1])
    return sum(lats) / len(lats), sum(lons) / len(lons)


def _add_polygon_layer(
    m: folium.Map,
    polygon_records: list[dict],
) -> None:
    """Add OSM polygon overlays to a folium map.

    Parameters
    ----------
    m : folium.Map
        Folium map to modify.
    polygon_records : list[dict]
        Polygon record dicts.
    """
    polygon_layer = folium.FeatureGroup(name="OSM Terminal Polygons")
    for record in polygon_records:
        geom = record["geometry"]
        if geom is None:
            continue
        geojson_geom: dict = mapping(geom)
        popup_html: str = (
            f"<b>{record['terminal_name']}</b><br>"
            f"OSM ID: {record['osm_id']}<br>"
            f"Area: {record['area_m2']:,.0f} m²"
        )
        folium.GeoJson(
            geojson_geom,
            style_function=lambda _: {
                "fillColor": "#3388ff",
                "color": "#3388ff",
                "weight": 2,
                "fillOpacity": 0.2,
            },
            popup=folium.Popup(popup_html, max_width=250),
        ).add_to(polygon_layer)
    polygon_layer.add_to(m)


def _add_point_layer(
    m: folium.Map,
    df: pd.DataFrame,
    features: list[dict],
) -> None:
    """Add terminal point markers to a folium map.

    Parameters
    ----------
    m : folium.Map
        Folium map to modify.
    df : pd.DataFrame
        Enriched terminal DataFrame.
    features : list[dict]
        Original GeoJSON features.
    """
    point_layer = folium.FeatureGroup(name="Terminal Points")
    for i, (_, row) in enumerate(df.iterrows()):
        if i >= len(features):
            break
        coords: list = features[i]["geometry"]["coordinates"]
        lon: float = coords[0]
        lat: float = coords[1]
        has_cranes: bool = (
            row.get("cranes") is not None
            and not pd.isna(row.get("cranes"))
            and row["cranes"] > 0
        )
        colour: str = "green" if has_cranes else "gray"
        name: str = row.get("terminal_name", "Unknown")

        popup_parts: list[str] = _build_popup_parts(row, name, has_cranes)

        folium.CircleMarker(
            location=[lat, lon],
            radius=6 if has_cranes else 4,
            color=colour,
            fill=True,
            fill_color=colour,
            fill_opacity=0.8,
            popup=folium.Popup("<br>".join(popup_parts), max_width=250),
            tooltip=name,
        ).add_to(point_layer)
    point_layer.add_to(m)


def _build_popup_parts(
    row: pd.Series,
    name: str,
    has_cranes: bool,
) -> list[str]:
    """Build popup HTML parts for a terminal marker.

    Parameters
    ----------
    row : pd.Series
        Terminal row.
    name : str
        Terminal name.
    has_cranes : bool
        Whether the terminal has crane data.

    Returns
    -------
    list[str]
        HTML parts for the popup.
    """
    parts: list[str] = [f"<b>{name}</b>"]
    if has_cranes:
        parts.append(f"Cranes: {int(row['cranes'])}")
    area_eff = row.get("terminal_area_effective")
    if area_eff and not pd.isna(area_eff):
        parts.append(f"Area: {area_eff:,.0f} m²")
    waterway = row.get("waterway_length")
    if waterway and not pd.isna(waterway) and waterway > 0:
        parts.append(f"Waterway: {waterway:,.0f} m")
        w_int = row.get("waterway_length_internal", 0)
        w_ext = row.get("waterway_length_external", 0)
        if w_int > 0 or w_ext > 0:
            parts.append(f"<small>  (Int: {w_int:,.0f}m, Ext: {w_ext:,.0f}m)</small>")
            
    rail = row.get("rail_length")
    if rail and not pd.isna(rail) and rail > 0:
        parts.append(f"Rail: {rail:,.0f} m")
        r_int = row.get("rail_length_internal", 0)
        r_ext = row.get("rail_length_external", 0)
        if r_int > 0 or r_ext > 0:
            parts.append(f"<small>  (Int: {r_int:,.0f}m, Ext: {r_ext:,.0f}m)</small>")
    return parts


# ---------------------------------------------------------------------------
# Polygon GeoJSON output
# ---------------------------------------------------------------------------

def _save_polygon_geojson(
    polygon_records: list[dict],
    output_path: str,
) -> None:
    """Save extracted OSM terminal polygons as a GeoJSON file.

    Parameters
    ----------
    polygon_records : list[dict]
        Polygon record dicts.
    output_path : str
        Destination file path.
    """
    geojson_features: list[dict] = []
    for record in polygon_records:
        if record["geometry"] is None:
            continue
        geojson_features.append({
            "type": "Feature",
            "geometry": mapping(record["geometry"]),
            "properties": {
                "terminal_name": record["terminal_name"],
                "osm_id": record["osm_id"],
                "area_m2": record["area_m2"],
            },
        })

    output: dict = {
        "type": "FeatureCollection",
        "features": geojson_features,
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False, default=str)

    logger.info(f"Saved {len(geojson_features)} polygons to {output_path}")


# ---------------------------------------------------------------------------
# Single-terminal enrichment helpers
# ---------------------------------------------------------------------------

def _match_polygon(
    lat: float,
    lon: float,
    name: str | None,
    cached_gdf: gpd.GeoDataFrame | None,
    bulk_data: dict | None = None,
) -> dict | None:
    """Find the best OSM polygon match for a terminal point.

    Parameters
    ----------
    lat : float
        Latitude.
    lon : float
        Longitude.
    name : str | None
        Terminal name.
    cached_gdf : gpd.GeoDataFrame | None
        Pre-fetched polygon cache.
    bulk_data : dict | None
        Optional region-wide bulk OSM dict (skips API when provided).

    Returns
    -------
    dict | None
        Polygon match dict or ``None``.
    """
    return _fetch_terminal_polygon(
        lat, lon, name, cached_gdf=cached_gdf, bulk_data=bulk_data
    )


def _compute_infra_metrics(
    match: dict | None,
    lat: float,
    lon: float,
    cached_infra: dict | None,
    skip_infra: bool,
    cached_gdf: gpd.GeoDataFrame | None,
    name: str | None,
    bulk_data: dict | None = None,
) -> tuple[dict, dict | None, float, str | None]:
    """Compute infrastructure metrics and resolve the polygon match.

    Returns the infrastructure dict, updated match, OSM area, and OSM ID.

    Parameters
    ----------
    match : dict | None
        Initial polygon match (may be ``None``).
    lat : float
        Terminal latitude.
    lon : float
        Terminal longitude.
    cached_infra : dict | None
        Pre-calculated infra from cache.
    skip_infra : bool
        Whether to skip infrastructure analysis.
    cached_gdf : gpd.GeoDataFrame | None
        Polygon cache.
    name : str | None
        Terminal name.
    bulk_data : dict | None
        Optional region-wide bulk OSM dict (skips API when provided).

    Returns
    -------
    tuple[dict, dict | None, float, str | None]
        ``(infra_dict, match, osm_area, osm_id)``.
    """
    infra: dict = {
        "waterway_length": None,
        "rail_length": None,
        "total_crane_length": None,
    }
    osm_id: str | None = None
    osm_area: float = 0.0

    # Use cache if available
    if cached_infra:
        infra["waterway_length"] = cached_infra["waterway_length"]
        infra["rail_length"] = cached_infra["rail_length"]
        infra["total_crane_length"] = cached_infra["total_crane_length"]
        osm_id = cached_infra["osm_id"]
        osm_area = cached_infra["terminal_area_effective"]
        return infra, match, osm_area, osm_id

    if skip_infra:
        return infra, match, osm_area, osm_id

    # Try API if no polygon yet
    if match is None and cached_gdf is None:
        time.sleep(API_DELAY)
        match = _fetch_terminal_polygon(lat, lon, name)

    if match:
        osm_id = match["osm_id"]
        osm_area = match["area_m2"]
        terminal_gdf = gpd.GeoDataFrame(
            [{"geometry": match["geometry"],
              "osm_id": match["osm_id"],
              "tags": match["tags"]}],
            crs="EPSG:4326",
        )
        try:
            infra = _analyse_infrastructure(terminal_gdf, lat, lon, bulk_data=bulk_data)
            logger.info(
                f"  Waterway: {infra['waterway_length']:.0f}m, "
                f"Rail: {infra['rail_length']:.0f}m, "
                f"Total: {infra['total_crane_length']:.0f}m"
            )
        except Exception as exc:
            logger.warning(f"Infrastructure analysis failed: {exc}")

    return infra, match, osm_area, osm_id


def _build_quality_flags(
    props: dict,
    infra: dict,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
) -> dict:
    """Compute data quality flags and infer service networks.

    Parameters
    ----------
    props : dict
        Original terminal properties.
    infra : dict
        Infrastructure metrics dict.
    crane_col : str
        Column name for cranes in input.
    capacity_col : str
        Column name for capacity in input.

    Returns
    -------
    dict
        Dict with ``capacity_given``, ``crane_number_given``,
        ``service_networks_given``, ``service_networks``.
    """
    cap_teu_hr = props.get(capacity_col)
    capacity_given: int = 1 if (cap_teu_hr is not None and cap_teu_hr > 0) else 0

    crane_num = props.get(crane_col)
    crane_number_given: int = 1 if (crane_num is not None and crane_num > 0) else 0

    raw_sn = props.get("service_networks")
    service_networks_given: int = 1 if (raw_sn and len(raw_sn) > 0) else 0
    final_service_networks = raw_sn

    if not service_networks_given:
        networks: list[str] = ["road"]
        if infra["rail_length"] and infra["rail_length"] > 0:
            networks.append("rail")
        if infra["waterway_length"] and infra["waterway_length"] > 0:
            networks.append("waterway")
        final_service_networks = ";".join(networks)

    return {
        "capacity_given": capacity_given,
        "crane_number_given": crane_number_given,
        "service_networks_given": service_networks_given,
        "service_networks": final_service_networks,
    }


def _enrich_single_terminal(
    feat: dict,
    index: int,
    total: int,
    cached_gdf: gpd.GeoDataFrame | None = None,
    infra_cache: dict[str, dict] | None = None,
    skip_infra: bool = False,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
    bulk_data: dict | None = None,
) -> tuple[dict, dict | None]:
    """Process one GeoJSON feature and return enriched properties + polygon.

    Parameters
    ----------
    feat : dict
        GeoJSON feature dict.
    index : int
        Current index (for logging).
    total : int
        Total number of features (for logging).
    cached_gdf : gpd.GeoDataFrame | None
        Pre-fetched polygon cache.
    infra_cache : dict[str, dict] | None
        Pre-calculated infrastructure cache.
    skip_infra : bool
        Whether to skip infrastructure analysis.
    crane_col : str
        Column name for cranes.
    capacity_col : str
        Column name for capacity.

    Returns
    -------
    tuple[dict, dict | None]
        ``(enriched_props, polygon_record)``.
    """
    props: dict = feat["properties"]
    coords: list = feat["geometry"]["coordinates"]
    lon: float = coords[0]
    lat: float = coords[1]
    name: str | None = props.get("terminal_name")

    logger.info(
        f"[{index + 1}/{total}] Processing: {name} ({lat:.4f}, {lon:.4f})"
    )

    # 1. Check infra cache
    cached_infra: dict | None = None
    if infra_cache and name:
        cached_infra = infra_cache.get(name.strip().lower())
        if cached_infra:
            logger.info(f"  Found cached infrastructure for {name}")

    # 2. Find polygon
    match: dict | None = _match_polygon(lat, lon, name, cached_gdf, bulk_data=bulk_data)

    # 3. Compute infra metrics
    effective_area = props.get("terminal_area")
    if cached_infra:
        effective_area = effective_area or cached_infra["terminal_area_effective"]

    infra, match, osm_area, osm_id = _compute_infra_metrics(
        match, lat, lon, cached_infra, skip_infra, cached_gdf, name, bulk_data=bulk_data
    )

    if not effective_area:
        effective_area = round(osm_area, 2)

    # 4. Build polygon record
    polygon_record: dict | None = None
    if match:
        polygon_record = {
            "terminal_name": name,
            "osm_id": osm_id,
            "geometry": match["geometry"],
            "area_m2": round(osm_area, 2),
        }

    # 5. Quality flags
    flags: dict = _build_quality_flags(
        props, infra, crane_col=crane_col, capacity_col=capacity_col
    )

    return {
        **props,
        "osm_id": osm_id,
        "terminal_area_osm": round(osm_area, 2),
        "terminal_area_effective": effective_area,
        # Total lengths (kept for reference / backward compat)
        "waterway_length": round(infra["waterway_length"], 2) if infra["waterway_length"] is not None else None,
        "rail_length": round(infra["rail_length"], 2) if infra["rail_length"] is not None else None,
        "total_crane_length": round(infra["total_crane_length"], 2) if infra["total_crane_length"] is not None else None,
        # Granular internal / external splits (used as model features)
        "waterway_length_internal": round(infra.get("waterway_length_internal", 0.0), 2),
        "waterway_length_external": round(infra.get("waterway_length_external", 0.0), 2),
        "rail_length_internal": round(infra.get("rail_length_internal", 0.0), 2),
        "rail_length_external": round(infra.get("rail_length_external", 0.0), 2),
        **flags,
        "terminal_characteristics_inferred": 1,
    }, polygon_record


# ---------------------------------------------------------------------------
# Summary and output helpers
# ---------------------------------------------------------------------------

def _print_enrichment_summary(df: pd.DataFrame) -> None:
    """Print a human-readable summary of enrichment results.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame with OSM-derived columns.
    """
    print("\n" + "=" * 70)
    print("OSM ENRICHMENT SUMMARY")
    print("=" * 70)

    matched: int = df["osm_id"].notna().sum()
    print(f"Terminals processed: {len(df)}")
    print(f"OSM polygons matched: {matched}/{len(df)}")

    if "terminal_area_osm" in df.columns:
        has_area: int = df["terminal_area_osm"].notna().sum()
        print(f"With OSM-extracted area: {has_area}")

    if "terminal_area_effective" in df.columns:
        has_eff: int = df["terminal_area_effective"].notna().sum()
        print(f"With effective area (input or OSM): {has_eff}")

    if "cranes" in df.columns:
        has_cranes: int = (df["cranes"].notna() & (df["cranes"] > 0)).sum()
        print(f"With crane data: {has_cranes}")


def _save_enriched_geojson(
    df: pd.DataFrame,
    features: list[dict],
    source_data: dict,
    output_path: str,
) -> None:
    """Build and write the enriched GeoJSON file.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame.
    features : list[dict]
        Original GeoJSON features (for geometry).
    source_data : dict
        Original FeatureCollection (for CRS metadata).
    output_path : str
        Destination file path.
    """
    enriched_features: list[dict] = []
    for i, row in df.iterrows():
        i_int: int = int(i) if isinstance(i, (int, np.integer)) else 0
        orig_feat: dict = (
            features[i_int] if i_int < len(features) else features[0]
        )
        enriched_features.append({
            "type": "Feature",
            "geometry": orig_feat["geometry"],
            "properties": row.to_dict(),
        })

    output_geojson: dict = {
        "type": "FeatureCollection",
        "name": "terminals_osm_enriched",
        "crs": source_data.get("crs"),
        "features": enriched_features,
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(output_geojson, fh, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Saved enriched GeoJSON to {output_path}")


# ---------------------------------------------------------------------------
# Subset selection
# ---------------------------------------------------------------------------

def _select_subset(
    features: list[dict],
    no_crane_limit: int | None = None,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
    missing_only: bool = False,
) -> list[dict]:
    """Select features: all with cranes (training) + limited no-crane.

    Parameters
    ----------
    features : list[dict]
        All GeoJSON features.
    no_crane_limit : int | None
        Max no-crane terminals to include. ``None`` or ``-1`` = all.
    crane_col : str
        Column name for cranes.
    capacity_col : str
        Column name for capacity.
    missing_only : bool
        If True, only enrich terminals that are missing either cranes or capacity.

    Returns
    -------
    list[dict]
        Selected features.
    """
    if no_crane_limit is None or no_crane_limit < 0:
        target_feats: list[dict] = []
        for f in features:
            props = f["properties"]
            has_cranes = props.get(crane_col) and props.get(crane_col) > 0
            has_cap = props.get(capacity_col) and props.get(capacity_col) > 0
            
            if missing_only:
                if not has_cranes and not has_cap:
                    target_feats.append(f)
            else:
                # If not missing_only, we want to enrich EVERYTHING for a full dataset
                target_feats.append(f)

        logger.info(
            f"Targeting {len(target_feats)} terminals "
            f"(missing_only={missing_only})"
        )
        return target_feats

    crane_feats: list[dict] = []
    no_crane_feats: list[dict] = []
    
    for f in features:
        props = f["properties"]
        has_cranes = props.get(crane_col) and props.get(crane_col) > 0
        has_cap = props.get(capacity_col) and props.get(capacity_col) > 0

        if missing_only:
            if not has_cranes and not has_cap:
                no_crane_feats.append(f)
        else:
            # When not missing_only, everything is a candidate
            if has_cranes:
                crane_feats.append(f)
            else:
                no_crane_feats.append(f)

    selected_no_crane: list[dict] = no_crane_feats[:no_crane_limit]

    logger.info(
        f"Subset: {len(crane_feats)} crane terminals + "
        f"{len(selected_no_crane)}/{len(no_crane_feats)} no-crane terminals"
    )
    return crane_feats + selected_no_crane


# ---------------------------------------------------------------------------
# Infrastructure cache loading
# ---------------------------------------------------------------------------

def _load_infra_cache(
    cache_path: Path | None = None,
) -> dict[str, dict]:
    """Load a pre-enriched GeoJSON as a name→metrics dict.

    Parameters
    ----------
    cache_path : Path | None
        Path to the enriched GeoJSON. If *None* uses default.

    Returns
    -------
    dict[str, dict]
        Dict mapping lowercase terminal name to infra metrics.
    """
    if cache_path is None:
        cache_path = Path("training_terminals_enriched.geojson")

    infra_cache: dict[str, dict] = {}
    if not cache_path.exists():
        return infra_cache

    try:
        temp_gdf: gpd.GeoDataFrame = gpd.read_file(cache_path)
        for _, row in temp_gdf.iterrows():
            name = row.get("terminal_name")
            if name:
                infra_cache[name.strip().lower()] = {
                    "waterway_length": row.get("waterway_length", 0.0),
                    "rail_length": row.get("rail_length", 0.0),
                    "total_crane_length": row.get("total_crane_length", 0.0),
                    "terminal_area_effective": row.get(
                        "terminal_area_effective", 0.0
                    ),
                    "osm_id": row.get("osm_id"),
                }
        logger.info(
            f"Loaded infrastructure cache with {len(infra_cache)} entries "
            f"from {cache_path}"
        )
    except Exception as exc:
        logger.warning(f"Failed to load infrastructure cache: {exc}")

    return infra_cache


# ---------------------------------------------------------------------------
# Model prediction
# ---------------------------------------------------------------------------

def _run_model_prediction(
    df: pd.DataFrame,
    model_results: tuple | None,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
) -> pd.DataFrame:
    """Apply per-service-group crane/capacity models to terminals missing data.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched terminal DataFrame.
    model_results : tuple | None
        ``(all_group_metrics, all_group_models, feature_cols)`` returned by
        ``build_and_evaluate_models``.  If *None*, returns *df* unchanged.
    crane_col : str
        Column name for cranes.
    capacity_col : str
        Column name for hourly TEU capacity.

    Returns
    -------
    pd.DataFrame
        Updated DataFrame with predicted crane counts and capacities.
    """
    if not model_results:
        return df

    all_group_metrics, all_group_models, _ = model_results

    # When the call site still passes a flat single-group dict, keep backward compat
    if not isinstance(all_group_models, dict) or all_group_models is None:
        logger.warning("model_results format unrecognised; skipping prediction.")
        return df

    # Identify terminals that need prediction (crane_number_given == 0 and area > 0)
    crane_given_col = "crane_number_given"
    if crane_given_col not in df.columns:
        df[crane_given_col] = 0
    to_predict_mask = (
        (df[crane_given_col] == 0)
        & (df.get("terminal_area_effective", pd.Series(0.0, index=df.index)).fillna(0) > 0)
    )
    if not to_predict_mask.any():
        return df

    # Assign cleaned service groups for model look-up
    if "service_network" in df.columns:
        df["service_group"] = df["service_network"].apply(_clean_service_network)
    else:
        df["service_group"] = "general"

    for group in df["service_group"].unique():
        group_mask = to_predict_mask & (df["service_group"] == group)
        if not group_mask.any():
            continue

        # Prefer exact group model, fall back to 'general'
        bundle = all_group_models.get(group) or all_group_models.get("general")
        if not bundle:
            logger.warning(
                f"No model for group '{group}' and no general fallback. Skipping."
            )
            continue

        group_metrics, fitted_models, group_feats = bundle

        # Pick best model by R²
        best_name: str | None = None
        best_r2: float = -float("inf")
        for m_name, m_data in group_metrics.items():
            r2_val = m_data.get("r2", -1)
            if r2_val > best_r2:
                best_r2 = r2_val
                best_name = m_name

        if not best_name or best_r2 <= 0.1:
            logger.info(
                f"Group '{group}': best R²={best_r2:.3f} below threshold; skipping."
            )
            continue

        logger.info(
            f"Group '{group}': using '{best_name}' (R²={best_r2:.3f}) "
            f"on {group_mask.sum()} terminals."
        )

        # Ensure needed features exist (fill with 0 if absent)
        for col in group_feats:
            if col not in df.columns:
                df[col] = 0.0

        pred_df = df.loc[group_mask, group_feats].fillna(0.0)
        x_pred = pred_df.values.astype(float)

        model_obj, poly_obj = fitted_models[best_name]
        if poly_obj:
            x_pred = poly_obj.transform(x_pred)

        predicted: np.ndarray = model_obj.predict(x_pred)
        final_preds: np.ndarray = np.maximum(1, np.round(predicted))

        df.loc[group_mask, crane_col] = final_preds
        df.loc[group_mask, "crane_estimated"] = 1

        df.loc[group_mask, capacity_col] = np.round(
            final_preds * MIN_MOVE_CRANE_PER_HR * MOVE_UNIT_TEU, 2
        )
        df.loc[group_mask, "capacity_estimated"] = 1

        df.loc[group_mask, "terminal_cap_ton_per_hr"] = np.round(
            final_preds * CAP_PER_CRANE_TON_PER_HR, 2
        )

    if "crane_calculation_method" in df.columns:
        df.drop(columns=["crane_calculation_method"], inplace=True)

    logger.info(f"Predicted cranes for {to_predict_mask.sum()} terminals.")
    return df


def _load_and_predict_cranes(
    df: pd.DataFrame,
    load_model_dir: str,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
) -> pd.DataFrame:
    """Load per-service-group models from JSON and apply to terminals missing cranes.

    Reads ``all_models_metrics.json`` (per-group format) from *load_model_dir*.
    For each terminal, selects the model matching its cleaned ``service_network``
    group (or falls back to ``general``).

    Parameters
    ----------
    df : pd.DataFrame
        Enriched terminal DataFrame.
    load_model_dir : str
        Directory containing ``all_models_metrics.json``.
    crane_col : str
        Column name for cranes.
    capacity_col : str
        Column name for hourly TEU capacity.

    Returns
    -------
    pd.DataFrame
        Updated DataFrame with predicted crane counts and capacities.
    """
    metrics_path = Path(load_model_dir) / "all_models_metrics.json"
    if not metrics_path.exists():
        logger.warning(f"Model metrics not found at {metrics_path}. Skipping prediction.")
        return df

    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            all_group_metrics: dict = json.load(f)
    except Exception as exc:
        logger.error(f"Failed to load model metrics from {metrics_path}: {exc}")
        return df

    if not all_group_metrics:
        logger.warning("all_models_metrics.json is empty. Skipping prediction.")
        return df

    # Identify terminals that need prediction
    crane_given_col = "crane_number_given"
    if crane_given_col not in df.columns:
        df[crane_given_col] = 0

    to_predict_mask = (
        (df[crane_given_col] == 0)
        & (df.get("terminal_area_effective", pd.Series(0.0, index=df.index)).fillna(0) > 0)
    )
    if not to_predict_mask.any():
        logger.info("No terminals need prediction (all have crane_number_given=1 or no area).")
        return df

    # Assign service groups
    if "service_network" in df.columns:
        df["service_group"] = df["service_network"].apply(_clean_service_network)
    else:
        df["service_group"] = "general"

    for group in df["service_group"].unique():
        group_mask = to_predict_mask & (df["service_group"] == group)
        if not group_mask.any():
            continue

        # Prefer exact group; fall back to 'general'
        group_data = all_group_metrics.get(group) or all_group_metrics.get("general")
        if not group_data:
            logger.warning(f"No stored model for group '{group}'. Skipping.")
            continue

        # Pick best model by R² from stored metrics
        best_name: str | None = None
        best_r2: float = -float("inf")
        for m_name, m_data in group_data.items():
            r2_val = m_data.get("r2", -1)
            if r2_val > best_r2:
                best_r2 = r2_val
                best_name = m_name

        if not best_name or best_r2 <= 0.1:
            logger.info(
                f"Group '{group}': best R²={best_r2:.3f} below threshold; skipping."
            )
            continue

        model_dict = group_data[best_name]
        logger.info(
            f"Group '{group}': applying '{best_name}' (R²={best_r2:.3f}) "
            f"to {group_mask.sum()} terminals."
        )

        intercept = model_dict.get("intercept", 0.0)
        coefs = model_dict.get("coefficients", {})

        df_pred = df.loc[group_mask].fillna(0.0)
        y_pred = np.full(len(df_pred), float(intercept))

        for term, coef in coefs.items():
            if term == "1":
                continue

            parts = term.split(" ")
            term_val = np.ones(len(df_pred))
            valid_term = True

            for part in parts:
                if "^2" in part:
                    col = part.replace("^2", "")
                    if col in df_pred.columns:
                        term_val = term_val * (df_pred[col].values ** 2)
                    else:
                        valid_term = False
                        break
                else:
                    if part in df_pred.columns:
                        term_val = term_val * df_pred[part].values
                    else:
                        valid_term = False
                        break

            if valid_term:
                y_pred += term_val * coef
            else:
                logger.debug(f"  Skipping term '{term}' (missing column).")

        final_preds = np.maximum(1, np.round(y_pred))
        df.loc[group_mask, crane_col] = final_preds
        df.loc[group_mask, "crane_estimated"] = 1

        df.loc[group_mask, capacity_col] = np.round(
            final_preds * MIN_MOVE_CRANE_PER_HR * MOVE_UNIT_TEU, 2
        )
        df.loc[group_mask, "capacity_estimated"] = 1

        df.loc[group_mask, "terminal_cap_ton_per_hr"] = np.round(
            final_preds * CAP_PER_CRANE_TON_PER_HR, 2
        )

    if "crane_calculation_method" in df.columns:
        df.drop(columns=["crane_calculation_method"], inplace=True)

    logger.info(f"Predicted cranes for {to_predict_mask.sum()} terminals using loaded models.")
    return df


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_terminals(
    input_path: str,
    output_path: str,
    polygon_path: str,
    plot_dir: str,
    no_crane_limit: int | None = -1,
    skip_infra: bool = False,
    run_modeling: bool = True,
    load_model_dir: str | None = None,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
    missing_only: bool = False,
    bulk_data: dict | None = None,
    convert_capacity: bool = False,
    convert_input_capacity: bool = False,
    moves_per_hr: float = MIN_MOVE_CRANE_PER_HR,
    target_col: str | None = None,
) -> None:
    """Enrich terminal points with OSM data and analyse crane correlations.

    Accepts both GeoJSON and GeoPackage (gpkg) input files.  For gpkg
    files, point geometries are auto-detected and converted to the
    internal feature format.

    Parameters
    ----------
    input_path : str
        Path to the input file (GeoJSON or GeoPackage).
    output_path : str
        Path for the enriched GeoJSON output.
    polygon_path : str
        Path for the extracted OSM polygons GeoJSON.
    plot_dir : str
        Directory for plots and folium map.
    no_crane_limit : int | None
        Max no-crane terminals. ``None`` or ``-1`` = all.
    skip_infra : bool
        Skip infrastructure analysis (faster).
    run_modeling : bool
        Whether to run model building and prediction.
    load_model_dir : str | None
        Directory to load pre-trained best model from. If set, skips training.
    crane_col : str
        Column name for cranes in input.
    capacity_col : str
        Column name for capacity in input.
    missing_only : bool
        If True, only enrich terminals missing cranes or capacity.
    bulk_data : dict | None
        Pre-downloaded region-wide OSM dict.  When provided, per-terminal
        Overpass calls are replaced by fast local spatial filtering.
    convert_capacity : bool
        If True, converts 'capacity_teu' (annual) to hourly rate using 365/10 rule.
        Default is False.
    """
    # 1. Load input
    all_features, source_data = _load_input_features(input_path)

    # 1.5 Convert input capacity if requested
    if convert_input_capacity:
        logger.info(f"Converting input column '{capacity_col}' to hourly rate (365d/10h)")
        for feat in all_features:
            props = feat.get("properties", {})
            if capacity_col in props and props[capacity_col] is not None:
                try:
                    val = float(props[capacity_col])
                    props[capacity_col] = val / (365 * 10)
                except (ValueError, TypeError):
                    pass

    # 2. Load caches
    cached_gdf: gpd.GeoDataFrame | None = _load_polygon_cache(polygon_path)
    infra_cache_dict: dict[str, dict] = _load_infra_cache()

    # 3. Select subset
    features: list[dict] = _select_subset(
        all_features, no_crane_limit, crane_col, capacity_col, missing_only
    )
    total: int = len(features)
    logger.info(
        f"Processing {total} terminals "
        f"(out of {len(all_features)} total)"
    )

    # 4. Enrich each terminal
    enriched_rows, osm_polygons = _enrich_all_terminals(
        features, total, cached_gdf, infra_cache_dict, skip_infra,
        crane_col, capacity_col, bulk_data=bulk_data,
    )

    # Re-integrate enriched rows into the full dataset
    enriched_map = {id(f): row for f, row in zip(features, enriched_rows)}
    full_rows = []
    for f in all_features:
        if id(f) in enriched_map:
            full_rows.append(enriched_map[id(f)])
        else:
            full_rows.append(f["properties"])

    # 5. Build enriched DataFrame
    df: pd.DataFrame = pd.DataFrame(full_rows)

    # Clean up column names mappings
    df["crane_estimated"] = 0
    df["capacity_estimated"] = 0
    if "terminal_characteristics_inferred" not in df.columns:
        df["terminal_characteristics_inferred"] = 0
    df["terminal_characteristics_inferred"] = df["terminal_characteristics_inferred"].fillna(0).astype(int)
    
    if "terminal_inferred" in df.columns:
        df.drop(columns=["terminal_inferred"], inplace=True)
    if "crane_calculation_method" in df.columns:
        df.drop(columns=["crane_calculation_method"], inplace=True)

    # 5. Build enriched DataFrame from the FULL reintegrated rows
    df: pd.DataFrame = pd.DataFrame(full_rows)
    
    # Ensure required columns exist to avoid KeyErrors
    for col in [crane_col, capacity_col]:
        if col not in df.columns:
            df[col] = 0.0
    
    for flag in ["crane_estimated", "capacity_estimated"]:
        if flag not in df.columns:
            df[flag] = 0
    
    # 6. Model prediction
    # --- Apply modeling if requested ---
    if run_modeling:
        from preprocessing.model_building import build_and_evaluate_models
        # Set source metadata for attribution in metrics
        df._metadata_source = Path(input_path).stem
        model_results = build_and_evaluate_models(
            df, 
            Path(plot_dir),
            target_col=target_col,
            crane_col=crane_col,
            capacity_col=capacity_col
        )
        df = _run_model_prediction(df, model_results, crane_col=crane_col, capacity_col=capacity_col)
    elif load_model_dir:
        logger.info(f"Loading best trained model from {load_model_dir}...")
        df = _load_and_predict_cranes(df, load_model_dir, crane_col=crane_col, capacity_col=capacity_col)

    # --- Capacity unit conversion (Annual to Hourly) & Fallbacks ---
    # User requirement: capacity_teu / (365 * 10) for known cases
    WORKING_DAYS = 365
    WORKING_HOURS_PER_DAY = 10
    ANNUAL_CONVERSION = WORKING_DAYS * WORKING_HOURS_PER_DAY

    # Pass 1: Handle annual capacity conversion if requested
    if convert_capacity and "capacity_teu" in df.columns:
        mask = (df["capacity_estimated"] == 0) | (df[capacity_col].isna()) | (df[capacity_col] == 0)
        df.loc[mask & (df["capacity_teu"] > 0), capacity_col] = np.round(
            df.loc[mask & (df["capacity_teu"] > 0), "capacity_teu"] / ANNUAL_CONVERSION, 2
        )

    # Pass 2: Fallback for known cranes but missing capacity
    # If we have cranes (given or estimated) but still no capacity_col
    no_cap_mask = (df[capacity_col].isna()) | (df[capacity_col] == 0)
    has_cranes_mask = (df[crane_col].notna()) & (df[crane_col] > 0)
    
    df.loc[no_cap_mask & has_cranes_mask, capacity_col] = np.round(
        df.loc[no_cap_mask & has_cranes_mask, crane_col] * MIN_MOVE_CRANE_PER_HR * MOVE_UNIT_TEU, 2
    )

    # 7. Save outputs
    _print_enrichment_summary(df)
    _save_enriched_geojson(df, features, source_data, output_path)
    _save_polygon_geojson(osm_polygons, polygon_path)
    _create_enrichment_map(df, osm_polygons, all_features, Path(plot_dir))


def _load_polygon_cache(polygon_path: str) -> gpd.GeoDataFrame | None:
    """Load cached OSM polygons from a GeoJSON file.

    Parameters
    ----------
    polygon_path : str
        Path to the polygon GeoJSON.

    Returns
    -------
    gpd.GeoDataFrame | None
        Loaded GeoDataFrame or ``None``.
    """
    if not polygon_path or not Path(polygon_path).exists():
        return None

    try:
        cached: gpd.GeoDataFrame = gpd.read_file(polygon_path)
        logger.info(f"Loaded {len(cached)} cached polygons from {polygon_path}")
        return cached
    except Exception as exc:
        logger.warning(f"Failed to load cached polygons: {exc}")
        return None


def _enrich_all_terminals(
    features: list[dict],
    total: int,
    cached_gdf: gpd.GeoDataFrame | None,
    infra_cache: dict[str, dict],
    skip_infra: bool,
    crane_col: str = "cranes",
    capacity_col: str = "terminal_cap_teu_per_hr",
    bulk_data: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Run single-terminal enrichment on all features.

    Parameters
    ----------
    features : list[dict]
        GeoJSON feature dicts to enrich.
    total : int
        Total feature count (for logging).
    cached_gdf : gpd.GeoDataFrame | None
        Polygon cache.
    infra_cache : dict[str, dict]
        Infrastructure cache.
    skip_infra : bool
        Skip infra analysis flag.
    crane_col : str
        Column name for cranes.
    capacity_col : str
        Column name for capacity.
    bulk_data : dict | None
        Optional region-wide bulk OSM dict.  When provided, per-terminal
        Overpass API calls are skipped entirely.

    Returns
    -------
    tuple[list[dict], list[dict]]
        ``(enriched_rows, osm_polygons)``.
    """
    enriched_rows: list[dict] = []
    osm_polygons: list[dict] = []

    for i, feat in enumerate(features):
        if (i + 1) % 10 == 0:
            logger.info(f"Processing terminal {i + 1}/{total} ...")

        row_data, polygon_rec = _enrich_single_terminal(
            feat, i, total,
            cached_gdf=cached_gdf,
            infra_cache=infra_cache,
            skip_infra=skip_infra,
            crane_col=crane_col,
            capacity_col=capacity_col,
            bulk_data=bulk_data,
        )
        enriched_rows.append(row_data)
        if polygon_rec is not None:
            osm_polygons.append(polygon_rec)

    return enriched_rows, osm_polygons


if __name__ == "__main__":
    # Default execution for IDE
    default_input = (
        "terminals_rhine_rotterdam_DE_etis_2017_NL_cleaned_modes_known_case.geojson"
    )
    default_output = "terminals_osm_enriched.geojson"
    default_polygons = "terminal_polygons_osm.geojson"

    # Resolve to project root (one level up from preprocessing/)
    base_dir: Path = Path(__file__).resolve().parent.parent

    # If args provided, use them
    if len(sys.argv) > 1:
        import argparse

        parser = argparse.ArgumentParser(
            description="Enrich terminals with OSM data."
        )
        parser.add_argument(
            "input_file",
            help="Path to input file (GeoJSON or GeoPackage)",
        )
        parser.add_argument(
            "output_file",
            help="Path to enriched GeoJSON output file",
        )
        parser.add_argument(
            "--polygons", "-p",
            required=True,
            help="Path to output OSM polygons GeoJSON file",
        )
        parser.add_argument(
            "--output-dir", "-d",
            default=str(base_dir / CRANE_ESTIMATION_DIR),
            help="Directory for output plots and modeling metrics",
        )
        parser.add_argument(
            "--limit", "-l",
            type=int,
            default=-1,
            help="Limit for no-crane terminals (-1 = all)",
        )
        parser.add_argument(
            "--skip-infra",
            action="store_true",
            help="Skip railway/waterway infrastructure (faster)",
        )
        parser.add_argument(
            "--run-modeling",
            action="store_true",
            default=True,
            help="Run model building process (default: True)",
        )
        parser.add_argument(
            "--load-model-dir",
            default=None,
            help="Path to directory with all_models_metrics.json to load best model instead of retraining",
        )
        parser.add_argument(
            "--crane-col",
            default="cranes",
            help="Name of the crane column in input data",
        )
        parser.add_argument(
            "--capacity-col",
            default="terminal_cap_teu_per_hr",
            help="Name of the capacity column in input data",
        )
        parser.add_argument(
            "--target-col",
            default=None,
            help="Force target variable for model training (e.g. 'cranes' or 'terminal_cap_teu_per_hr')",
        )
        parser.add_argument(
            "--missing-only",
            action="store_true",
            help="Only enrich terminals missing BOTH cranes and capacity data.",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="Overwrite existing output file if it exists.",
        )
        parser.add_argument(
            "--overwrite-polygons",
            action="store_true",
            help="Overwrite existing OSM polygon cache file if it exists.",
        )
        parser.add_argument(
            "--bulk",
            action="store_true",
            help=(
                "Download all industrial/waterway/railway OSM data for the "
                "entire input extent in 3 queries, then filter locally. "
                "Eliminates per-terminal API calls and rate-limiting."
            ),
        )
        parser.add_argument(
            "--bulk-cache",
            default=None,
            metavar="PATH",
            help="GeoPackage path to save/load bulk OSM download cache (speeds up re-runs).",
        )
        parser.add_argument(
            "--convert-capacity",
            action="store_true",
            default=False,
            help="Convert estimated capacity to capacity/hour (365 days / 10 hrs).",
        )
        parser.add_argument(
            "--convert-input-capacity",
            action="store_true",
            default=False,
            help="Convert existing capacity in input file to capacity/hour based on 365 days, 10h/day",
        )
        parser.add_argument(
            "--moves-per-hr",
            type=float,
            default=MIN_MOVE_CRANE_PER_HR,
            help=f"Moves per crane per hour for capacity estimation (default: {MIN_MOVE_CRANE_PER_HR})",
        )

        args = parser.parse_args()
        limit = args.limit if args.limit >= 0 else None

        # --- optional bulk download ---
        bulk_data: dict | None = None
        if args.bulk:
            from preprocessing.bulk_osm import download_bulk_osm
            all_features_for_extent, _ = _load_input_features(args.input_file)
            bulk_data = download_bulk_osm(
                all_features_for_extent,
                cache_path=args.bulk_cache,
            )

        process_terminals(
            input_path=args.input_file,
            output_path=args.output_file,
            polygon_path=args.polygons,
            plot_dir=args.output_dir,
            no_crane_limit=limit,
            skip_infra=args.skip_infra,
            run_modeling=args.run_modeling,
            load_model_dir=args.load_model_dir,
            crane_col=args.crane_col,
            capacity_col=args.capacity_col,
            missing_only=args.missing_only,
            bulk_data=bulk_data,
            convert_capacity=args.convert_capacity,
            convert_input_capacity=args.convert_input_capacity,
            moves_per_hr=args.moves_per_hr,
            target_col=args.target_col,
        )
    else:
        # IDE / No-arg execution
        print(
            f"Running in IDE mode with defaults: "
            f"{default_input} -> {default_output}"
        )
        in_p = base_dir / default_input
        out_p = base_dir / default_output
        poly_p = base_dir / default_polygons

        if in_p.exists():
            process_terminals(
                input_path=str(in_p),
                output_path=str(out_p),
                polygon_path=str(poly_p),
                plot_dir=str(base_dir / CRANE_ESTIMATION_DIR),
                no_crane_limit=5,
                skip_infra=False,
                run_modeling=True,
            )
        else:
            print(f"Input file {in_p} not found.")
