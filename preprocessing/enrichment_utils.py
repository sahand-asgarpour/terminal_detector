"""
Shared utilities for fetching and analyzing OSM data.

Provides node loading (gpkg/geojson), Overpass query builders,
polygon fetching (with enclosing-polygon fallback), and
infrastructure measurement helpers.
"""

import json
import time
import logging
from pathlib import Path

import geopandas as gpd
from shapely.geometry import Point, Polygon, MultiPolygon, mapping
from collections.abc import Callable

from terminal_detector.osm_query import (
    fetch_osm_data,
    build_waterway_query,
    build_railway_query,
)
from terminal_detector.geometry_processor import (
    intersect_terminals_with_infrastructure,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEARCH_RADIUS_DEG: float = 0.005
API_DELAY: float = 20.0


# ---------------------------------------------------------------------------
# Node geodata loading
# ---------------------------------------------------------------------------

def load_terminal_nodes(path: str) -> list[dict]:
    """Load terminal node geodata and convert to GeoJSON feature dicts.

    Accepts GeoPackage (.gpkg) or GeoJSON (.geojson / .json) files
    containing **point** geometries.  Each row is converted into a
    GeoJSON ``Feature`` dict with the same schema expected by the
    enrichment pipeline.

    Parameters
    ----------
    path : str
        File path to the node geodata (gpkg or geojson).

    Returns
    -------
    list[dict]
        List of GeoJSON feature dicts ready for ``process_terminals``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the file contains no point geometries.
    """
    file_path: Path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Node geodata file not found: {path}")

    gdf: gpd.GeoDataFrame = gpd.read_file(path)

    # Reproject to WGS-84 if needed
    if gdf.crs and not gdf.crs.equals("EPSG:4326"):
        logger.info(f"Reprojecting from {gdf.crs} to EPSG:4326")
        gdf = gdf.to_crs("EPSG:4326")

    # Validate point geometries
    point_mask = gdf.geometry.geom_type.isin(["Point", "MultiPoint"])
    if not point_mask.any():
        raise ValueError(
            "Node geodata must contain point geometries.  "
            f"Found types: {gdf.geometry.geom_type.unique().tolist()}"
        )
    gdf = gdf[point_mask].copy()
    logger.info(f"Loaded {len(gdf)} terminal nodes from {file_path.name}")

    return _gdf_to_feature_dicts(gdf)


def _gdf_to_feature_dicts(gdf: gpd.GeoDataFrame) -> list[dict]:
    """Convert a point GeoDataFrame to a list of GeoJSON feature dicts.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        GeoDataFrame with point geometries and property columns.

    Returns
    -------
    list[dict]
        Feature dicts matching ``{"type": "Feature", ...}`` schema.
    """
    features: list[dict] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        # Handle MultiPoint by taking the first point
        if geom.geom_type == "MultiPoint":
            geom = geom.geoms[0]

        props: dict = {
            col: row[col]
            for col in gdf.columns
            if col != "geometry"
        }
        # Ensure terminal_name exists
        if "terminal_name" not in props:
            props["terminal_name"] = props.get("name", props.get("Name", None))

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [geom.x, geom.y],
            },
            "properties": props,
        })
    return features


# ---------------------------------------------------------------------------
# Overpass query builders
# ---------------------------------------------------------------------------

def _build_terminal_around_query(
    lat: float,
    lon: float,
    radius_deg: float,
    terminal_name: str | None = None,
) -> str:
    """Build an Overpass query for terminal polygons near a point.

    Parameters
    ----------
    lat : float
        Latitude of the terminal node.
    lon : float
        Longitude of the terminal node.
    radius_deg : float
        Search radius in degrees (approx 0.005° ≈ 500 m).
    terminal_name : str | None
        Optional terminal name for name-based filtering.

    Returns
    -------
    str
        Overpass QL query string.
    """
    bbox_str: str = _bbox_str_from_point(lat, lon, radius_deg)

    # Build name filter clause if available
    name_filter: str = ""
    if terminal_name:
        safe_name: str = terminal_name.replace('"', '\\"')
        name_filter = f'["name"~"{safe_name}",i]'

    query: str = f"""
    [out:json][timeout:60];
    (
      // Broad search — all port/industrial polygons
      way["landuse"="port"]({bbox_str});
      relation["landuse"="port"]({bbox_str});
      way["industrial"="port"]({bbox_str});
      relation["industrial"="port"]({bbox_str});
      way["landuse"="harbour"]({bbox_str});
      relation["landuse"="harbour"]({bbox_str});
      way["cargo"="container"]({bbox_str});
      relation["cargo"="container"]({bbox_str});
      way["port"="cargo"]({bbox_str});
      relation["port"="cargo"]({bbox_str});
      way["landuse"="industrial"]["industrial"="port"]({bbox_str});
      relation["landuse"="industrial"]["industrial"="port"]({bbox_str});
    """

    if name_filter:
        query += f"""
      // Name-based search
      way{name_filter}({bbox_str});
      relation{name_filter}({bbox_str});
    """

    query += """
    );
    out geom;
    >;
    out skel qt;
    """
    return query


def _build_enclosing_polygon_query(
    lat: float,
    lon: float,
    radius_m: int = 500,
) -> str:
    """Build an Overpass query for any polygon enclosing/near a point.

    This is the **fallback** used when the tag-filtered terminal query
    returns no results.  It targets the most common OSM polygon tags
    that could represent a terminal or industrial area.

    Parameters
    ----------
    lat : float
        Latitude of the terminal node.
    lon : float
        Longitude of the terminal node.
    radius_m : int
        Search radius in metres (default 500).

    Returns
    -------
    str
        Overpass QL query string.
    """
    around: str = f"around:{radius_m},{lat},{lon}"
    query: str = f"""
    [out:json][timeout:60];
    (
      // Industrial areas (most common terminal-enclosing polygons)
      way["landuse"="industrial"]({around});
      relation["landuse"="industrial"]({around});

      // Port / harbour areas
      way["landuse"="port"]({around});
      relation["landuse"="port"]({around});
      way["landuse"="harbour"]({around});
      relation["landuse"="harbour"]({around});

      // Commercial / logistics areas
      way["landuse"="commercial"]({around});
      relation["landuse"="commercial"]({around});
      way["man_made"="works"]({around});
      relation["man_made"="works"]({around});

      // Generic industrial tag
      way["industrial"]({around});
      relation["industrial"]({around});
    );
    out geom;
    >;
    out skel qt;
    """
    return query


def _bbox_str_from_point(
    lat: float,
    lon: float,
    radius_deg: float,
) -> str:
    """Create Overpass bbox string from a point and radius in degrees.

    Parameters
    ----------
    lat : float
        Centre latitude.
    lon : float
        Centre longitude.
    radius_deg : float
        Half-width of the bbox in degrees.

    Returns
    -------
    str
        Comma-separated bbox ``"min_lat,min_lon,max_lat,max_lon"``.
    """
    return (
        f"{lat - radius_deg},{lon - radius_deg},"
        f"{lat + radius_deg},{lon + radius_deg}"
    )


# ---------------------------------------------------------------------------
# Polygon fetching
# ---------------------------------------------------------------------------

def _fetch_terminal_polygon(
    lat: float,
    lon: float,
    terminal_name: str | None = None,
    radius_deg: float = SEARCH_RADIUS_DEG,
    cached_gdf: gpd.GeoDataFrame | None = None,
    bulk_data: dict | None = None,
) -> dict | None:
    """Fetch the best matching OSM terminal polygon for a point.

    Strategy (ordered by priority):
    1. Search *bulk_data["terminals"]* locally (no API call).
    2. Check *cached_gdf* (spatial index, then name matching).
    3. Query Overpass with tag-filtered terminal query.
    4. **Fallback**: query Overpass for any enclosing polygon
       (industrial/port/harbour) near the point.
    5. Among results, pick by name match first, then closest centroid.

    Parameters
    ----------
    lat : float
        Latitude of the terminal node.
    lon : float
        Longitude of the terminal node.
    terminal_name : str | None
        Optional terminal name for improved matching.
    radius_deg : float
        Search radius in degrees for the tag-filtered query.
    cached_gdf : gpd.GeoDataFrame | None
        Pre-fetched polygon cache for fast lookups.
    bulk_data : dict | None
        Optional dict with keys ``"terminals"``, ``"waterways"``,
        ``"railways"`` containing region-wide bulk OSM GeoDataFrames.
        When present, API calls are skipped entirely.

    Returns
    -------
    dict | None
        Dict with ``osm_id``, ``geometry``, ``tags``, ``area_m2``
        or ``None`` if nothing found.
    """
    # 0. Use bulk download (fastest — no API call at all)
    if bulk_data and "terminals" in bulk_data:
        from preprocessing.bulk_osm import find_terminal_polygon_in_bulk
        result = find_terminal_polygon_in_bulk(
            bulk_data["terminals"], lat, lon, terminal_name, radius_deg
        )
        if result:
            return result
        # Widen search once before falling through
        result = find_terminal_polygon_in_bulk(
            bulk_data["terminals"], lat, lon, terminal_name, radius_deg * 3
        )
        if result:
            return result
        logger.info("  No polygon in bulk data; falling back to cache/API.")

    # 1. Try cache
    gdf: gpd.GeoDataFrame = _search_cache(
        lat, lon, terminal_name, radius_deg, cached_gdf
    )

    # 2. Tag-filtered Overpass query
    if gdf.empty:
        query: str = _build_terminal_around_query(
            lat, lon, radius_deg, terminal_name
        )
        gdf = fetch_osm_data(query)

    # 3. Fallback — enclosing polygon query
    if gdf.empty:
        logger.info(
            "  Tag-filtered query empty; trying enclosing polygon fallback"
        )
        time.sleep(API_DELAY)
        fallback_query: str = _build_enclosing_polygon_query(lat, lon)
        gdf = fetch_osm_data(fallback_query)

    # 4. Select best polygon from results
    return _select_best_polygon(gdf, lat, lon, terminal_name)


def _search_cache(
    lat: float,
    lon: float,
    terminal_name: str | None,
    radius_deg: float,
    cached_gdf: gpd.GeoDataFrame | None,
) -> gpd.GeoDataFrame:
    """Search the polygon cache by spatial index, then by name.

    Parameters
    ----------
    lat : float
        Latitude.
    lon : float
        Longitude.
    terminal_name : str | None
        Optional name for fallback matching.
    radius_deg : float
        Search radius in degrees.
    cached_gdf : gpd.GeoDataFrame | None
        Cache to search.

    Returns
    -------
    gpd.GeoDataFrame
        Matching rows (may be empty).
    """
    if cached_gdf is None or cached_gdf.empty:
        return gpd.GeoDataFrame()

    # Spatial index search
    point: Point = Point(lon, lat)
    search_box = point.buffer(radius_deg)
    min_lon, min_lat, max_lon, max_lat = search_box.bounds
    gdf: gpd.GeoDataFrame = cached_gdf.cx[min_lon:max_lon, min_lat:max_lat].copy()

    # Name fallback inside cache
    if gdf.empty and terminal_name and "terminal_name" in cached_gdf.columns:
        name_lower: str = terminal_name.lower()
        mask = cached_gdf["terminal_name"].str.lower().str.contains(
            name_lower, na=False
        )
        gdf = cached_gdf[mask].copy()

    return gdf


def _select_best_polygon(
    gdf: gpd.GeoDataFrame,
    lat: float,
    lon: float,
    terminal_name: str | None,
) -> dict | None:
    """Pick the best polygon from a candidate GeoDataFrame.

    Priority: name match → closest centroid.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Candidate polygons.
    lat : float
        Terminal latitude.
    lon : float
        Terminal longitude.
    terminal_name : str | None
        Terminal name for name-based matching.

    Returns
    -------
    dict | None
        Best polygon dict or ``None``.
    """
    if gdf.empty:
        return None

    # Filter to polygons only
    poly_mask = gdf.geometry.apply(
        lambda g: isinstance(g, (Polygon, MultiPolygon))
    )
    polygons: gpd.GeoDataFrame = gdf[poly_mask].copy()
    if polygons.empty:
        return None

    # Compute areas if missing or zero
    if "area_m2" not in polygons.columns or (polygons["area_m2"] <= 0.0).any():
        polygons = _compute_polygon_areas(polygons)

    point: Point = Point(lon, lat)
    best = _match_by_name(polygons, terminal_name)

    if best is None:
        best = _match_by_distance(polygons, point)

    if best is None:
        return None

    return {
        "osm_id": best.get("osm_id"),
        "geometry": best.geometry,
        "tags": best.get("tags", {}),
        "area_m2": best.get("area_m2", 0.0),
    }


def _compute_polygon_areas(
    polygons: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Compute area in m² for polygons using UTM projection.

    Parameters
    ----------
    polygons : gpd.GeoDataFrame
        Polygons in EPSG:4326.

    Returns
    -------
    gpd.GeoDataFrame
        Input DataFrame with ``area_m2`` column added.
    """
    try:
        utm_crs = polygons.estimate_utm_crs()
        polygons_proj = polygons.to_crs(utm_crs)
        polygons["area_m2"] = polygons_proj.geometry.area
    except Exception as e:
        logger.warning(f"UTM estimation failed ({e}). Falling back to EPSG:3857.")
        polygons_proj = polygons.to_crs("EPSG:3857")
        polygons["area_m2"] = polygons_proj.geometry.area
    return polygons


def _match_by_name(
    polygons: gpd.GeoDataFrame,
    terminal_name: str | None,
) -> "gpd.GeoSeries | None":
    """Try to match a polygon by its OSM name tag.

    Parameters
    ----------
    polygons : gpd.GeoDataFrame
        Candidate polygons.
    terminal_name : str | None
        Name to match.

    Returns
    -------
    gpd.GeoSeries | None
        Best row or ``None``.
    """
    if not terminal_name:
        return None

    name_lower: str = terminal_name.lower()
    for _, row in polygons.iterrows():
        tags: dict = row.get("tags", {})
        if isinstance(tags, dict):
            osm_name: str = tags.get("name", "").lower()
            if osm_name and (name_lower in osm_name or osm_name in name_lower):
                return row
    return None


def _match_by_distance(
    polygons: gpd.GeoDataFrame,
    point: Point,
) -> "gpd.GeoSeries | None":
    """Pick the polygon whose centroid is closest to *point*.

    Parameters
    ----------
    polygons : gpd.GeoDataFrame
        Candidate polygons.
    point : Point
        Reference point.

    Returns
    -------
    gpd.GeoSeries | None
        Closest row or ``None``.
    """
    try:
        # 1. Direct Point Containment
        contains_mask = polygons.geometry.contains(point)
        if contains_mask.any():
            return polygons[contains_mask].iloc[0]

        # 2. Centroid distance fallback
        utm_crs = polygons.estimate_utm_crs()
        polygons_proj = polygons.to_crs(utm_crs)
        point_proj = (
            gpd.GeoSeries([point], crs="EPSG:4326")
            .to_crs(utm_crs)
            .iloc[0]
        )
        polygons["dist"] = polygons_proj.geometry.centroid.distance(point_proj)
    except Exception as exc:
        logger.warning(
            f"UTM mapping failed: {exc}. Using degree-based fallback."
        )
        polygons["dist"] = polygons.geometry.centroid.distance(point)

    best_idx = polygons["dist"].idxmin()
    return polygons.loc[best_idx]


# ---------------------------------------------------------------------------
# Infrastructure measurement
# ---------------------------------------------------------------------------

def _fetch_and_measure(
    terminal_gdf: gpd.GeoDataFrame,
    query_builder: Callable[[tuple[float, float, float, float]], str],
    bbox: tuple[float, float, float, float],
    infra_type: str,
    length_column: str,
    bulk_gdf: gpd.GeoDataFrame | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
) -> float:
    """Measure infrastructure intersection using local bulk data or Overpass.

    When *bulk_gdf* is provided (pre-downloaded region-wide GeoDataFrame),
    the function clips it locally around the terminal and skips any API call.
    Otherwise it falls back to the original Overpass query.

    Parameters
    ----------
    terminal_gdf : gpd.GeoDataFrame
        Single-row GeoDataFrame of the terminal polygon.
    query_builder : Callable
        Function that accepts a bbox and returns an Overpass query.
        Ignored when *bulk_gdf* is given.
    bbox : tuple[float, float, float, float]
        Bounding box ``(min_lat, min_lon, max_lat, max_lon)``.
        Used for the API fallback only.
    infra_type : str
        Label for the infrastructure type (``"waterway"`` or ``"railway"``).
    length_column : str
        Column name to read from the analysed output.
    bulk_gdf : gpd.GeoDataFrame | None
        Pre-downloaded region-wide infrastructure GeoDataFrame.  When
        present, API calls are skipped.
    lat : float
        Terminal latitude – used to spatially clip *bulk_gdf*.
    lon : float
        Terminal longitude – used to spatially clip *bulk_gdf*.

    Returns
    -------
    dict[str, float]
        Dictionary of intersection lengths (total, internal, external) in metres.
    """
    try:
        # --- use bulk data if available (no API call) ---
        if bulk_gdf is not None and not bulk_gdf.empty:
            from preprocessing.bulk_osm import filter_bulk_near_point
            infra_gdf = filter_bulk_near_point(
                bulk_gdf, lat, lon, radius_deg=0.02
            )
        else:
            # --- fall back to live Overpass query ---
            query: str = query_builder(bbox)
            time.sleep(API_DELAY * 1.5)
            infra_gdf = fetch_osm_data(query)

        if not infra_gdf.empty:
            # For waterway, we use a 150m external buffer as requested.
            # For railway, external is OFF by default in the geometry processor.
            buffer_dist = 150.0 if infra_type == "waterway" else 25.0
            
            analysed = intersect_terminals_with_infrastructure(
                terminal_gdf.copy(), infra_gdf, infra_type,
                use_external=True,  # Explicitly enable for rail to catch spurs
                buffer_distance=buffer_dist,
            )
            
            # The geometry processor uses infra_type as prefix (waterway or railway)
            pfx = infra_type
            res = {
                length_column: float(analysed[f"{pfx}_length"].iloc[0]),
                f"{length_column}_internal": float(analysed[f"{pfx}_length_internal"].iloc[0]),
                f"{length_column}_external": float(analysed[f"{pfx}_length_external"].iloc[0]),
            }
            return res
    except Exception as exc:
        logger.warning(f"{infra_type.capitalize()} analysis failed: {exc}")

    return {length_column: 0.0, f"{length_column}_internal": 0.0, f"{length_column}_external": 0.0}


def _clean_service_network(network: any) -> str:
    """Clean service network string by removing 'sea' and standardizing delimiters."""
    import pandas as pd
    if pd.isna(network) or not isinstance(network, str):
        return "general"
    
    parts = [p.strip().lower() for p in network.replace(";", ",").split(",")]
    # Remove 'sea' if present
    filtered = [p for p in parts if p and p != "sea"]
    
    if not filtered:
        return "general"
    
    return ",".join(sorted(filtered))


def _analyse_infrastructure(
    terminal_gdf: gpd.GeoDataFrame,
    lat: float,
    lon: float,
    radius_deg: float = SEARCH_RADIUS_DEG,
    bulk_data: dict | None = None,
) -> dict[str, float]:
    """Compute quay and rail lengths for a terminal polygon.

    When *bulk_data* is supplied the infrastructure is measured against
    the pre-downloaded regional GeoDataFrames without any API calls.

    Parameters
    ----------
    terminal_gdf : gpd.GeoDataFrame
        Single-row GeoDataFrame of the terminal polygon.
    lat : float
        Centre latitude for the infrastructure search bbox.
    lon : float
        Centre longitude.
    radius_deg : float
        Half-width of the search bbox in degrees.
    bulk_data : dict | None
        Optional dict with keys ``"waterways"`` and ``"railways"``
        containing region-wide bulk OSM GeoDataFrames.  When present,
        API calls are skipped.

    Returns
    -------
    dict[str, float]
    """
    bbox: tuple[float, float, float, float] = (
        lat - radius_deg * 2,
        lon - radius_deg * 2,
        lat + radius_deg * 2,
        lon + radius_deg * 2,
    )

    bulk_water = bulk_data.get("waterways") if bulk_data else None
    bulk_rail  = bulk_data.get("railways")  if bulk_data else None

    water_stats = _fetch_and_measure(
        terminal_gdf, build_waterway_query, bbox,
        infra_type="waterway", length_column="waterway_length",
        bulk_gdf=bulk_water, lat=lat, lon=lon,
    )
    rail_stats = _fetch_and_measure(
        terminal_gdf, build_railway_query, bbox,
        infra_type="railway", length_column="rail_length",
        bulk_gdf=bulk_rail, lat=lat, lon=lon,
    )

    return {
        **water_stats,
        **rail_stats,
        "total_crane_length": water_stats["waterway_length"] + rail_stats["rail_length"],
    }
