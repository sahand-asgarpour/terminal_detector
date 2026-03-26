"""
Bulk OSM data downloader for regional terminal enrichment.

Instead of issuing one API call per terminal, this module makes a small
number of large bounding-box queries that cover the entire input dataset
and stores the results in memory as GeoDataFrames.

The enrichment loop then performs fast local spatial operations (clip /
sjoin) against these in-memory frames — no repeated network calls.

Usage
-----
    from preprocessing.bulk_osm import download_bulk_osm

    bulk = download_bulk_osm(features, margin_deg=0.1)
    # bulk["terminals"]  -> industrial/port polygon GeoDataFrame
    # bulk["waterways"]  -> waterway GeoDataFrame
    # bulk["railways"]   -> railway GeoDataFrame
"""

import logging
import time
from typing import Optional

import geopandas as gpd

from terminal_detector.osm_query import fetch_osm_data

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Delay between consecutive bulk queries (seconds) so we do not hammer the API
_BULK_DELAY: float = 5.0


# ---------------------------------------------------------------------------
# Overpass query builders (broad bounding-box, no name filter)
# ---------------------------------------------------------------------------

def _build_terminal_bbox_query(bbox_str: str) -> str:
    """Build an Overpass query for all industrial / port / harbour polygons.

    Parameters
    ----------
    bbox_str : str
        Overpass-style ``"min_lat,min_lon,max_lat,max_lon"`` string.

    Returns
    -------
    str
        Overpass QL query.
    """
    return f"""
    [out:json][timeout:180];
    (
      way["landuse"="port"]({bbox_str});
      relation["landuse"="port"]({bbox_str});
      way["industrial"="port"]({bbox_str});
      relation["industrial"="port"]({bbox_str});
      way["landuse"="harbour"]({bbox_str});
      relation["landuse"="harbour"]({bbox_str});
      way["landuse"="industrial"]({bbox_str});
      relation["landuse"="industrial"]({bbox_str});
      way["cargo"="container"]({bbox_str});
      relation["cargo"="container"]({bbox_str});
      way["port"="cargo"]({bbox_str});
      relation["port"="cargo"]({bbox_str});
      way["amenity"="terminal"]({bbox_str});
      relation["amenity"="terminal"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """


def _build_waterway_bbox_query(bbox_str: str) -> str:
    """Build an Overpass query for all waterways / docks.

    Parameters
    ----------
    bbox_str : str
        Overpass-style bbox string.

    Returns
    -------
    str
        Overpass QL query.
    """
    return f"""
    [out:json][timeout:180];
    (
      way["waterway"="river"]({bbox_str});
      way["waterway"="canal"]({bbox_str});
      way["waterway"="dock"]({bbox_str});
      way["waterway"="basin"]({bbox_str});
      relation["waterway"="river"]({bbox_str});
      relation["waterway"="dock"]({bbox_str});
      relation["landuse"="dock"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """


def _build_railway_bbox_query(bbox_str: str) -> str:
    """Build an Overpass query for all railways / tram lines.

    Parameters
    ----------
    bbox_str : str
        Overpass-style bbox string.

    Returns
    -------
    str
        Overpass QL query.
    """
    return f"""
    [out:json][timeout:180];
    (
      way["railway"="rail"]({bbox_str});
      way["railway"="yard"]({bbox_str});
      way["railway"="siding"]({bbox_str});
      way["railway"="industrial"]({bbox_str});
      relation["railway"="rail"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """


# ---------------------------------------------------------------------------
# Bounding box helpers
# ---------------------------------------------------------------------------

def _compute_bbox(
    features: list[dict],
    margin_deg: float = 0.1,
) -> tuple[float, float, float, float]:
    """Compute a padded bounding box covering all input terminal nodes.

    Parameters
    ----------
    features : list[dict]
        GeoJSON feature dicts with ``Point`` geometries.
    margin_deg : float
        Padding in degrees added on each side.

    Returns
    -------
    tuple[float, float, float, float]
        ``(min_lat, min_lon, max_lat, max_lon)``
    """
    lats = [
        f["geometry"]["coordinates"][1]
        for f in features
        if f.get("geometry") and f["geometry"].get("type") == "Point"
    ]
    lons = [
        f["geometry"]["coordinates"][0]
        for f in features
        if f.get("geometry") and f["geometry"].get("type") == "Point"
    ]
    if not lats:
        raise ValueError("No point geometries found in features.")
    return (
        min(lats) - margin_deg,
        min(lons) - margin_deg,
        max(lats) + margin_deg,
        max(lons) + margin_deg,
    )


def _bbox_overpass_str(
    min_lat: float,
    min_lon: float,
    max_lat: float,
    max_lon: float,
) -> str:
    """Format a tuple as an Overpass bbox string.

    Parameters
    ----------
    min_lat : float
        Minimum latitude.
    min_lon : float
        Minimum longitude.
    max_lat : float
        Maximum latitude.
    max_lon : float
        Maximum longitude.

    Returns
    -------
    str
        Overpass-style ``"min_lat,min_lon,max_lat,max_lon"`` string.
    """
    return f"{min_lat},{min_lon},{max_lat},{max_lon}"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def download_bulk_osm(
    features: list[dict],
    margin_deg: float = 0.1,
    cache_path: Optional[str] = None,
) -> dict[str, gpd.GeoDataFrame]:
    """Download all relevant OSM data for the region in a few bulk queries.

    Parameters
    ----------
    features : list[dict]
        Input terminal node GeoJSON features used to compute the extent.
    margin_deg : float
        Padding added around the extent before querying.
    cache_path : str | None
        Optional path to a GeoPackage file.  If provided and the file
        exists, data is loaded from cache.  On first run the downloaded
        data is saved there for re-use.

    Returns
    -------
    dict[str, gpd.GeoDataFrame]
        Keys: ``"terminals"``, ``"waterways"``, ``"railways"``.
    """
    import os

    if cache_path and os.path.exists(cache_path):
        logger.info(f"Loading bulk OSM data from cache: {cache_path}")
        return {
            "terminals": gpd.read_file(cache_path, layer="terminals"),
            "waterways": gpd.read_file(cache_path, layer="waterways"),
            "railways":  gpd.read_file(cache_path, layer="railways"),
        }

    min_lat, min_lon, max_lat, max_lon = _compute_bbox(features, margin_deg)
    bbox_str = _bbox_overpass_str(min_lat, min_lon, max_lat, max_lon)

    logger.info(
        f"Bulk OSM extent: lat [{min_lat:.3f}, {max_lat:.3f}], "
        f"lon [{min_lon:.3f}, {max_lon:.3f}]"
    )

    results: dict[str, gpd.GeoDataFrame] = {}

    for label, query_fn in [
        ("terminals", _build_terminal_bbox_query),
        ("waterways", _build_waterway_bbox_query),
        ("railways",  _build_railway_bbox_query),
    ]:
        logger.info(f"Fetching bulk {label} from Overpass API…")
        query = query_fn(bbox_str)
        gdf = fetch_osm_data(query)
        logger.info(f"  → {len(gdf)} {label} features downloaded")
        results[label] = gdf
        time.sleep(_BULK_DELAY)

    if cache_path:
        logger.info(f"Saving bulk OSM data to {cache_path}")
        for layer, gdf in results.items():
            if not gdf.empty:
                gdf.to_file(cache_path, layer=layer, driver="GPKG")

    return results


# ---------------------------------------------------------------------------
# Local spatial helpers (used by enrichment pipeline)
# ---------------------------------------------------------------------------

def filter_bulk_near_point(
    bulk_gdf: gpd.GeoDataFrame,
    lat: float,
    lon: float,
    radius_deg: float = 0.01,
) -> gpd.GeoDataFrame:
    """Return rows from a bulk GeoDataFrame within radius of a point.

    Parameters
    ----------
    bulk_gdf : gpd.GeoDataFrame
        One of the bulk frames (terminals / waterways / railways).
    lat : float
        Target latitude.
    lon : float
        Target longitude.
    radius_deg : float
        Search radius in degrees (≈ 1 km at mid-latitudes for 0.01).

    Returns
    -------
    gpd.GeoDataFrame
        Subset of rows whose geometry intersects the search box.
    """
    if bulk_gdf is None or bulk_gdf.empty:
        return gpd.GeoDataFrame()

    point = gpd.points_from_xy([lon], [lat])[0]
    box = point.buffer(radius_deg)
    min_lon_, min_lat_, max_lon_, max_lat_ = box.bounds

    try:
        return bulk_gdf.cx[min_lon_:max_lon_, min_lat_:max_lat_].copy()
    except Exception:
        return gpd.GeoDataFrame()


def find_terminal_polygon_in_bulk(
    bulk_terminals: gpd.GeoDataFrame,
    lat: float,
    lon: float,
    terminal_name: Optional[str] = None,
    radius_deg: float = 0.01,
) -> Optional[dict]:
    """Find the best matching terminal polygon from the bulk download.

    Searches a pre-downloaded GeoDataFrame of industrial/port polygons
    and picks the best match for a given point.  This replaces the per-
    terminal ``_fetch_terminal_polygon`` Overpass call.

    Priority
    --------
    1. Name match inside spatial candidates
    2. Point-containment (terminal node falls inside polygon)
    3. Closest centroid

    Parameters
    ----------
    bulk_terminals : gpd.GeoDataFrame
        Bulk-downloaded polygons (all industrial/port features for region).
    lat : float
        Terminal latitude.
    lon : float
        Terminal longitude.
    terminal_name : str | None
        Optional name for name-based filtering.
    radius_deg : float
        Search radius in degrees.

    Returns
    -------
    dict | None
        Polygon record dict with keys ``osm_id``, ``geometry``,
        ``tags``, ``area_m2``.  ``None`` if nothing found.
    """
    from preprocessing.enrichment_utils import _compute_polygon_areas, _select_best_polygon

    candidates = filter_bulk_near_point(bulk_terminals, lat, lon, radius_deg)
    
    # Progressively widen search up to 10x radius before giving up
    multiplier = 1
    while candidates.empty and multiplier < 10:
        multiplier += 1
        candidates = filter_bulk_near_point(
            bulk_terminals, lat, lon, radius_deg * multiplier
        )

    if candidates.empty:
        return None

    # Keep only polygon geometries
    from shapely.geometry import Polygon, MultiPolygon
    poly_mask = candidates.geometry.apply(
        lambda g: isinstance(g, (Polygon, MultiPolygon))
    )
    candidates = candidates[poly_mask].copy()
    if candidates.empty:
        return None

    # Ensure area column is present and correct
    if "area_m2" not in candidates.columns or (candidates["area_m2"] <= 0.0).any():
        candidates = _compute_polygon_areas(candidates)

    return _select_best_polygon(candidates, lat, lon, terminal_name)
