"""
OSM data extraction module using Overpass API.

This module provides functions to query OpenStreetMap data for container terminals,
waterways, canals, and railway infrastructure using the Overpass API.
"""

import logging
import time
from typing import Dict, List, Tuple, Optional

import geopandas as gpd
import requests
from shapely.geometry import shape, Point, LineString, Polygon, MultiPolygon
import pandas as pd

from .utils import WATERWAY_TYPES, WATER_TYPES, RAILWAY_TYPES

logger = logging.getLogger(__name__)

# Overpass API endpoint
OVERPASS_URL = "https://overpass.kumi.systems/api/interpreter"


def build_terminal_query(bbox: Tuple[float, float, float, float]) -> str:
    """
    Build Overpass QL query for container terminals.
    
    This query searches for various combinations of OSM tags that indicate
    container terminals, including:
    - industrial=port + cargo=container
    - landuse=port + cargo=container
    - port=cargo + cargo=container
    - landuse=industrial + industrial=port + cargo=container
    
    Parameters
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
        
    Returns
    -------
    str
        Overpass QL query string
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    
    query = f"""
    [out:json][timeout:90];
    (
      // BROAD NET: All port-related areas (OR logic)
      
      // Landuse port (widest net - includes all port areas)
      way["landuse"="port"]({bbox_str});
      relation["landuse"="port"]({bbox_str});
      
      // Industrial port
      way["industrial"="port"]({bbox_str});
      relation["industrial"="port"]({bbox_str});
      
      // Industrial landuse that's also a port
      way["landuse"="industrial"]["industrial"="port"]({bbox_str});
      relation["landuse"="industrial"]["industrial"="port"]({bbox_str});
      
      // Specific cargo handling (these are more certain to be container terminals)
      way["cargo"="container"]({bbox_str});
      relation["cargo"="container"]({bbox_str});
      way["cargo:container"="yes"]({bbox_str});
      relation["cargo:container"="yes"]({bbox_str});
      
      // Port with cargo designation
      way["port"="cargo"]({bbox_str});
      relation["port"="cargo"]({bbox_str});
      
      // Harbour areas
      way["landuse"="harbour"]({bbox_str});
      relation["landuse"="harbour"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """
    
    return query


def build_waterway_query(bbox: Tuple[float, float, float, float]) -> str:
    """
    Build Overpass QL query for waterways and water bodies (POLYGON FEATURES).
    
    This query focuses on polygon water features that are suitable for
    intersection analysis with terminal polygons.
    
    Parameters
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
        
    Returns
    -------
    str
        Overpass QL query string
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    
    query = f"""
    [out:json][timeout:60];
    (
      // Natural water bodies (POLYGONS)
      way["natural"="water"]({bbox_str});
      relation["natural"="water"]({bbox_str});
      
      // Waterway polygons (riverbank, dock, canal areas)
      way["waterway"="riverbank"]({bbox_str});
      relation["waterway"="riverbank"]({bbox_str});
      way["waterway"="dock"]({bbox_str});
      relation["waterway"="dock"]({bbox_str});
      way["waterway"="canal"]["area"="yes"]({bbox_str});
      relation["waterway"="canal"]({bbox_str});
      
      // Basin and harbour areas
      way["landuse"="basin"]({bbox_str});
      relation["landuse"="basin"]({bbox_str});
      way["landuse"="harbour"]({bbox_str});
      relation["landuse"="harbour"]({bbox_str});
      
      // Marina areas
      way["leisure"="marina"]({bbox_str});
      relation["leisure"="marina"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """
    
    return query


def build_railway_query(bbox: Tuple[float, float, float, float]) -> str:
    """
    Build Overpass QL query for railway infrastructure (POLYGON/AREA FEATURES).
    
    This query focuses on railway areas and yards that are suitable for
    intersection analysis with terminal polygons.
    
    Parameters
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
        
    Returns
    -------
    str
        Overpass QL query string
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    bbox_str = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    
    query = f"""
    [out:json][timeout:60];
    (
      // Railway landuse areas (POLYGONS)
      way["landuse"="railway"]({bbox_str});
      relation["landuse"="railway"]({bbox_str});
      
      // Railway yards and sidings
      way["railway"~"yard|siding|spur|industrial|service|connector"]({bbox_str});
      relation["railway"~"yard|siding|spur|industrial|service|connector"]({bbox_str});

      // Filtered rail lines (even if NOT areas)
      way["railway"="rail"]["service"~"spur|yard|siding|industrial|service"]({bbox_str});
      
      // Some simple service tags to catch terminal tracks
      way["service"~"spur|yard|siding|industrial"]({bbox_str});
    );
    out geom;
    >;
    out skel qt;
    """
    
    return query


def fetch_osm_data(
    query: str,
    max_retries: int = 5,
    retry_delay: int = 30
) -> gpd.GeoDataFrame:
    """
    Fetch OSM data from Overpass API and convert to GeoDataFrame.
    
    Parameters
    ----------
    query : str
        Overpass QL query string
    max_retries : int, optional
        Maximum number of retry attempts, by default 5
    retry_delay : int, optional
        Base delay between retries in seconds, by default 30.
        Uses exponential backoff (delay * 2^attempt).
        
    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame containing the query results
        
    Raises
    ------
    requests.RequestException
        If the API request fails after all retries
    """
    for attempt in range(max_retries):
        try:
            logger.info(f"Fetching OSM data (attempt {attempt + 1}/{max_retries})...")
            # Overpass can be slow for complex areas (Rotterdam), 60s is standard
            response = requests.post(
                OVERPASS_URL,
                data={"data": query},
                timeout=60
            )
            
            # Explicitly handle rate limiting or server overload
            if response.status_code in (429, 504):
                sleep_time = retry_delay * (2 ** attempt)
                logger.warning(f"Overpass {response.status_code}: Server busy. Waiting {sleep_time}s...")
                time.sleep(sleep_time)
                continue
                
            response.raise_for_status()
            
            data = response.json()
            logger.info(f"Received {len(data.get('elements', []))} elements from Overpass API")
            
            return _convert_overpass_to_gdf(data)
            
        except (requests.RequestException, ValueError) as e:
            sleep_time = retry_delay * (2 ** attempt)
            logger.warning(f"Request failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                logger.warning(f"Retrying in {sleep_time} seconds...")
                time.sleep(sleep_time)
            else:
                logger.error("Max retries reached for Overpass query.")
                return gpd.GeoDataFrame(columns=['geometry', 'osm_id', 'tags'], crs="EPSG:4326")
    
    return gpd.GeoDataFrame(columns=['geometry', 'osm_id', 'tags'], crs="EPSG:4326")
    
    # Should not reach here
    return gpd.GeoDataFrame(columns=['geometry', 'osm_id', 'tags'], crs="EPSG:4326")


def _convert_overpass_to_gdf(data: Dict) -> gpd.GeoDataFrame:
    """
    Convert Overpass API JSON response to GeoDataFrame.
    
    Parameters
    ----------
    data : Dict
        Overpass API JSON response
        
    Returns
    -------
    gpd.GeoDataFrame
        GeoDataFrame with geometry and tags
    """
    elements = data.get('elements', [])
    
    if not elements:
        logger.warning("No elements found in Overpass response")
        return gpd.GeoDataFrame(columns=['geometry', 'osm_id', 'tags'], crs="EPSG:4326")
    
    features = []
    
    for element in elements:
        # Skip nodes without tags (they're part of ways)
        if element['type'] == 'node' and 'tags' not in element:
            continue
        
        try:
            geom = _extract_geometry(element)
            if geom is None:
                continue
            
            features.append({
                'geometry': geom,
                'osm_id': element.get('id'),
                'osm_type': element.get('type'),
                'tags': element.get('tags', {})
            })
        except Exception as e:
            logger.warning(f"Failed to process element {element.get('id')}: {e}")
            continue
    
    if not features:
        logger.warning("No valid features extracted from Overpass response")
        return gpd.GeoDataFrame(columns=['geometry', 'osm_id', 'tags'], crs="EPSG:4326")
    
    gdf = gpd.GeoDataFrame(features, crs="EPSG:4326")
    
    # Remove duplicates based on osm_id
    gdf = gdf.drop_duplicates(subset=['osm_id'])
    
    return gdf


def _extract_geometry(element: Dict) -> Optional[object]:
    """
    Extract Shapely geometry from Overpass element.
    
    Parameters
    ----------
    element : Dict
        Overpass API element
        
    Returns
    -------
    Optional[object]
        Shapely geometry object or None if extraction fails
    """
    elem_type = element.get('type')
    
    if elem_type == 'node':
        lat = element.get('lat')
        lon = element.get('lon')
        if lat is not None and lon is not None:
            return Point(lon, lat)
    
    elif elem_type == 'way':
        if 'geometry' in element:
            coords = [(node['lon'], node['lat']) for node in element['geometry']]
            if len(coords) < 2:
                return None
            
            # Check if it's a closed way (polygon)
            if len(coords) >= 4 and coords[0] == coords[-1]:
                return Polygon(coords)
            else:
                return LineString(coords)
    
    elif elem_type == 'relation':
        # For relations, try to build polygon from members
        if 'members' in element:
            try:
                # This is simplified; full relation handling is complex
                outer_ways = []
                for member in element['members']:
                    if member.get('role') == 'outer' and 'geometry' in member:
                        coords = [(node['lon'], node['lat']) for node in member['geometry']]
                        if len(coords) >= 2:
                            outer_ways.append(coords)
                
                if outer_ways:
                    # Try to create a polygon from the outer ways
                    if len(outer_ways) == 1 and len(outer_ways[0]) >= 4:
                        return Polygon(outer_ways[0])
                    # For multiple ways, try to merge them
                    # This is a simplified approach
                    all_coords = []
                    for way in outer_ways:
                        all_coords.extend(way)
                    if len(all_coords) >= 4:
                        try:
                            return Polygon(all_coords)
                        except:
                            pass
            except Exception as e:
                logger.debug(f"Failed to build geometry from relation: {e}")
                return None
    
    return None
