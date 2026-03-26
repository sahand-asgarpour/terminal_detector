"""
Geometry processing module for analyzing container terminals.

This module provides functions for geometric operations including intersection
analysis, length calculations, and crane placement line extraction.
"""

import logging
from typing import List, Tuple, Optional, Union

import geopandas as gpd
import numpy as np
from shapely.geometry import (
    LineString,
    Polygon,
    MultiPolygon,
    MultiLineString,
    Point,
    GeometryCollection
)
from shapely.ops import unary_union, linemerge
import pandas as pd

logger = logging.getLogger(__name__)


def calculate_intersection_length(
    terminal: Union[Polygon, MultiPolygon],
    infrastructure: Union[LineString, Polygon, MultiPolygon, MultiLineString]
) -> float:
    """
    Calculate the length of intersection between a terminal and infrastructure.
    
    For terminal-waterway intersections, this represents potential waterway length.
    For terminal-railway intersections, this represents rail-side length.
    
    Parameters
    ----------
    terminal : Union[Polygon, MultiPolygon]
        Terminal polygon geometry
    infrastructure : Union[LineString, Polygon, MultiPolygon, MultiLineString]
        Infrastructure geometry (waterway or railway)
        
    Returns
    -------
    float
        Length of intersection in meters (approximate, using Web Mercator projection)
    """
    if not terminal.is_valid or not infrastructure.is_valid:
        logger.warning("Invalid geometry encountered in intersection calculation")
        return 0.0
    
    try:
        # Check if geometries intersect
        if not terminal.intersects(infrastructure):
            return 0.0
        
        # Get intersection
        intersection = terminal.intersection(infrastructure)
        
        # Calculate length based on intersection type
        if intersection.is_empty:
            return 0.0
        
        # Convert to Web Mercator (EPSG:3857) for metric calculations
        terminal_3857 = _convert_to_web_mercator_geom(terminal)
        infrastructure_3857 = _convert_to_web_mercator_geom(infrastructure)
        
        if terminal_3857 is None or infrastructure_3857 is None:
            return 0.0
        
        intersection_3857 = terminal_3857.intersection(infrastructure_3857)
        
        return _calculate_length_from_geometry(intersection_3857)
        
    except Exception as e:
        logger.warning(f"Error calculating intersection length: {e}")
        return 0.0


def find_crane_placement_line(
    terminal: Union[Polygon, MultiPolygon],
    infrastructure: Union[LineString, Polygon, MultiPolygon]
) -> Optional[LineString]:
    """
    Extract the line along which cranes can be placed.
    
    This is the intersection boundary between a terminal and waterway/railway.
    
    Parameters
    ----------
    terminal : Union[Polygon, MultiPolygon]
        Terminal polygon geometry
    infrastructure : Union[LineString, Polygon, MultiPolygon]
        Infrastructure geometry (waterway or railway)
        
    Returns
    -------
    Optional[LineString]
        LineString representing crane placement line, or None if no valid line
    """
    if not terminal.is_valid or not infrastructure.is_valid:
        return None
    
    try:
        if not terminal.intersects(infrastructure):
            return None
        
        # Get the boundary of the terminal
        terminal_boundary = terminal.boundary
        
        # Find where terminal boundary intersects with infrastructure
        if isinstance(infrastructure, LineString):
            # For line infrastructure, find intersection points and create line
            intersection = terminal_boundary.intersection(infrastructure)
        else:
            # For polygon infrastructure, find the shared boundary
            intersection = terminal.intersection(infrastructure)
            if isinstance(intersection, (Polygon, MultiPolygon)):
                # Get the boundary of the intersection
                intersection = intersection.boundary
        
        # Convert to LineString
        if isinstance(intersection, LineString):
            return intersection if not intersection.is_empty else None
        elif isinstance(intersection, MultiLineString):
            # Filter out empty lines before merge
            non_empty_lines = [line for line in intersection.geoms if not line.is_empty]
            if not non_empty_lines:
                return None
            return linemerge(non_empty_lines) if len(non_empty_lines) > 1 else non_empty_lines[0]
        elif isinstance(intersection, GeometryCollection):
            # Extract non-empty LineStrings from collection
            lines = [geom for geom in intersection.geoms if isinstance(geom, LineString) and not geom.is_empty]
            if lines:
                return linemerge(lines) if len(lines) > 1 else lines[0]
        
        return None
        
    except Exception as e:
        logger.warning(f"Error finding crane placement line: {e}")
        return None


def intersect_terminals_with_infrastructure(
    terminals: gpd.GeoDataFrame,
    infrastructure: gpd.GeoDataFrame,
    infra_type: str,
    use_internal: bool = True,
    use_external: Optional[bool] = None,
    buffer_distance: float = 15.0
) -> gpd.GeoDataFrame:
    """
    Intersect terminals with infrastructure using a granular internal/external technique.
    
    Parameters
    ----------
    terminals : gpd.GeoDataFrame
        GeoDataFrame containing terminal polygons
    infrastructure : gpd.GeoDataFrame
        GeoDataFrame containing infrastructure geometries
    infra_type : str
        Type of infrastructure ('waterway' or 'railway')
    use_internal : bool, optional
        Whether to include infrastructure strictly inside terminal. Default is True.
    use_external : bool, optional
        Whether to include infrastructure near boundary. 
        Default is True for waterways, False for railways.
    buffer_distance : float, optional
        Buffer distance in meters for external search. Default is 15.0m.
        For waterways, recommend 15.0m; for railways, recommend 50.0m.
        
    Returns
    -------
    gpd.GeoDataFrame
        Terminals GeoDataFrame with added columns for total, internal, and external lengths
    """
    length_col = f'{infra_type}_length'
    internal_col = f'{infra_type}_length_internal'
    external_col = f'{infra_type}_length_external'
    line_col = f'{infra_type}_line'
    
    # Set default external toggle if not provided
    if use_external is None:
        use_external = True if infra_type == 'waterway' else False

    if terminals.empty or infrastructure.empty:
        logger.info(f"No {infra_type} intersections to calculate (empty input)")
        for col in [length_col, internal_col, external_col]:
            terminals[col] = 0.0
        terminals[line_col] = None
        return terminals
    
    # Ensure both are in the same CRS
    if terminals.crs != infrastructure.crs:
        infrastructure = infrastructure.to_crs(terminals.crs)
    
    # Convert to projected CRS (UTM) for metric calculations
    try:
        utm_crs = terminals.estimate_utm_crs()
    except:
        utm_crs = "EPSG:3857"
    
    logger.info(f"Using CRS {utm_crs} for granular {infra_type} intersection analysis")
    
    terminals_proj = terminals.to_crs(utm_crs)
    infrastructure_proj = infrastructure.to_crs(utm_crs)

    # For railways, we might need a larger default buffer if not specified
    if infra_type == 'railway' and buffer_distance == 15.0:
        buffer_distance = 50.0

    # Pass A: Preparation of Infrastructure
    infra_to_intersect = []
    poly_mask = infrastructure_proj.geometry.apply(lambda g: isinstance(g, (Polygon, MultiPolygon)))
    line_mask = infrastructure_proj.geometry.apply(lambda g: isinstance(g, (LineString, MultiLineString)))
    polys = infrastructure_proj[poly_mask].copy()
    lines = infrastructure_proj[line_mask].copy()
    
    if not polys.empty:
        polys.geometry = polys.geometry.boundary
        infra_to_intersect.append(polys)
    if not lines.empty:
        infra_to_intersect.append(lines)
        
    if not infra_to_intersect:
        logger.warning(f"No valid {infra_type} geometry features found")
        for col in [length_col, internal_col, external_col]:
            terminals[col] = 0.0
        terminals[line_col] = None
        return terminals
        
    infra_combined = pd.concat(infra_to_intersect, ignore_index=True)
    infra_sindex = infra_combined.sindex
    
    total_lens = []
    internal_lens = []
    external_lens = []
    line_geoms = []
    
    for _, t_row in terminals_proj.iterrows():
        t_poly = t_row.geometry
        
        # 1. Internal Pass
        internal_segments = []
        if use_internal:
            possible_matches_idx = list(infra_sindex.intersection(t_poly.bounds))
            possible_matches = infra_combined.iloc[possible_matches_idx]
            for _, i_row in possible_matches.iterrows():
                i_geom = i_row.geometry
                if t_poly.intersects(i_geom):
                    inter = t_poly.intersection(i_geom)
                    if not inter.is_empty:
                        internal_segments.append(inter)
        
        # 2. External Pass
        external_segments = []
        if use_external:
            # Buffer the boundary to find infrastructure alongside
            t_boundary = t_poly.boundary.buffer(buffer_distance)
            possible_near_idx = list(infra_sindex.intersection(t_boundary.bounds))
            possible_near = infra_combined.iloc[possible_near_idx]
            for _, i_row in possible_near.iterrows():
                i_geom = i_row.geometry
                if t_boundary.intersects(i_geom):
                    inter = t_boundary.intersection(i_geom)
                    if not inter.is_empty:
                        external_segments.append(inter)
        
        # 3. Calculate and Filter
        i_len = 0.0
        e_len = 0.0
        
        # Use unary_union to merge segments and remove overlapping parts
        i_geom = unary_union(internal_segments) if internal_segments else None
        e_geom = unary_union(external_segments) if external_segments else None
        
        # To prevent double counting in the total, we union i and e
        all_segments = internal_segments + external_segments
        total_geom = unary_union(all_segments) if all_segments else None
        
        i_len = i_geom.length if i_geom else 0.0
        e_len = e_geom.length if e_geom else 0.0
        
        if total_geom and total_geom.length > 0.0:
            total_lens.append(total_geom.length)
            line_geoms.append(total_geom)
        else:
            total_lens.append(0.0)
            line_geoms.append(None)
            
        internal_lens.append(i_len)
        external_lens.append(e_len)
            
    terminals[length_col] = total_lens
    terminals[internal_col] = internal_lens
    terminals[external_col] = external_lens
    terminals[line_col] = line_geoms
    
    logger.info(f"Calculated granular {infra_type} intersections for {len(terminals)} terminals")
    return terminals


def _convert_to_web_mercator_geom(
    geom: Union[Polygon, LineString, MultiPolygon, MultiLineString]
) -> Optional[Union[Polygon, LineString, MultiPolygon, MultiLineString]]:
    """
    Convert a geometry from WGS84 to Web Mercator for metric calculations.
    
    Parameters
    ----------
    geom : Union[Polygon, LineString, MultiPolygon, MultiLineString]
        Input geometry in WGS84 (EPSG:4326)
        
    Returns
    -------
    Optional[Union[Polygon, LineString, MultiPolygon, MultiLineString]]
        Geometry in Web Mercator (EPSG:3857) or None if conversion fails
    """
    try:
        # Create a temporary GeoDataFrame for CRS conversion
        gdf = gpd.GeoDataFrame({'geometry': [geom]}, crs="EPSG:4326")
        gdf_3857 = gdf.to_crs("EPSG:3857")
        return gdf_3857.geometry.iloc[0]
    except Exception as e:
        logger.warning(f"Failed to convert geometry to Web Mercator: {e}")
        return None


def _calculate_length_from_geometry(
    geom: Union[LineString, Polygon, MultiPolygon, MultiLineString, GeometryCollection]
) -> float:
    """
    Calculate total length from a geometry.
    
    For LineStrings, returns the line length.
    For Polygons, returns the perimeter of intersection (boundary length).
    For collections, sums all lengths.
    
    Parameters
    ----------
    geom : Union[LineString, Polygon, MultiPolygon, MultiLineString, GeometryCollection]
        Geometry to calculate length from
        
    Returns
    -------
    float
        Total length in meters
    """
    if geom.is_empty:
        return 0.0
    
    if isinstance(geom, LineString):
        return geom.length
    
    elif isinstance(geom, MultiLineString):
        return sum(line.length for line in geom.geoms)
    
    elif isinstance(geom, Polygon):
        # For polygon intersections, use the boundary length
        return geom.boundary.length
    
    elif isinstance(geom, MultiPolygon):
        # Sum boundaries of all polygons
        return sum(poly.boundary.length for poly in geom.geoms)
    
    elif isinstance(geom, GeometryCollection):
        # Sum all lengths
        total = 0.0
        for g in geom.geoms:
            total += _calculate_length_from_geometry(g)
        return total
    
    elif isinstance(geom, Point):
        return 0.0
    
    else:
        logger.warning(f"Unexpected geometry type for length calculation: {type(geom)}")
        return 0.0
