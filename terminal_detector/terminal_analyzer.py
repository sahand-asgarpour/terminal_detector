"""
Container terminal analyzer - main analysis logic.

This module provides the main TerminalAnalyzer class that orchestrates
the entire analysis workflow.
"""

import logging
from typing import Tuple, Optional, Dict

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon, MultiPolygon

from .osm_query import (
    build_terminal_query,
    build_waterway_query,
    build_railway_query,
    fetch_osm_data
)
from .geometry_processor import intersect_terminals_with_infrastructure
from .utils import validate_bbox, setup_logging

logger = logging.getLogger(__name__)


class TerminalAnalyzer:
    """
    Main analyzer class for container terminal detection and analysis.
    
    This class handles the complete workflow:
    1. Fetching OSM data for terminals, waterways, and railways
    2. Calculating intersection lengths for crane placement
    3. Detecting serving modes (water/rail/multi-modal)
    4. Aggregating results
    
    Parameters
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
    log_level : int, optional
        Logging level, by default logging.INFO
        
    Attributes
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box for analysis
    terminals : gpd.GeoDataFrame
        Container terminals data
    waterways : gpd.GeoDataFrame
        Waterways and canals data
    railways : gpd.GeoDataFrame
        Railway infrastructure data
    results : gpd.GeoDataFrame
        Analysis results with all calculated fields
    """
    
    def __init__(
        self,
        bbox: Tuple[float, float, float, float],
        log_level: int = logging.INFO
    ):
        """Initialize the TerminalAnalyzer."""
        setup_logging(log_level)
        validate_bbox(bbox)
        
        self.bbox = bbox
        self.terminals: Optional[gpd.GeoDataFrame] = None
        self.waterways: Optional[gpd.GeoDataFrame] = None
        self.railways: Optional[gpd.GeoDataFrame] = None
        self.results: Optional[gpd.GeoDataFrame] = None
        
        logger.info(f"Initialized TerminalAnalyzer for bbox: {bbox}")
    
    def fetch_all_data(self) -> None:
        """
        Fetch all required OSM data.
        
        This method queries the Overpass API for:
        - Container terminals
        - Waterways and canals
        - Railway infrastructure
        """
        logger.info("Fetching OSM data for analysis...")
        
        # Fetch terminals
        logger.info("Fetching container terminals...")
        terminal_query = build_terminal_query(self.bbox)
        self.terminals = fetch_osm_data(terminal_query)
        
        # Filter to only polygons
        if not self.terminals.empty:
            self.terminals = self.terminals[
                self.terminals.geometry.apply(
                    lambda g: isinstance(g, (Polygon, MultiPolygon))
                )
            ].copy()
            
            # Apply keyword filtering to identify container terminals
            self.terminals = self._filter_container_terminals(self.terminals)
            
            logger.info(f"Found {len(self.terminals)} container terminal polygons")
        else:
            logger.warning("No container terminals found in the specified area")
        
        # Fetch waterways
        logger.info("Fetching waterways and canals...")
        waterway_query = build_waterway_query(self.bbox)
        self.waterways = fetch_osm_data(waterway_query)
        
        # Filter waterways to only polygons for better intersection
        if not self.waterways.empty:
            self.waterways = self.waterways[
                self.waterways.geometry.apply(
                    lambda g: isinstance(g, (Polygon, MultiPolygon))
                )
            ].copy()
        logger.info(f"Found {len(self.waterways)} waterway polygon features")
        
        # Fetch railways
        logger.info("Fetching railway infrastructure...")
        railway_query = build_railway_query(self.bbox)
        self.railways = fetch_osm_data(railway_query)
        
        # Filter railways to prefer polygon features
        if not self.railways.empty:
            polygons = self.railways[
                self.railways.geometry.apply(
                    lambda g: isinstance(g, (Polygon, MultiPolygon))
                )
            ]
            if not polygons.empty:
                # Prefer polygons but keep lines as backup
                logger.info(f"Found {len(polygons)} railway polygon features (plus {len(self.railways) - len(polygons)} lines)")
            else:
                logger.info(f"Found {len(self.railways)} railway features (mostly lines)")
        
        logger.info("Data fetching complete")
    
    def analyze_terminals(self) -> gpd.GeoDataFrame:
        """
        Perform complete terminal analysis.
        
        This method:
        1. Calculates waterway intersections (quay length)
        2. Calculates railway intersections (rail-side length)
        3. Detects serving modes
        4. Aggregates all results
        
        Returns
        -------
        gpd.GeoDataFrame
            Analysis results with columns:
            - geometry: Terminal polygon
            - osm_id: OSM ID
            - tags: OSM tags dict
            - waterway_length: Length of waterway intersection (meters)
            - rail_length: Length of railway intersection (meters)
            - total_crane_length: Sum of quay and rail lengths (meters)
            - serving_mode: 'water', 'rail', 'multi-modal', or 'unknown'
            - waterway_line: Crane placement line along waterway
            - railway_line: Crane placement line along railway
            - has_water_access: Boolean
            - has_rail_access: Boolean
        """
        if self.terminals is None:
            raise ValueError("No terminal data. Call fetch_all_data() first.")
        
        if self.terminals.empty:
            logger.warning("No terminals to analyze")
            return gpd.GeoDataFrame(
                columns=[
                    'geometry', 'osm_id', 'tags', 'waterway_length', 'rail_length',
                    'total_crane_length', 'serving_mode', 'waterway_line',
                    'railway_line', 'has_water_access', 'has_rail_access'
                ],
                crs="EPSG:4326"
            )
        
        logger.info(f"Analyzing {len(self.terminals)} terminals...")
        
        # Start with terminals
        results = self.terminals.copy()
        
        # Calculate waterway intersections with 25m buffer
        logger.info("Calculating waterway intersections (25m buffer)...")
        results = intersect_terminals_with_infrastructure(
            results,
            self.waterways,
            'waterway',
            buffer_distance=25.0
        )
        # results.rename(columns={'waterway_length': 'waterway_length'}, inplace=True)
        
        # Calculate railway intersections with 25m buffer (tracks buffered 50m)
        logger.info("Calculating railway intersections (25m buffer)...")
        results = intersect_terminals_with_infrastructure(
            results,
            self.railways,
            'railway',
            buffer_distance=25.0
        )
        results.rename(columns={'railway_length': 'rail_length'}, inplace=True)
        
        # Calculate total crane placement length
        results['total_crane_length'] = (
            results['waterway_length'] + results['rail_length']
        )
        
        # Detect serving modes
        logger.info("Detecting serving modes...")
        results['has_water_access'] = results['waterway_length'] > 0
        results['has_rail_access'] = results['rail_length'] > 0
        results['serving_mode'] = results.apply(self._detect_serving_mode, axis=1)
        
        # Sort by total crane length (descending)
        results = results.sort_values('total_crane_length', ascending=False)
        results = results.reset_index(drop=True)
        
        self.results = results
        
        logger.info("Analysis complete")
        self._log_summary()
        
        return results
    
    def _filter_container_terminals(self, terminals_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Filter terminals using globally applicable criteria.
        
        Uses a combination of:
        1. OSM tags (cargo=container - works globally)
        2. Generic keywords (container, terminal, etc.)
        3. Spatial heuristics (area, proximity to infrastructure)
        
        This approach works for any port/region worldwide.
        
        Parameters
        ----------
        terminals_gdf : gpd.GeoDataFrame
            Raw terminals from OSM
            
        Returns
        -------
        gpd.GeoDataFrame
            Filtered terminals likely to be container terminals,
            with 'is_confirmed_container' field
        """
        if terminals_gdf.empty:
            return terminals_gdf
        
        # Extract fields from tags dictionary
        terminals_gdf['name'] = terminals_gdf['tags'].apply(
            lambda t: t.get('name', '') if isinstance(t, dict) else ''
        )
        terminals_gdf['cargo'] = terminals_gdf['tags'].apply(
            lambda t: t.get('cargo', '') if isinstance(t, dict) else ''
        )
        terminals_gdf['operator'] = terminals_gdf['tags'].apply(
            lambda t: t.get('operator', '') if isinstance(t, dict) else ''
        )
        terminals_gdf['cargo_container'] = terminals_gdf['tags'].apply(
            lambda t: t.get('cargo:container', '') if isinstance(t, dict) else ''
        )
        terminals_gdf['landuse'] = terminals_gdf['tags'].apply(
            lambda t: t.get('landuse', '') if isinstance(t, dict) else ''
        )
        
        # Fill NaN values
        terminals_gdf = terminals_gdf.fillna('')
        
        # CRITERIA 1: Confirmed by OSM tags (works globally)
        confirmed_mask = (
            (terminals_gdf['cargo'].str.contains('container', case=False, na=False)) |
            (terminals_gdf['cargo_container'].str.contains('yes', case=False, na=False))
        )
        terminals_gdf['is_confirmed_container'] = confirmed_mask
        
        # CRITERIA 2: Generic keywords (NO region-specific names)
        # These work for any port worldwide
        generic_keywords = [
            'container', 'terminal', 'intermodal', 'depot', 
            'yard', 'cargo', 'freight', 'port', 'logistics',
            'distribution', 'transship'
        ]
        pattern = '|'.join(generic_keywords)
        
        keyword_mask = (
            (terminals_gdf['name'].str.contains(pattern, case=False, na=False)) |
            (terminals_gdf['operator'].str.contains(pattern, case=False, na=False))
        )
        
        # CRITERIA 3: Spatial heuristics (size-based)
        # Container terminals are typically large (> 50,000 m² = ~5 hectares)
        # Convert to projected CRS for accurate area calculation
        try:
            utm_crs = terminals_gdf.estimate_utm_crs()
            terminals_proj = terminals_gdf.to_crs(utm_crs)
            area_m2 = terminals_proj.geometry.area
            
            # Large port areas likely to handle containers
            large_area_mask = area_m2 > 50000  # > 5 hectares
            
            # Moderate areas with 'port' landuse
            port_area_mask = (
                (area_m2 > 10000) &  # > 1 hectare
                (terminals_gdf['landuse'].str.contains('port|harbour|industrial', case=False, na=False))
            )
            
            size_mask = large_area_mask | port_area_mask
            
        except Exception as e:
            logger.warning(f"Could not calculate areas for spatial filtering: {e}")
            size_mask = pd.Series([False] * len(terminals_gdf))
        
        # COMBINE ALL CRITERIA (OR logic - permissive)
        # Keep terminals that meet ANY of these:
        # 1. Confirmed container tag
        # 2. Generic container keywords
        # 3. Large port area
        final_mask = confirmed_mask | keyword_mask | size_mask
        
        # Safety check: if very few matches, keep all port areas
        if final_mask.sum() < 3:
            logger.warning(f"Only {final_mask.sum()} terminals after filtering, keeping ALL port areas")
            terminals_gdf['is_confirmed_container'] = confirmed_mask
            return terminals_gdf
        
        filtered = terminals_gdf[final_mask].copy()
        
        if len(filtered) < len(terminals_gdf):
            logger.info(f"Keyword filtering: {len(terminals_gdf)} → {len(filtered)} terminals")
            confirmed_count = filtered['is_confirmed_container'].sum()
            logger.info(f"  Confirmed container terminals (cargo tag): {confirmed_count}")
            logger.info(f"  Potential container terminals (keywords/size): {len(filtered) - confirmed_count}")
        
        return filtered
    
    def _detect_serving_mode(self, row: pd.Series) -> str:
        """
        Detect the serving mode of a terminal based on infrastructure access.
        
        Parameters
        ----------
        row : pd.Series
            Terminal row with has_water_access and has_rail_access columns
            
        Returns
        -------
        str
            Serving mode: 'water', 'rail', 'multi-modal', or 'unknown'
        """
        has_water = row.get('has_water_access', False)
        has_rail = row.get('has_rail_access', False)
        
        if has_water and has_rail:
            return 'multi-modal'
        elif has_water:
            return 'water'
        elif has_rail:
            return 'rail'
        else:
            return 'unknown'
    
    def _log_summary(self) -> None:
        """Log a summary of the analysis results."""
        if self.results is None or self.results.empty:
            logger.info("No results to summarize")
            return
        
        logger.info("=" * 60)
        logger.info("ANALYSIS SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total terminals found: {len(self.results)}")
        
        # Count by serving mode
        mode_counts = self.results['serving_mode'].value_counts()
        logger.info("\nTerminals by serving mode:")
        for mode, count in mode_counts.items():
            logger.info(f"  {mode}: {count}")
        
        # Statistics on crane lengths
        logger.info("\nCrane placement length statistics (meters):")
        logger.info(f"  Total waterway length: {self.results['waterway_length'].sum():.2f}")
        logger.info(f"  Total rail length: {self.results['rail_length'].sum():.2f}")
        logger.info(f"  Total crane length: {self.results['total_crane_length'].sum():.2f}")
        
        if len(self.results) > 0:
            logger.info(f"  Average crane length per terminal: {self.results['total_crane_length'].mean():.2f}")
            logger.info(f"  Max crane length: {self.results['total_crane_length'].max():.2f}")
        
        logger.info("=" * 60)
    
    def get_summary_dataframe(self) -> pd.DataFrame:
        """
        Get a simplified summary DataFrame of the results.
        
        Returns
        -------
        pd.DataFrame
            Summary with key metrics for each terminal
        """
        if self.results is None or self.results.empty:
            return pd.DataFrame()
        
        summary = self.results[[
            'osm_id',
            'serving_mode',
            'waterway_length',
            'rail_length',
            'total_crane_length',
            'has_water_access',
            'has_rail_access'
        ]].copy()
        
        # Add terminal name if available in tags
        summary['name'] = self.results['tags'].apply(
            lambda t: t.get('name', 'Unknown') if isinstance(t, dict) else 'Unknown'
        )
        
        return summary
