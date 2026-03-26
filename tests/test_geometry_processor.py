"""
Unit tests for the geometry_processor module.
"""

import pytest
import geopandas as gpd
from shapely.geometry import Polygon, LineString, Point
from terminal_detector.geometry_processor import (
    calculate_intersection_length,
    find_crane_placement_line,
    intersect_terminals_with_infrastructure
)


class TestIntersectionLength:
    """Test intersection length calculations."""
    
    def test_polygon_line_intersection(self):
        """Test intersection between polygon and line."""
        # Create a square terminal
        terminal = Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        
        # Create a line crossing the terminal
        line = LineString([(5, -5), (5, 15)])
        
        # Calculate intersection length
        length = calculate_intersection_length(terminal, line)
        
        # Should be positive (line crosses terminal)
        assert length > 0
    
    def test_no_intersection(self):
        """Test no intersection case."""
        terminal = Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        line = LineString([(20, 0), (20, 10)])
        
        length = calculate_intersection_length(terminal, line)
        
        assert length == 0.0
    
    def test_polygon_polygon_intersection(self):
        """Test intersection between two polygons."""
        terminal = Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        waterway = Polygon([(5, -5), (15, -5), (15, 5), (5, 5), (5, -5)])
        
        length = calculate_intersection_length(terminal, waterway)
        
        # Should have positive length (shared boundary)
        assert length > 0


class TestCranePlacementLine:
    """Test crane placement line extraction."""
    
    def test_find_crane_line_with_intersection(self):
        """Test finding crane line with valid intersection."""
        terminal = Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        waterway = Polygon([(5, -5), (15, -5), (15, 5), (5, 5), (5, -5)])
        
        line = find_crane_placement_line(terminal, waterway)
        
        # Should return a LineString or similar
        assert line is not None
    
    def test_find_crane_line_no_intersection(self):
        """Test finding crane line with no intersection."""
        terminal = Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])
        waterway = Polygon([(20, 0), (30, 0), (30, 10), (20, 10), (20, 0)])
        
        line = find_crane_placement_line(terminal, waterway)
        
        assert line is None


class TestIntersectTerminalsWithInfrastructure:
    """Test terminal-infrastructure intersection function."""
    
    def test_intersect_with_waterways(self):
        """Test intersecting terminals with waterways."""
        # Create test data
        terminals = gpd.GeoDataFrame({
            'geometry': [
                Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]),
                Polygon([(20, 20), (30, 20), (30, 30), (20, 30), (20, 20)])
            ],
            'osm_id': [1, 2]
        }, crs="EPSG:4326")
        
        waterways = gpd.GeoDataFrame({
            'geometry': [
                Polygon([(5, -5), (15, -5), (15, 5), (5, 5), (5, -5)])
            ]
        }, crs="EPSG:4326")
        
        result = intersect_terminals_with_infrastructure(
            terminals,
            waterways,
            'waterway'
        )
        
        # Check that columns were added
        assert 'waterway_length' in result.columns
        assert 'waterway_line' in result.columns
        
        # First terminal should have intersection
        assert result.iloc[0]['waterway_length'] > 0
        
        # Second terminal should have no intersection
        assert result.iloc[1]['waterway_length'] == 0
    
    def test_empty_infrastructure(self):
        """Test with empty infrastructure."""
        terminals = gpd.GeoDataFrame({
            'geometry': [Polygon([(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)])]
        }, crs="EPSG:4326")
        
        waterways = gpd.GeoDataFrame({'geometry': []}, crs="EPSG:4326")
        
        result = intersect_terminals_with_infrastructure(
            terminals,
            waterways,
            'waterway'
        )
        
        assert result.iloc[0]['waterway_length'] == 0.0
