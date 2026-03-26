"""
Unit tests for the terminal_analyzer module.
"""

import pytest
import geopandas as gpd
from shapely.geometry import Polygon
from terminal_detector.terminal_analyzer import TerminalAnalyzer


class TestTerminalAnalyzer:
    """Test TerminalAnalyzer class."""
    
    def test_initialization(self):
        """Test analyzer initialization."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        analyzer = TerminalAnalyzer(bbox)
        
        assert analyzer.bbox == bbox
        assert analyzer.terminals is None
        assert analyzer.waterways is None
        assert analyzer.railways is None
    
    def test_invalid_bbox_min_lat_greater_than_max(self):
        """Test that invalid bbox raises error."""
        with pytest.raises(ValueError):
            TerminalAnalyzer((52.0, 4.0, 51.0, 4.3))
    
    def test_invalid_bbox_min_lon_greater_than_max(self):
        """Test that invalid bbox raises error."""
        with pytest.raises(ValueError):
            TerminalAnalyzer((51.0, 5.0, 52.0, 4.0))
    
    def test_invalid_latitude_values(self):
        """Test that invalid latitude values raise error."""
        with pytest.raises(ValueError):
            TerminalAnalyzer((91.0, 4.0, 92.0, 5.0))
    
    def test_detect_serving_mode(self):
        """Test serving mode detection logic."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        analyzer = TerminalAnalyzer(bbox)
        
        import pandas as pd
        
        # Test water only
        row = pd.Series({'has_water_access': True, 'has_rail_access': False})
        assert analyzer._detect_serving_mode(row) == 'water'
        
        # Test rail only
        row = pd.Series({'has_water_access': False, 'has_rail_access': True})
        assert analyzer._detect_serving_mode(row) == 'rail'
        
        # Test multi-modal
        row = pd.Series({'has_water_access': True, 'has_rail_access': True})
        assert analyzer._detect_serving_mode(row) == 'multi-modal'
        
        # Test unknown
        row = pd.Series({'has_water_access': False, 'has_rail_access': False})
        assert analyzer._detect_serving_mode(row) == 'unknown'
    
    def test_get_summary_dataframe_empty(self):
        """Test get_summary_dataframe with no results."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        analyzer = TerminalAnalyzer(bbox)
        
        summary = analyzer.get_summary_dataframe()
        assert summary.empty
