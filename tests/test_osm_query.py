"""
Unit tests for the osm_query module.
"""

import pytest
from terminal_detector.osm_query import (
    build_terminal_query,
    build_waterway_query,
    build_railway_query
)


class TestQueryBuilding:
    """Test OSM query building functions."""
    
    def test_build_terminal_query(self):
        """Test terminal query builder."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        query = build_terminal_query(bbox)
        
        # Check that query contains expected elements
        assert "[out:json]" in query
        assert "51.85,4.0,51.95,4.3" in query
        assert 'cargo' in query.lower()
        assert 'container' in query.lower()
        assert 'port' in query.lower()
    
    def test_build_waterway_query(self):
        """Test waterway query builder."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        query = build_waterway_query(bbox)
        
        # Check that query contains expected elements
        assert "[out:json]" in query
        assert "51.85,4.0,51.95,4.3" in query
        assert 'waterway' in query.lower()
        assert any(wtype in query for wtype in ['river', 'canal', 'dock'])
    
    def test_build_railway_query(self):
        """Test railway query builder."""
        bbox = (51.85, 4.0, 51.95, 4.3)
        query = build_railway_query(bbox)
        
        # Check that query contains expected elements
        assert "[out:json]" in query
        assert "51.85,4.0,51.95,4.3" in query
        assert 'railway' in query.lower()
    
    def test_queries_with_different_bbox(self):
        """Test queries with different bounding boxes."""
        bbox1 = (50.0, 4.0, 51.0, 5.0)
        bbox2 = (52.0, 6.0, 53.0, 7.0)
        
        query1 = build_terminal_query(bbox1)
        query2 = build_terminal_query(bbox2)
        
        assert "50.0,4.0,51.0,5.0" in query1
        assert "52.0,6.0,53.0,7.0" in query2
        assert query1 != query2
