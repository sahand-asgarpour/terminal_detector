"""
Unit tests for the enrichment_utils module.

Tests cover node loading, Overpass query building, and polygon
fetching with fallback logic.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from preprocessing.enrichment_utils import (
    load_terminal_nodes,
    _build_terminal_around_query,
    _build_enclosing_polygon_query,
    _fetch_terminal_polygon,
    _gdf_to_feature_dicts,
    _search_cache,
    _select_best_polygon,
    _bbox_str_from_point,
)


# ---------------------------------------------------------------------------
# load_terminal_nodes
# ---------------------------------------------------------------------------


class TestLoadTerminalNodes:
    """Tests for the load_terminal_nodes function."""

    def test_load_geojson_with_points(self, tmp_path: Path) -> None:
        """Load a GeoJSON file containing point geometries."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "terminal_name": ["Terminal A", "Terminal B"],
                "geometry": [Point(4.0, 51.9), Point(4.1, 51.8)],
            },
            crs="EPSG:4326",
        )
        path: Path = tmp_path / "nodes.geojson"
        gdf.to_file(path, driver="GeoJSON")

        features: list[dict] = load_terminal_nodes(str(path))

        assert len(features) == 2
        assert features[0]["type"] == "Feature"
        assert features[0]["geometry"]["type"] == "Point"
        assert features[0]["properties"]["terminal_name"] == "Terminal A"

    def test_load_gpkg_with_points(self, tmp_path: Path) -> None:
        """Load a GeoPackage file containing point geometries."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "terminal_name": ["Terminal C"],
                "geometry": [Point(4.2, 51.7)],
            },
            crs="EPSG:4326",
        )
        path: Path = tmp_path / "nodes.gpkg"
        gdf.to_file(path, driver="GPKG")

        features: list[dict] = load_terminal_nodes(str(path))

        assert len(features) == 1
        assert features[0]["geometry"]["type"] == "Point"

    def test_reject_polygon_only_input(self, tmp_path: Path) -> None:
        """Raise ValueError when the file contains only polygons."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "name": ["Zone A"],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
                ],
            },
            crs="EPSG:4326",
        )
        path: Path = tmp_path / "polys.geojson"
        gdf.to_file(path, driver="GeoJSON")

        with pytest.raises(ValueError, match="point geometries"):
            load_terminal_nodes(str(path))

    def test_file_not_found(self) -> None:
        """Raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_terminal_nodes("/nonexistent/path.geojson")

    def test_auto_reproject(self, tmp_path: Path) -> None:
        """Automatically reproject from a non-WGS84 CRS."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "terminal_name": ["Terminal D"],
                "geometry": [Point(500000, 5700000)],
            },
            crs="EPSG:32632",  # UTM zone 32N
        )
        path: Path = tmp_path / "utm_nodes.geojson"
        gdf.to_file(path, driver="GeoJSON")

        features: list[dict] = load_terminal_nodes(str(path))

        # Coordinates should now be in WGS84 range
        lon: float = features[0]["geometry"]["coordinates"][0]
        lat: float = features[0]["geometry"]["coordinates"][1]
        assert -180.0 <= lon <= 180.0
        assert -90.0 <= lat <= 90.0

    def test_name_fallback(self, tmp_path: Path) -> None:
        """If terminal_name is missing, fall back to name or Name."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "Name": ["Fallback Terminal"],
                "geometry": [Point(4.0, 51.9)],
            },
            crs="EPSG:4326",
        )
        path: Path = tmp_path / "no_tname.geojson"
        gdf.to_file(path, driver="GeoJSON")

        features: list[dict] = load_terminal_nodes(str(path))
        assert features[0]["properties"]["terminal_name"] == "Fallback Terminal"


# ---------------------------------------------------------------------------
# Query builders
# ---------------------------------------------------------------------------


class TestQueryBuilders:
    """Tests for Overpass query builders."""

    def test_terminal_around_query_structure(self) -> None:
        """Terminal around query contains expected tags and bbox."""
        query: str = _build_terminal_around_query(51.9, 4.0, 0.005)

        assert "[out:json]" in query
        assert "landuse" in query
        assert "port" in query
        assert "industrial" in query

    def test_terminal_around_query_with_name(self) -> None:
        """Name filter is added when terminal_name is provided."""
        query: str = _build_terminal_around_query(
            51.9, 4.0, 0.005, terminal_name="Delta"
        )
        assert "Delta" in query
        assert "name" in query

    def test_enclosing_polygon_query_structure(self) -> None:
        """Enclosing polygon query contains industrial/port/harbour tags."""
        query: str = _build_enclosing_polygon_query(51.9, 4.0)

        assert "[out:json]" in query
        assert "industrial" in query
        assert "port" in query
        assert "harbour" in query
        assert "commercial" in query
        assert "around" in query
        assert "51.9" in query
        assert "4.0" in query

    def test_enclosing_polygon_query_custom_radius(self) -> None:
        """Custom radius is reflected in the around clause."""
        query: str = _build_enclosing_polygon_query(51.9, 4.0, radius_m=1000)
        assert "around:1000" in query


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


class TestHelpers:
    """Tests for utility helper functions."""

    def test_bbox_str_from_point(self) -> None:
        """Verify bbox string format and values."""
        result: str = _bbox_str_from_point(51.9, 4.0, 0.005)
        parts: list[float] = [float(p) for p in result.split(",")]
        assert len(parts) == 4
        assert abs(parts[0] - 51.895) < 1e-6
        assert abs(parts[1] - 3.995) < 1e-6
        assert abs(parts[2] - 51.905) < 1e-6
        assert abs(parts[3] - 4.005) < 1e-6

    def test_gdf_to_feature_dicts(self) -> None:
        """Convert a GeoDataFrame to feature dicts."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "terminal_name": ["T1"],
                "geometry": [Point(4.0, 51.9)],
            },
            crs="EPSG:4326",
        )
        features: list[dict] = _gdf_to_feature_dicts(gdf)

        assert len(features) == 1
        assert features[0]["geometry"]["coordinates"] == [4.0, 51.9]
        assert features[0]["properties"]["terminal_name"] == "T1"


# ---------------------------------------------------------------------------
# Cache search
# ---------------------------------------------------------------------------


class TestSearchCache:
    """Tests for the _search_cache function."""

    def test_spatial_match(self) -> None:
        """Find a polygon near the search point."""
        cached: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "terminal_name": ["Test"],
                "geometry": [
                    Polygon(
                        [
                            (3.99, 51.89),
                            (4.01, 51.89),
                            (4.01, 51.91),
                            (3.99, 51.91),
                            (3.99, 51.89),
                        ]
                    )
                ],
            },
            crs="EPSG:4326",
        )
        result: gpd.GeoDataFrame = _search_cache(
            51.9, 4.0, None, 0.02, cached
        )
        assert len(result) == 1

    def test_empty_cache(self) -> None:
        """Return empty GeoDataFrame when cache is None."""
        result: gpd.GeoDataFrame = _search_cache(
            51.9, 4.0, None, 0.005, None
        )
        assert result.empty


# ---------------------------------------------------------------------------
# Polygon selection
# ---------------------------------------------------------------------------


class TestSelectBestPolygon:
    """Tests for the _select_best_polygon function."""

    def test_selects_closest_polygon(self) -> None:
        """Select the polygon closest to the point."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "osm_id": [1, 2],
                "tags": [{}, {}],
                "geometry": [
                    Polygon(
                        [
                            (3.99, 51.89),
                            (4.01, 51.89),
                            (4.01, 51.91),
                            (3.99, 51.91),
                            (3.99, 51.89),
                        ]
                    ),
                    Polygon(
                        [
                            (5.0, 52.0),
                            (5.1, 52.0),
                            (5.1, 52.1),
                            (5.0, 52.1),
                            (5.0, 52.0),
                        ]
                    ),
                ],
            },
            crs="EPSG:4326",
        )
        result: dict | None = _select_best_polygon(gdf, 51.9, 4.0, None)

        assert result is not None
        assert result["osm_id"] == 1

    def test_returns_none_for_empty_gdf(self) -> None:
        """Return None when GeoDataFrame is empty."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            columns=["geometry", "osm_id", "tags"], crs="EPSG:4326"
        )
        result: dict | None = _select_best_polygon(gdf, 51.9, 4.0, None)
        assert result is None

    def test_returns_none_for_non_polygon(self) -> None:
        """Return None when only points/lines present."""
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "osm_id": [1],
                "tags": [{}],
                "geometry": [Point(4.0, 51.9)],
            },
            crs="EPSG:4326",
        )
        result: dict | None = _select_best_polygon(gdf, 51.9, 4.0, None)
        assert result is None


# ---------------------------------------------------------------------------
# Polygon fetch with fallback (mocked API)
# ---------------------------------------------------------------------------


class TestFetchTerminalPolygonFallback:
    """Tests for _fetch_terminal_polygon with mocked Overpass API."""

    @patch("preprocessing.enrichment_utils.fetch_osm_data")
    def test_fallback_triggers_on_empty_tag_query(
        self, mock_fetch: MagicMock
    ) -> None:
        """When tag-filtered query returns empty, fallback query fires."""
        # First call (tag-filtered) returns empty
        empty_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            columns=["geometry", "osm_id", "tags"], crs="EPSG:4326"
        )
        # Second call (fallback) returns a polygon
        fallback_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "osm_id": [99],
                "tags": [{"landuse": "industrial"}],
                "geometry": [
                    Polygon(
                        [
                            (3.99, 51.89),
                            (4.01, 51.89),
                            (4.01, 51.91),
                            (3.99, 51.91),
                            (3.99, 51.89),
                        ]
                    )
                ],
            },
            crs="EPSG:4326",
        )
        mock_fetch.side_effect = [empty_gdf, fallback_gdf]

        result: dict | None = _fetch_terminal_polygon(51.9, 4.0)

        assert result is not None
        assert result["osm_id"] == 99
        # Two API calls: tag-filtered + fallback
        assert mock_fetch.call_count == 2

    @patch("preprocessing.enrichment_utils.fetch_osm_data")
    def test_no_fallback_when_tag_query_succeeds(
        self, mock_fetch: MagicMock
    ) -> None:
        """When tag-filtered query finds a polygon, no fallback."""
        tag_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "osm_id": [42],
                "tags": [{"landuse": "port"}],
                "geometry": [
                    Polygon(
                        [
                            (3.99, 51.89),
                            (4.01, 51.89),
                            (4.01, 51.91),
                            (3.99, 51.91),
                            (3.99, 51.89),
                        ]
                    )
                ],
            },
            crs="EPSG:4326",
        )
        mock_fetch.return_value = tag_gdf

        result: dict | None = _fetch_terminal_polygon(51.9, 4.0)

        assert result is not None
        assert result["osm_id"] == 42
        # Only one API call
        assert mock_fetch.call_count == 1
