"""
Preprocessing module for terminal data.

Provides scripts for cleaning raw GeoJSON terminal data and enriching
terminal points with OSM-derived geometric properties.
"""

from .clean_terminals import process_geojson
from .enrich_terminals import process_terminals

__all__ = ["process_geojson", "process_terminals"]
