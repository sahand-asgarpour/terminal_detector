"""
Utility functions and constants for the container terminal detector.
"""

import logging
from typing import Tuple

# OSM tag combinations for container terminals
TERMINAL_TAG_COMBINATIONS = [
    # Industrial port with container cargo
    {"industrial": "port", "cargo": "container"},
    # Landuse port with container cargo
    {"landuse": "port", "cargo": "container"},
    # Port with cargo and container type
    {"port": "cargo", "cargo": "container"},
    # Industrial tag with port and container
    {"landuse": "industrial", "industrial": "port", "cargo": "container"},
]

# Waterway types to consider
WATERWAY_TYPES = [
    "river",
    "canal",
    "riverbank",
    "dock",
    "stream",
    "tidal_channel",
]

# Water body types
WATER_TYPES = [
    "river",
    "canal",
    "basin",
    "dock",
    "lagoon",
]

# Railway types
RAILWAY_TYPES = [
    "rail",
    "platform",
]


def setup_logging(level: int = logging.INFO) -> None:
    """
    Set up logging configuration.
    
    Parameters
    ----------
    level : int, optional
        Logging level, by default logging.INFO
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def validate_bbox(bbox: Tuple[float, float, float, float]) -> None:
    """
    Validate bounding box coordinates.
    
    Parameters
    ----------
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
        
    Raises
    ------
    ValueError
        If bounding box is invalid
    """
    min_lat, min_lon, max_lat, max_lon = bbox
    
    if not (-90 <= min_lat <= 90) or not (-90 <= max_lat <= 90):
        raise ValueError(f"Invalid latitude values: {min_lat}, {max_lat}")
    
    if not (-180 <= min_lon <= 180) or not (-180 <= max_lon <= 180):
        raise ValueError(f"Invalid longitude values: {min_lon}, {max_lon}")
    
    if min_lat >= max_lat:
        raise ValueError(f"min_lat ({min_lat}) must be less than max_lat ({max_lat})")
    
    if min_lon >= max_lon:
        raise ValueError(f"min_lon ({min_lon}) must be less than max_lon ({max_lon})")


def format_length(length: float) -> str:
    """
    Format length in meters to a readable string.
    
    Parameters
    ----------
    length : float
        Length in meters
        
    Returns
    -------
    str
        Formatted length string
    """
    if length >= 1000:
        return f"{length / 1000:.2f} km"
    return f"{length:.2f} m"
