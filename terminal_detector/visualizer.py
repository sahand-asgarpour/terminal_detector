"""
Visualization module for container terminal analysis results.

This module provides functions to create interactive Folium maps displaying
container terminals, crane placement lines, and related infrastructure.
"""

import logging
from typing import Tuple, Optional

import folium
from folium import plugins
import geopandas as gpd
from shapely.geometry import LineString, MultiLineString

logger = logging.getLogger(__name__)

# Color scheme for terminal types
TERMINAL_COLORS = {
    'water': '#2196F3',      # Blue
    'rail': '#FF9800',       # Orange
    'multi-modal': '#9C27B0', # Purple
    'unknown': '#9E9E9E'     # Gray
}

CRANE_LINE_COLOR = '#F44336'  # Red


def create_terminal_map(
    terminals: gpd.GeoDataFrame,
    bbox: Tuple[float, float, float, float],
    include_infrastructure: bool = False,
    waterways: Optional[gpd.GeoDataFrame] = None,
    railways: Optional[gpd.GeoDataFrame] = None
) -> folium.Map:
    """
    Create an interactive Folium map with container terminals and crane lines.
    
    Parameters
    ----------
    terminals : gpd.GeoDataFrame
        GeoDataFrame containing analyzed terminal data
    bbox : Tuple[float, float, float, float]
        Bounding box as (min_lat, min_lon, max_lat, max_lon)
    include_infrastructure : bool, optional
        Whether to include waterway and railway layers, by default False
    waterways : Optional[gpd.GeoDataFrame], optional
        Waterways data to display, by default None
    railways : Optional[gpd.GeoDataFrame], optional
        Railways data to display, by default None
        
    Returns
    -------
    folium.Map
        Interactive Folium map object
    """
    # Calculate map center
    min_lat, min_lon, max_lat, max_lon = bbox
    center_lat = (min_lat + max_lat) / 2
    center_lon = (min_lon + max_lon) / 2
    
    # Create base map
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Add layer control
    feature_groups = {}
    
    # Add infrastructure layers if requested
    if include_infrastructure:
        if waterways is not None and not waterways.empty:
            feature_groups['waterways'] = _add_waterways_layer(m, waterways)
        
        if railways is not None and not railways.empty:
            feature_groups['railways'] = _add_railways_layer(m, railways)
    
    # Add terminals layer
    if not terminals.empty:
        feature_groups['terminals'] = _add_terminals_layer(m, terminals)
        
        # Add crane lines layer
        feature_groups['crane_lines'] = _add_crane_lines_layer(m, terminals)
    
    # Add layer control
    folium.LayerControl(collapsed=False).add_to(m)
    
    # Add fullscreen button
    plugins.Fullscreen(
        position='topright',
        title='Enter fullscreen',
        title_cancel='Exit fullscreen',
        force_separate_button=True
    ).add_to(m)
    
    # Fit bounds to bbox
    m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]])
    
    logger.info(f"Created map with {len(terminals)} terminals")
    
    return m


def _add_terminals_layer(
    map_obj: folium.Map,
    terminals: gpd.GeoDataFrame
) -> folium.FeatureGroup:
    """
    Add container terminals as polygons to the map.
    
    Confirmed container terminals (cargo=container) have solid bright colors.
    Potential terminals have lighter, more muted colors.
    
    Parameters
    ----------
    map_obj : folium.Map
        Folium map object
    terminals : gpd.GeoDataFrame
        Terminals GeoDataFrame
        
    Returns
    -------
    folium.FeatureGroup
        Feature group containing terminals
    """
    fg = folium.FeatureGroup(name='Container Terminals', show=True)
    
    for idx, row in terminals.iterrows():
        geom = row.geometry
        serving_mode = row.get('serving_mode', 'unknown')
        is_confirmed = row.get('is_confirmed_container', False)
        
        # Get base color
        base_color = TERMINAL_COLORS.get(serving_mode, TERMINAL_COLORS['unknown'])
        
        # Adjust styling based on confirmation status
        if is_confirmed:
            # Confirmed: solid, brighter
            fill_opacity = 0.5
            weight = 2
            dash_array = None
        else:
            # Potential: lighter, dashed border
            fill_opacity = 0.3
            weight = 2
            dash_array = '5, 5'
        
        # Create popup content
        popup_html = _create_terminal_popup(row)
        
        # Convert geometry to GeoJSON
        style_dict = {
            'fillColor': base_color,
            'color': base_color,
            'weight': weight,
            'fillOpacity': fill_opacity
        }
        
        if dash_array:
            style_dict['dashArray'] = dash_array
        
        geojson = folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda x, style=style_dict: style,
            popup=folium.Popup(popup_html, max_width=300)
        )
        
        geojson.add_to(fg)
    
    fg.add_to(map_obj)
    return fg


def _add_crane_lines_layer(
    map_obj: folium.Map,
    terminals: gpd.GeoDataFrame
) -> folium.FeatureGroup:
    """
    Add crane placement lines to the map.
    
    Parameters
    ----------
    map_obj : folium.Map
        Folium map object
    terminals : gpd.GeoDataFrame
        Terminals GeoDataFrame with crane line geometries
        
    Returns
    -------
    folium.FeatureGroup
        Feature group containing crane lines
    """
    fg = folium.FeatureGroup(name='Crane Placement Lines', show=True)
    
    for idx, row in terminals.iterrows():
        # Add waterway crane line
        if 'waterway_line' in row and row['waterway_line'] is not None:
            _add_line_to_map(
                fg,
                row['waterway_line'],
                CRANE_LINE_COLOR,
                f"Waterway Line ({row.get('waterway_length', 0):.0f}m)",
                dash_array='5, 5'
            )
        
        # Add railway crane line
        if 'railway_line' in row and row['railway_line'] is not None:
            _add_line_to_map(
                fg,
                row['railway_line'],
                '#FF5722',  # Deep Orange
                f"Rail Line ({row.get('rail_length', 0):.0f}m)",
                dash_array='5, 5'
            )
    
    fg.add_to(map_obj)
    return fg


def _add_waterways_layer(
    map_obj: folium.Map,
    waterways: gpd.GeoDataFrame
) -> folium.FeatureGroup:
    """
    Add waterways as background layer.
    
    Parameters
    ----------
    map_obj : folium.Map
        Folium map object
    waterways : gpd.GeoDataFrame
        Waterways GeoDataFrame
        
    Returns
    -------
    folium.FeatureGroup
        Feature group containing waterways
    """
    fg = folium.FeatureGroup(name='Waterways', show=False)
    
    for idx, row in waterways.iterrows():
        geom = row.geometry
        
        folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda x: {
                'color': '#1565C0',
                'weight': 2,
                'opacity': 0.6,
                'fillColor': '#64B5F6',
                'fillOpacity': 0.2
            }
        ).add_to(fg)
    
    fg.add_to(map_obj)
    return fg


def _add_railways_layer(
    map_obj: folium.Map,
    railways: gpd.GeoDataFrame
) -> folium.FeatureGroup:
    """
    Add railways as background layer.
    
    Parameters
    ----------
    map_obj : folium.Map
        Folium map object
    railways : gpd.GeoDataFrame
        Railways GeoDataFrame
        
    Returns
    -------
    folium.FeatureGroup
        Feature group containing railways
    """
    fg = folium.FeatureGroup(name='Railways', show=False)
    
    for idx, row in railways.iterrows():
        geom = row.geometry
        
        folium.GeoJson(
            geom.__geo_interface__,
            style_function=lambda x: {
                'color': '#424242',
                'weight': 3,
                'opacity': 0.7
            }
        ).add_to(fg)
    
    fg.add_to(map_obj)
    return fg


def _add_line_to_map(
    feature_group: folium.FeatureGroup,
    line_geom: LineString,
    color: str,
    tooltip: str,
    dash_array: str = None
) -> None:
    """
    Add a LineString to a feature group.
    
    Parameters
    ----------
    feature_group : folium.FeatureGroup
        Feature group to add line to
    line_geom : LineString
        Line geometry
    color : str
        Line color
    tooltip : str
        Tooltip text
    dash_array : str, optional
        Dash pattern (e.g., '5, 5'), by default None
    """
    if isinstance(line_geom, MultiLineString):
        # Handle MultiLineString
        for line in line_geom.geoms:
            _add_single_line(feature_group, line, color, tooltip, dash_array)
    else:
        _add_single_line(feature_group, line_geom, color, tooltip, dash_array)


def _add_single_line(
    feature_group: folium.FeatureGroup,
    line: LineString,
    color: str,
    tooltip: str,
    dash_array: str = None
) -> None:
    """Add a single LineString to feature group."""
    coords = list(line.coords)
    lat_lons = [(lat, lon) for lon, lat in coords]
    
    style = {
        'color': color,
        'weight': 3,
        'opacity': 0.8
    }
    
    if dash_array:
        style['dashArray'] = dash_array
    
    folium.PolyLine(
        lat_lons,
        tooltip=tooltip,
        **style
    ).add_to(feature_group)


def _create_terminal_popup(row: gpd.GeoSeries) -> str:
    """
    Create HTML popup content for a terminal.
    
    Parameters
    ----------
    row : gpd.GeoSeries
        Terminal row with analysis results
        
    Returns
    -------
    str
        HTML string for popup
    """
    tags = row.get('tags', {})
    name = tags.get('name', 'Unknown Terminal') if isinstance(tags, dict) else 'Unknown Terminal'
    
    waterway_length = row.get('waterway_length', 0)
    rail_length = row.get('rail_length', 0)
    total_length = row.get('total_crane_length', 0)
    serving_mode = row.get('serving_mode', 'unknown')
    osm_id = row.get('osm_id', 'N/A')
    is_confirmed = row.get('is_confirmed_container', False)
    
    # Get mode icon
    mode_icon = {
        'water': '🚢',
        'rail': '🚂',
        'multi-modal': '🚢🚂',
        'unknown': '❓'
    }.get(serving_mode, '❓')
    
    # Confirmation badge
    if is_confirmed:
        confirmation_badge = '<span style="background-color: #4CAF50; color: white; padding: 2px 8px; border-radius: 3px; font-size: 11px;">✓ Cargo: Container</span>'
    else:
        confirmation_badge = '<span style="background-color: #FFC107; color: black; padding: 2px 8px; border-radius: 3px; font-size: 11px;">? Potential</span>'
    
    html = f"""
    <div style="font-family: Arial, sans-serif; min-width: 200px;">
        <h4 style="margin: 0 0 10px 0; color: #333;">{mode_icon} {name}</h4>
        <div style="margin-bottom: 8px;">{confirmation_badge}</div>
        <table style="width: 100%; border-collapse: collapse;">
            <tr>
                <td style="padding: 4px; font-weight: bold;">OSM ID:</td>
                <td style="padding: 4px;">{osm_id}</td>
            </tr>
            <tr style="background-color: #f5f5f5;">
                <td style="padding: 4px; font-weight: bold;">Mode:</td>
                <td style="padding: 4px;">{serving_mode.replace('-', ' ').title()}</td>
            </tr>
            <tr>
                <td style="padding: 4px; font-weight: bold;">Quay Length:</td>
                <td style="padding: 4px;">{waterway_length:.0f} m</td>
            </tr>
            <tr style="background-color: #f5f5f5;">
                <td style="padding: 4px; font-weight: bold;">Rail Length:</td>
                <td style="padding: 4px;">{rail_length:.0f} m</td>
            </tr>
            <tr>
                <td style="padding: 4px; font-weight: bold;"><strong>Total:</strong></td>
                <td style="padding: 4px;"><strong>{total_length:.0f} m</strong></td>
            </tr>
        </table>
    </div>
    """
    
    return html


def save_map(map_obj: folium.Map, filepath: str) -> None:
    """
    Save Folium map to HTML file.
    
    Parameters
    ----------
    map_obj : folium.Map
        Folium map object
    filepath : str
        Output file path
    """
    map_obj.save(filepath)
    logger.info(f"Map saved to: {filepath}")
