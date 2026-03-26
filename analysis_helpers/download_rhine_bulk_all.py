import geopandas as gpd
import pandas as pd
import os
import sys
import logging
from typing import List, Dict
import numpy as np
import requests
import json
import time
from shapely.geometry import Point, LineString, Polygon, MultiPolygon

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

OVERPASS_URL = "https://overpass.kumi.systems/api/interpreter"

def _convert_overpass_to_gdf(data: Dict) -> gpd.GeoDataFrame:
    elements = data.get('elements', [])
    features = []
    nodes = {e['id']: (e['lon'], e['lat']) for e in elements if e['type'] == 'node'}
    
    for e in elements:
        tags = e.get('tags', {})
        if e['type'] == 'node' and tags:
            features.append({'id': e['id'], 'tags': tags, 'geometry': Point(e['lon'], e['lat'])})
        elif e['type'] == 'way' and 'nodes' in e:
            coords = [nodes[node_id] for node_id in e['nodes'] if node_id in nodes]
            if len(coords) < 2: continue
            geom = LineString(coords)
            # If closed and has area-type tags, make polygon
            if coords[0] == coords[-1] and len(coords) >= 4:
                try: geom = Polygon(coords)
                except: pass
            features.append({'id': e['id'], 'tags': tags, 'geometry': geom})
            
    if not features: return gpd.GeoDataFrame(columns=['geometry', 'id', 'tags'], crs="EPSG:4326")
    return gpd.GeoDataFrame(features, crs="EPSG:4326")

def download_targeted_bulk():
    pts = gpd.read_file(r'model_runs/terminals_rhine_rotterdam_DE_etis_2017_NL_cleaned_modes_known_case.geojson')
    batch_size = 8 # Smaller for the more inclusive query
    all_results = []
    out_path = r'model_runs/rhine_bulk_all_v3.gpkg'
    
    for i in range(0, len(pts), batch_size):
        batch = pts.iloc[i:i+batch_size]
        logger.info(f"Batch {i//batch_size + 1}/{int(np.ceil(len(pts)/batch_size))}...")
        
        clauses = []
        for _, row in batch.iterrows():
            lat, lon = row.geometry.y, row.geometry.x
            # Very inclusive for terminals
            clauses.append(f'nwr["industrial"](around:1500, {lat}, {lon});')
            clauses.append(f'nwr["landuse"="industrial"](around:1500, {lat}, {lon});')
            clauses.append(f'nwr["amenity"="terminal"](around:1500, {lat}, {lon});')
            clauses.append(f'nwr["cargo"](around:1500, {lat}, {lon});')
            # Infra
            clauses.append(f'nwr["waterway"](around:2000, {lat}, {lon});')
            clauses.append(f'nwr["railway"](around:2000, {lat}, {lon});')
            
        full_query = f"[out:json][timeout:180];( {''.join(clauses)} );out body;>;out skel qt;"
        
        for attempt in range(4):
            try:
                r = requests.post(OVERPASS_URL, data={"data": full_query}, timeout=200)
                if r.status_code == 429:
                    time.sleep(45); continue
                r.raise_for_status()
                gdf = _convert_overpass_to_gdf(r.json())
                if not gdf.empty:
                    all_results.append(gdf)
                    logger.info(f"  Success: {len(gdf)} features.")
                break
            except Exception as e:
                logger.error(f"  Fail: {e}"); time.sleep(10)
        time.sleep(2)

    if not all_results: return
    combined = pd.concat(all_results).drop_duplicates(subset=['id'])
    
    # Layering
    polys = combined[combined.geometry.type.isin(['Polygon', 'MultiPolygon'])].copy()
    # Terminals are industrial or port or tagged as container/terminal
    terminals = polys[polys.tags.apply(lambda t: any(k in str(t).lower() for k in ['industrial', 'port', 'terminal', 'container', 'cargo', 'harbour']))].copy()
    
    waterways = combined[combined.tags.apply(lambda t: 'waterway' in str(t).lower() or 'canal' in str(t).lower())].copy()
    railways = combined[combined.tags.apply(lambda t: 'railway' in str(t).lower())].copy()

    if not terminals.empty: terminals.to_file(out_path, layer='terminals', driver='GPKG')
    if not waterways.empty: waterways.to_file(out_path, layer='waterways', driver='GPKG')
    if not railways.empty: railways.to_file(out_path, layer='railways', driver='GPKG')
    logger.info(f"DONE. Saved to {out_path}")

if __name__ == "__main__":
    download_targeted_bulk()
