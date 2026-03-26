import geopandas as gpd
import pandas as pd
import numpy as np
import logging
import os
import math

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def is_empty(val):
    if val is None or pd.isna(val): return True
    if isinstance(val, str) and val.strip().lower() in ["", "nan", "none", "<na>"]: return True
    try:
        f = float(val)
        if f == 0 or not math.isfinite(f): return True
    except: pass
    return False

def recalculate_capacities(file_path):
    logger.info(f"Recalculating capacities for {file_path}...")
    df = gpd.read_file(file_path)
    
    # 1. Determine active cranes
    # Use 'cranes' if available, else 'predicted_cranes' (if not excluded)
    # For merged files, use 'known_cranes' and 'known_predicted_cranes'?
    # Actually, let's look at the columns to distinguish between estimated and merged.
    
    is_merged = 'known_cranes' in df.columns
    
    def get_total_cranes(row):
        if is_merged:
            k_cranes = float(row.get('known_cranes', 0)) if not is_empty(row.get('known_cranes')) else 0
            k_pred = float(row.get('known_predicted_cranes', 0)) if not is_empty(row.get('known_predicted_cranes')) else 0
            return k_cranes + k_pred
        else:
            given = float(row.get('cranes', 0)) if not is_empty(row.get('cranes')) else 0
            if given > 0: return given
            if row.get('predicted_is_excluded') in [0, '0', 0.0]:
                return float(row.get('predicted_cranes', 0)) if not is_empty(row.get('predicted_cranes')) else 0
            return 0.0

    # 2. Extract parameters (use global defaults if missing per row)
    # Default parameters based on previous inspection
    DEF_MOVE_UNIT = 1.75
    DEF_MIN_MOVE = 18.0
    DEF_CAP_TON = 282.0

    for idx, row in df.iterrows():
        n_cranes = get_total_cranes(row)
        
        move_unit = float(row.get('move_unit_teu')) if not is_empty(row.get('move_unit_teu')) else DEF_MOVE_UNIT
        min_move = float(row.get('min_move_crane_per_hr')) if not is_empty(row.get('min_move_crane_per_hr')) else DEF_MIN_MOVE
        cap_ton_per_crane = float(row.get('cap_per_crane_ton_per_hr')) if not is_empty(row.get('cap_per_crane_ton_per_hr')) else DEF_CAP_TON
        
        # Calculate
        teu_hr = n_cranes * min_move * move_unit
        ton_hr = n_cranes * cap_ton_per_crane
        
        if is_merged:
            # For merged, we might want to update the 'known_' and 'total_' variants if they exist
            # But the user just asked to fill the "correct columns".
            # Usually 'terminal_cap_teu_per_hr' is the target.
            df.at[idx, 'terminal_cap_teu_per_hr'] = teu_hr
            df.at[idx, 'terminal_cap_ton_per_hr'] = ton_hr
        else:
            df.at[idx, 'terminal_cap_teu_per_hr'] = teu_hr
            df.at[idx, 'terminal_cap_ton_per_hr'] = ton_hr

    # Save to temp
    temp_path = file_path.replace(".geojson", "_recalc.geojson")
    df.to_file(temp_path, driver='GeoJSON')
    logger.info(f"DONE: {file_path} -> {temp_path}")

if __name__ == "__main__":
    v2_file = r'model_runs/terminals_rhine_rotterdam_DE_etis_2017_NL_cleaned_modes_known_case_estimated_v2.geojson'
    merged_file = r'model_runs/terminals_rhine_rotterdam_merged_4.5km.geojson'
    
    if os.path.exists(v2_file):
        recalculate_capacities(v2_file)
    if os.path.exists(merged_file):
        recalculate_capacities(merged_file)
