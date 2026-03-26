import json
import logging
from pathlib import Path
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Ground Truth Data from Image
# Area in hectares (will be converted to m2: 1 ha = 10,000 m2)
TABLE_DATA = {
    "Rotterdam World Gateway (RWG)": {"quay": 1700, "area_ha": 108, "cranes": 16},
    "APM Terminals Maasvlakte II": {"quay": 1500, "area_ha": 86, "cranes": 2.5}, # Exclude deepsea as requested
    "Hutchison Ports ECT Euromax": {"quay": 1500, "area_ha": 84, "cranes": 16},
    "Rotterdam Container Terminal": {"quay": 400, "area_ha": 17, "cranes": 3},
    "APM Terminals Rotterdam": {"quay": 1600, "area_ha": 100, "cranes": 14},
    "Delta Container Services": {"quay": 260, "area_ha": 2.5, "cranes": 2},
    "Hutchison Ports ECT Delta": {"quay": 3600, "area_ha": 272, "cranes": 34},
    "Hutchison Ports ECT Delta Barge": {"quay": 890, "area_ha": 7.5, "cranes": 3},
    "Broekman Distriport": {"quay": 635, "area_ha": 30, "cranes": 8},
    "Waalhaven Botlek Terminal": {"quay": 300, "area_ha": 10.1, "cranes": 2},
    "CTT Rotterdam": {"quay": 150, "area_ha": 8.0, "cranes": 3},
    "Matrans rott terminal; Rotterdam Short Sea Terminals": {"quay": 2980, "area_ha": 80, "cranes": 19}, # Merged 12 & 13
    "Barge Center Waalhaven": {"quay": 225, "area_ha": 6.4, "cranes": 2}
}

# Mapping: GeoJSON Name -> Table Key
NAME_MAPPING = {
    "Rotterdam World Gateway (RWG)": "Rotterdam World Gateway (RWG)",
    "Hutchison Ports ECT Euromax": "Hutchison Ports ECT Euromax",
    "Rotterdam Container Terminal": "Rotterdam Container Terminal",
    "APM Terminals Rotterdam": "APM Terminals Rotterdam",
    "Delta Container Services": "Delta Container Services",
    "Broekman Distriport": "Broekman Distriport",
    "Rotterdam Pernis Combi Terminal (PCT)": "CTT Rotterdam",
    "Bertschi Terminal Rotterdam": "Waalhaven Botlek Terminal",
    "ECT CITY terminal": "Matrans rott terminal; Rotterdam Short Sea Terminals",
    "Barge Center Waalhaven": "Barge Center Waalhaven", # Existing match
    "Rotterdam Maasvlakte - ECT": "Hutchison Ports ECT Delta",
    "ECT Delta terminal": "Hutchison Ports ECT Delta Barge",
    "Star Container Services - APM Maasvlakte II": "APM Terminals Maasvlakte II",
    "Rotterdam Shortsea terminal": "Matrans rott terminal; Rotterdam Short Sea Terminals" # If duplicate exists
}

FILES_TO_UPDATE = [
    "terminals_rhine_rotterdam_DE_etis_2017_NL_cleaned_modes_known_case.geojson",
    "terminals_rhine_rotterdam_DE_etis_2017_NL_case_cleaned.geojson",
    "training_terminals_enriched.geojson",
    "enriched_terminals.geojson",
    "enriched_terminals_14_point_model.geojson"
]

def sync_geojson(file_path):
    p = Path(file_path)
    if not p.exists():
        logger.warning(f"File {file_path} not found. Skipping.")
        return

    with open(p, 'r', encoding='utf-8') as f:
        data = json.load(f)

    features = data.get("features", [])
    new_features = []
    
    updated_count = 0
    deleted_count = 0
    
    for feat in features:
        props = feat.get("properties", {})
        name = props.get("terminal_name")
        
        # 1. Removal Step
        if name == "APMT II":
            deleted_count += 1
            continue
            
        # 2. Update Step
        table_key = NAME_MAPPING.get(name) or (name if name in TABLE_DATA else None)
        if table_key and table_key in TABLE_DATA:
            gt = TABLE_DATA[table_key]
            
            # Universal Updates
            props["terminal_name"] = table_key
            props["cranes"] = gt["cranes"]
            props["waterway_length"] = float(gt["quay"])
            props["terminal_area_effective"] = float(gt["area_ha"] * 10000)
            
            # Clean Match requirements
            props["rail_length"] = 0.0
            props["total_crane_length"] = float(gt["quay"])
            
            # Ensure capacity flag is set if we have cranes
            if gt["cranes"] > 0:
                props["crane_number_given"] = 1
            
            updated_count += 1
        
        new_features.append(feat)

    data["features"] = new_features
    
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        
    logger.info(f"File {file_path}: Updated {updated_count}, Deleted {deleted_count} features.")

if __name__ == "__main__":
    for gf in FILES_TO_UPDATE:
        sync_geojson(gf)
