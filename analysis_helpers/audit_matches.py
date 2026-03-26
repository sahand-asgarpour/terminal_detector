import geopandas as gpd
import pandas as pd

# Ground Truth Table
ground_truth_data = [
    {"terminal_name": "Rotterdam World Gateway (RWG)", "gt_quay": 1700, "gt_cranes": 16},
    {"terminal_name": "APM Terminals Maasvlakte II", "gt_quay": 1500, "gt_cranes": 13},
    {"terminal_name": "Hutchison Ports ECT Euromax", "gt_quay": 1500, "gt_cranes": 16},
    {"terminal_name": "Rotterdam Container Terminal", "gt_quay": 400, "gt_cranes": 3},
    {"terminal_name": "APM Terminals Rotterdam", "gt_quay": 1600, "gt_cranes": 14},
    {"terminal_name": "Delta Container Services", "gt_quay": 260, "gt_cranes": 2},
    {"terminal_name": "Hutchison Ports ECT Delta", "gt_quay": 3600, "gt_cranes": 34},
    {"terminal_name": "Hutchison Ports ECT Delta Barge", "gt_quay": 890, "gt_cranes": 3},
    {"terminal_name": "Broekman Distriport", "gt_quay": 635, "gt_cranes": 8},
    {"terminal_name": "Waalhaven Botlek Terminal", "gt_quay": 300, "gt_cranes": 2},
    {"terminal_name": "CTT Rotterdam", "gt_quay": 150, "gt_cranes": 3},
    {"terminal_name": "Matrans Rotterdam Terminal", "gt_quay": 1180, "gt_cranes": 5},
    {"terminal_name": "Rotterdam Short Sea Terminals", "gt_quay": 1800, "gt_cranes": 14},
    {"terminal_name": "Barge Center Waalhaven", "gt_quay": 225, "gt_cranes": 2},
]

def audit_matches():
    df = gpd.read_file('training_terminals_enriched.geojson')
    
    results = []
    matched_osm_ids = {} # osm_name -> list of GT names
    
    for gt in ground_truth_data:
        gt_name = gt["terminal_name"]
        
        # 1. Try Exact Match (ignoring case)
        match = df[df["terminal_name"].str.strip().str.lower() == gt_name.strip().lower()]
        match_type = "Exact"
        
        # 2. Try Partial Match (contains)
        if match.empty:
            match = df[df["terminal_name"].str.contains(gt_name.split('(')[0].strip(), case=False, na=False)]
            match_type = "Partial"
            
        # 3. Special handling for acronyms/short names
        if match.empty:
            if "APM Terminals Maasvlakte II" in gt_name:
                match = df[df["terminal_name"] == "APMT II"]
                match_type = "Manual (Acronym)"
            elif "ECT Delta" in gt_name:
                match = df[df["terminal_name"] == "ECT Delta terminal"]
                match_type = "Manual (Group)"
            elif "Short Sea" in gt_name:
                match = df[df["terminal_name"] == "Rotterdam Shortsea terminal"]
                match_type = "Manual (Spelling)"

        if not match.empty:
            best_match = match.iloc[0]
            osm_name = best_match["terminal_name"]
            results.append({
                "GT Name": gt_name,
                "OSM Name": osm_name,
                "Match Type": match_type,
                "GT Cranes": gt["gt_cranes"],
                "OSM Cranes": best_match["cranes"]
            })
            
            if osm_name not in matched_osm_ids:
                matched_osm_ids[osm_name] = []
            matched_osm_ids[osm_name].append(gt_name)
        else:
            results.append({
                "GT Name": gt_name,
                "OSM Name": "NOT FOUND",
                "Match Type": "None",
                "GT Cranes": gt["gt_cranes"],
                "OSM Cranes": None
            })

    print("--- MATCH AUDIT REPORT ---")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    
    print("\n--- DUPLICATE / MESSY MATCH ANALYSIS ---")
    has_dupes = False
    for osm_name, gt_names in matched_osm_ids.items():
        if len(gt_names) > 1:
            print(f"OSM Feature '{osm_name}' matched to MULTIPLE table entries: {', '.join(gt_names)}")
            has_dupes = True
    if not has_dupes:
        print("No many-to-one matches found.")

if __name__ == "__main__":
    audit_matches()
