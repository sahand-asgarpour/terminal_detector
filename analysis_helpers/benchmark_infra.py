import geopandas as gpd
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error

# Ground Truth Table provided by user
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

def benchmark():
    # Load enriched training data
    try:
        df = gpd.read_file('training_terminals_enriched.geojson')
    except Exception as e:
        print(f"Error loading GeoJSON: {e}")
        return

    results = []
    
    for gt in ground_truth_data:
        gt_name = gt["terminal_name"]
        # Normalize and match
        match = df[df["terminal_name"].str.contains(gt_name.split('(')[0].strip(), case=False, na=False)]
        
        # If no strict match, try a more fuzzy approach or just the first word
        if match.empty:
            first_word = gt_name.split()[0]
            match = df[df["terminal_name"].str.contains(first_word, case=False, na=False)]

        if not match.empty:
            best_match = match.iloc[0]
            results.append({
                "Name": gt_name,
                "GT Quay": gt["gt_quay"],
                "OSM Quay": best_match.get("waterway_length", 0),
                "GT Cranes": gt["gt_cranes"],
                "OSM Cranes": best_match.get("cranes", 0),
                "OSM Area": best_match.get("terminal_area_effective", 0)
            })
        else:
            print(f"Warning: No match found for {gt_name}")

    if not results:
        print("No matches found at all.")
        return

    res_df = pd.DataFrame(results)
    
    # Calculate differences
    res_df["Quay Diff"] = res_df["OSM Quay"] - res_df["GT Quay"]
    res_df["Cranes Diff"] = res_df["OSM Cranes"] - res_df["GT Cranes"]
    
    # Calculate MSE
    mse_quay = mean_squared_error(res_df["GT Quay"], res_df["OSM Quay"])
    mse_cranes = mean_squared_error(res_df["GT Cranes"], res_df["OSM Cranes"])
    
    print("\n--- INFRASTRUCTURE COMPARISON ---")
    print(res_df.to_string(index=False, columns=["Name", "GT Quay", "OSM Quay", "Quay Diff", "OSM Area", "GT Cranes", "OSM Cranes", "Cranes Diff"]))
    
    print("\n--- METRICS ---")
    print(f"Mean Squared Error (Quay Length): {mse_quay:.2f}")
    print(f"Mean Squared Error (Cranes): {mse_cranes:.2f}")
    print(f"Root Mean Squared Error (Quay Length): {np.sqrt(mse_quay):.2f}")
    print(f"Root Mean Squared Error (Cranes): {np.sqrt(mse_cranes):.2f}")

if __name__ == "__main__":
    benchmark()
