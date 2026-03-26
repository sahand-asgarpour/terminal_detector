
import json

with open("terminals_rhine_rotterdam_DE_etis_2017_NL_cleaned_modes_known_case_merged_1_5km.geojson", "r") as f:
    data = json.load(f)

found = 0
for feature in data["features"]:
    props = feature["properties"]
    if props.get("known_cranes", 0) > 0:
        print(f"{props.get('terminal_name')[:50]}... | cranes: {props['known_cranes']}")
        found += 1

print(f"Total features with known_cranes > 0 (1.5km): {found}")
