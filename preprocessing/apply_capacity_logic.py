"""
Utility script to apply capacity estimation logic to an existing GeoJSON file.
"""

import json
import logging
from pathlib import Path
import sys

# Add current directory to path so we can import capacity_estimation
sys.path.append(str(Path(__file__).resolve().parent))
from capacity_estimation import estimate_hourly_capacity

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def apply_capacity_logic(input_path: str, output_path: str = None):
    """
    Apply capacity estimation logic to a GeoJSON file.
    
    Parameters
    ----------
    input_path : str
        Path to input GeoJSON.
    output_path : str, optional
        Path to output GeoJSON. If None, overwrites input.
    """
    input_p = Path(input_path)
    if not input_p.exists():
        logger.error(f"Input file {input_p} not found.")
        return

    with open(input_p, "r", encoding="utf-8") as f:
        data = json.load(f)

    count = 0
    for feature in data.get("features", []):
        props = feature.get("properties", {})
        cranes = props.get("cranes")
        
        # Only update if we have cranes
        if cranes is not None and cranes > 0:
            caps = estimate_hourly_capacity(cranes)
            props.update(caps)
            count += 1

    if output_path is None:
        output_path = input_path
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Updated capacity for {count} terminals in {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python apply_capacity_logic.py <input_geojson> [output_geojson]")
    else:
        in_file = sys.argv[1]
        out_file = sys.argv[2] if len(sys.argv) > 2 else None
        apply_capacity_logic(in_file, out_file)
