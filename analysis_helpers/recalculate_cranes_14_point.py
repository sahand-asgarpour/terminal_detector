"""
Script to recalculate cranes and capacities using the 14-point model parameters.
Model: Polynomial Regression (Degree 2)
Formula: Cranes = 0.000001 * Quay^2 + 0.0070 * Quay + 0.3909
"""

import json
import logging
from pathlib import Path
import sys
import numpy as np

# Add current directory to path so we can import capacity_estimation
sys.path.append(str(Path(__file__).resolve().parent))
from capacity_estimation import estimate_hourly_capacity

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 14-Point Model Coefficients (extracted from report)
# Formula: Cranes = a * Quay^2 + b * Quay + c
COEFF_A = 0.000001
COEFF_B = 0.0070
INTERCEPT = 0.3909

def calculate_cranes_14_point(waterway_length: float) -> float:
    """
    Calculate crane count using the 14-point polynomial model.
    """
    if waterway_length is None or waterway_length <= 0:
        return 0.0
    
    # y = a*x^2 + b*x + c
    cranes = COEFF_A * (waterway_length ** 2) + COEFF_B * waterway_length + INTERCEPT
    
    # Apply floor and round
    return max(1.0, round(cranes))

def recalculate_file(input_path: str, output_path: str):
    """
    Recalculate cranes for all terminals in a GeoJSON using the 14-point model.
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
        quay = props.get("waterway_length")
        
        # We recalculate for terminals where we have quay length
        if quay and quay > 0:
            new_cranes = calculate_cranes_14_point(quay)
            props["cranes"] = new_cranes
            props["crane_calculation_method"] = "14_point_polynomial_model"
            
            # Update capacities
            caps = estimate_hourly_capacity(new_cranes)
            props.update(caps)
            count += 1

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Recalculated cranes for {count} terminals. Saved to {output_path}")

if __name__ == "__main__":
    default_input = "enriched_terminals.geojson"
    default_output = "enriched_terminals_14_point_model.geojson"
    
    in_file = sys.argv[1] if len(sys.argv) > 1 else default_input
    out_file = sys.argv[2] if len(sys.argv) > 2 else default_output
    
    recalculate_file(in_file, out_file)
