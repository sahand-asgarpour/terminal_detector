import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mock the functions based on enrich_terminals.py
from preprocessing.enrich_terminals import _plot_correlations, _MULTI_COLS, _FEATURE_SPECS

def run_verification():
    # Create mock data
    np.random.seed(42)
    n = 50
    # X feature: Area
    area = np.linspace(10000, 1000000, n)
    # Target: Cranes (quadratic relationship with noise)
    cranes = 2 + (area / 100000)**2 + np.random.normal(0, 1, n)
    cranes = np.maximum(cranes, 1) # Ensure positive
    
    # Create DataFrame
    df = pd.DataFrame({
        "terminal_name": [f"Term_{i}" for i in range(n)],
        "cranes": cranes,
        "terminal_area_effective": area,
        "waterway_length": area / 100 + np.random.normal(0, 50, n),
        "rail_length": area / 200 + np.random.normal(0, 20, n),
        "total_crane_length": area / 100 + area / 200, # Approx sum
    })
    
    # Output directory
    plot_dir = Path("plots_verify")
    plot_dir.mkdir(exist_ok=True)
    
    logger.info("Running _plot_correlations...")
    _plot_correlations(df, plot_dir)
    
    logger.info("Checking output files...")
    expected_files = [
        "crane_correlations.png",
        "crane_multivariate_regression.png",
        "model_comparison.png"
    ]
    
    for f in expected_files:
        path = plot_dir / f
        if path.exists():
            logger.info(f"✅ Created {f}")
        else:
            logger.error(f"❌ Missing {f}")

if __name__ == "__main__":
    run_verification()
