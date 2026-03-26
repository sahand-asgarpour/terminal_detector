# Container Terminal Detector

A Python module for identifying container terminals from OpenStreetMap data, estimating crane placement lengths, and detecting serving modes (water/rail/multi-modal).

## Features

- 🚢 **Container Terminal Detection**: Automatically identifies container terminals using comprehensive OSM tag combinations
- 📏 **Crane Placement Length Estimation**: Calculates quay length and rail-side length through geometric intersection analysis
- 🚂 **Serving Mode Detection**: Determines if terminals are served by water, rail, or both (multi-modal)
- 🗺️ **Interactive Visualization**: Creates beautiful Folium maps with color-coded terminals and crane placement lines
- 📊 **Export Results**: Save analysis results to CSV for further processing

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from terminal_detector import TerminalAnalyzer
from terminal_detector.visualizer import create_terminal_map, save_map

# Define bounding box (min_lat, min_lon, max_lat, max_lon)
bbox = (51.85, 4.0, 51.95, 4.3)

# Initialize analyzer
analyzer = TerminalAnalyzer(bbox)

# Fetch OSM data
analyzer.fetch_all_data()

# Analyze terminals
terminals = analyzer.analyze_terminals()

# Print results
for idx, terminal in terminals.iterrows():
    print(f"Terminal {idx}:")
    print(f"  Mode: {terminal['serving_mode']}")
    print(f"  Total crane length: {terminal['total_crane_length']:.2f} m")

# Create interactive map
map_obj = create_terminal_map(terminals, bbox)
save_map(map_obj, 'terminal_map.html')
```

## Advanced Analytics: Enrichment & Estimation

This repository provides a specialized pipeline for enriching terminal data with OpenStreetMap infrastructure and performing predictive crane number estimation.

### 1. Data Enrichment Pipeline
To enrich a GeoJSON of terminal points with area and infrastructure lengths (waterway/rail), use the `preprocessing.model_building` module.

**Command Example:**
```bash
python -m preprocessing.model_building data/input_points.geojson --enrich --output-dir models/output/ --target-col cranes
```
*Note: This process uses `terminal_detector` to perform spatial intersections with OSM waterways and railways.*

### 2. Terminal Inference & Sanity Filtering (v2)
Once enriched, you can extrapolate missing attributes using built models. The pipeline applies region-specific logic and rigorous quality control:

- **Rhine-Rotterdam (Cranes)**:
    - **Model**: Global Detailed Internal Linear (R²: 0.820).
    - **Sanity Filter**: Excludes predictions if they are **negative** (41 cases) or **outliers** (> 34 cranes). Results are marked with `predicted_is_excluded=1`.
- **Basgoed (Discovery & Recommendation)**:
    - **Initial Trial**: Attempted crane estimation using the Rhine model (Failed Sanity Check).
    - **Capacity Trial**: Switched to the Basgoed Global Capacity Model (Linear No-Log, Intercept: 4.426).
    - **Final Result**: Predicted mean is **7.4M TEU/yr** (Absurd vs 108k ground truth).
    - **Recommendation**: **Do not use** the current Basgoed models for production. The scale of OSM industrial polygons leads to extreme over-estimation. Further geographic refinement is required.

#### Execution
To re-run the inference for all regions:
```bash
python model_building/apply_crane_model.py
```
This script uses high-speed offline spatial joins with pre-downloaded bulk GPKG files (`rhine_bulk_all_v3.gpkg`) and saves results with the `_estimated_v2.geojson` suffix.

### 3. Reporting
Detailed model performance matrices, R², and equations are automatically generated in [model_building.html](file:///C:/repos/terminal_detector/model_building.html). 

> [!TIP]
> **R² vs Log-R²**: For skewed datasets, use Log-R² for model selection to ensure accuracy across small and large terminals. For raw absolute precision on major ports, Standard R² (No Log) models are preferred.

## Module Structure

```
terminal_detector/
├── __init__.py              # Package initialization
├── osm_query.py             # OSM data extraction via Overpass API
├── geometry_processor.py    # Geometric analysis and intersection calculations
├── terminal_analyzer.py     # Main analysis orchestration
├── visualizer.py            # Folium map visualization
└── utils.py                 # Helper functions and constants

preprocessing/
├── model_building.py        # Enrichment and model training pipeline
├── enrichment_utils.py      # Utilities for OSM spatial features

model_building/
├── apply_crane_model.py     # Bulk inference script
```

## Testing

Run the unit tests:

```bash
pip install pytest pytest-cov
pytest tests/ -v
```

## Dependencies

- **geopandas**: Geospatial data manipulation
- **shapely**: Geometric operations
- **folium**: Interactive map visualization
- **requests**: HTTP requests to Overpass API
- **pandas**: Data analysis
- **scikit-learn**: Regression modeling

## License

This module is provided as-is for testing and development purposes.

## Author

Created for container terminal infrastructure analysis.
