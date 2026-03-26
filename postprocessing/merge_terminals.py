"""
Module for merging close terminal nodes based on service networks and distance.
"""

import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from shapely.geometry import shape, mapping, Point

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Attributes to aggregate by Summing (known_x = partial sum, total_x = sum if all known)
SUM_ATTRIBUTES = [
    "cranes",
    "terminal_area",
    "capacity_teu_per_year",
    "terminal_cap_teu_per_hr",
    "terminal_cap_ton_per_hr",
    "predicted_cranes",
    "predicted_capacity_teu_yearly",
]

# Attributes to aggregate by Averaging (excluding empty)
# If all empty, use global average.
AVG_ATTRIBUTES = [
    "open_hours",
    "open_days",
    "rail_service_per_week",
    "water_service_per_week",
    "min_move_crane_per_hr",
    "move_unit_teu",
    "cap_per_crane_ton_per_hr",
]

EARTH_RADIUS_KM = 6371.0088


def _is_empty(val) -> bool:
    """
    Check if value is considered empty (None, NaN, 0, or empty string).
    """
    if val is None or pd.isna(val):
        return True
    if isinstance(val, str) and val.strip().lower() in ["", "nan", "none", "<na>", "0", "0.0"]:
        return True
    if isinstance(val, (int, float)):
        if math.isnan(val) or val == 0:
            return True
    return False

def _to_float(val) -> float:
    """Safe conversion to float."""
    try:
        if _is_empty(val): return 0.0
        f = float(val)
        return f if np.isfinite(f) else 0.0
    except:
        return 0.0


def _normalize_service_networks(networks_str: str | None) -> tuple[str, ...]:
    """
    Normalize service networks for grouping (lowercase, sorted, exclude sea).

    Parameters
    ----------
    networks_str : str | None
        Semicolon-delimited service network string, e.g. ``"Rail;Sea"``.

    Returns
    -------
    tuple[str, ...]
        Sorted tuple of lowercase network names (without "sea").
    """
    if not isinstance(networks_str, str) or not networks_str.strip():
        return tuple()
    parts = set(p.strip().lower() for p in networks_str.split(";") if p.strip())
    parts.discard("sea")
    return tuple(sorted(parts))


def _aggregate_properties(
    base_features: list[dict],
    global_averages: dict[str, float | None],
) -> dict:
    """
    Perform final aggregation of properties for a cluster of base features.

    Parameters
    ----------
    base_features : list[dict]
        List of GeoJSON feature dicts belonging to the cluster.
    global_averages : dict[str, float | None]
        Precomputed global averages used as fallback for AVG_ATTRIBUTES.

    Returns
    -------
    dict
        Aggregated property dictionary for the merged feature.
    """
    if not base_features:
        return {}

    # 1. Get net_tuple from the first feature (they all share it in the group)
    f0_net = base_features[0]["properties"].get("service_networks", "")
    net_tuple = _normalize_service_networks(f0_net)

    # 2. Names (Join unique names)
    names = sorted(set(
        f["properties"].get("terminal_name", "")
        for f in base_features if f["properties"].get("terminal_name")
    ))
    new_props: dict = {
        "terminal_name": " ; ".join(names),
        "service_networks": ";".join(net_tuple),
    }

    # 3. Average attributes (excluding empty)
    for attr in AVG_ATTRIBUTES:
        vals = [
            float(f["properties"].get(attr))
            for f in base_features
            if not _is_empty(f["properties"].get(attr))
        ]
        if vals:
            new_props[attr] = sum(vals) / len(vals)
        else:
            new_props[attr] = global_averages.get(attr)

    # 4. Sum attributes (known_x = partial sum, total_x = sum if all known)
    group_size = len(base_features)
    for attr in SUM_ATTRIBUTES:
        known_sum = 0.0
        known_count = 0

        for f in base_features:
            val = f["properties"].get(attr)
            if not _is_empty(val):
                known_sum += _to_float(val)
                known_count += 1

        new_props[f"known_{attr}"] = known_sum
        new_props[f"total_{attr}"] = known_sum if known_count == group_size else None

    # 5. OSM IDs
    osm_ids: set[str] = set()
    for f in base_features:
        oid = f["properties"].get("osm_id") or f["properties"].get("osm_ids")
        if oid:
            if isinstance(oid, str):
                osm_ids.update(p.strip() for p in oid.split(";") if p.strip())
            elif isinstance(oid, list):
                osm_ids.update(str(x) for x in oid)
            else:
                osm_ids.add(str(oid))
    if osm_ids:
        new_props["osm_ids"] = ";".join(sorted(osm_ids))

    return new_props


# ---------------------------------------------------------------------------
# Helpers for merge_terminals
# ---------------------------------------------------------------------------

def _compute_global_averages(features: list[dict]) -> dict[str, float | None]:
    """
    Calculate global-average fallbacks for ``AVG_ATTRIBUTES``.

    Parameters
    ----------
    features : list[dict]
        All original GeoJSON feature dicts.

    Returns
    -------
    dict[str, float | None]
        Average value per attribute (None when no valid values exist).
    """
    global_averages: dict[str, float | None] = {}
    for attr in AVG_ATTRIBUTES:
        vals = [
            float(f["properties"].get(attr))
            for f in features
            if not _is_empty(f["properties"].get(attr))
        ]
        global_averages[attr] = sum(vals) / len(vals) if vals else None
    return global_averages


def _initialise_working_features(features: list[dict]) -> list[dict]:
    """
    Wrap original GeoJSON features in working dicts for the iterative merge.

    Each working dict contains ``geometry``, ``net_tuple``, and a
    ``base_features`` list (initially just the single original feature).

    Parameters
    ----------
    features : list[dict]
        Original GeoJSON feature dicts.

    Returns
    -------
    list[dict]
        Working feature dicts ready for iterative clustering.
    """
    working: list[dict] = []
    for f in features:
        net_str = f["properties"].get("service_networks", "")
        working.append({
            "geometry": f["geometry"],
            "net_tuple": _normalize_service_networks(net_str),
            "base_features": [f],
        })
    return working


def _cluster_and_merge_iteration(
    current_features: list[dict],
    buffer_dist_km: float,
) -> tuple[list[dict], bool]:
    """
    Run one DBSCAN-based clustering iteration over *current_features*.

    Features are grouped by service-network tuple, then clustered within
    each group using haversine distance. Clusters of ≥ 2 nodes are merged
    into a single centroid node.

    Parameters
    ----------
    current_features : list[dict]
        Working feature dicts from the previous iteration.
    buffer_dist_km : float
        DBSCAN ``eps`` expressed in kilometres (converted to radians).

    Returns
    -------
    tuple[list[dict], bool]
        ``(new_features, features_consolidated)`` — the updated list and
        a flag indicating whether any merging occurred.
    """
    # Group by service-network tuple
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for f in current_features:
        groups[f["net_tuple"]].append(f)

    new_features: list[dict] = []
    features_consolidated = False

    for net_tuple, group_features in groups.items():
        # Singleton groups stay as-is
        if len(group_features) < 2:
            new_features.extend(group_features)
            continue

        # Build coordinate matrix in radians
        coords_rad = np.array([
            [
                math.radians(f["geometry"]["coordinates"][1]),
                math.radians(f["geometry"]["coordinates"][0]),
            ]
            for f in group_features
        ])

        eps_rad = buffer_dist_km / EARTH_RADIUS_KM
        labels = DBSCAN(
            eps=eps_rad, min_samples=1, metric="haversine",
        ).fit_predict(coords_rad)

        for label in set(labels):
            cluster_indices = np.where(labels == label)[0]
            cluster_nodes = [group_features[i] for i in cluster_indices]

            if len(cluster_nodes) > 1:
                features_consolidated = True
                cluster_coords = [
                    n["geometry"]["coordinates"][:2] for n in cluster_nodes
                ]
                all_base = [
                    bf for n in cluster_nodes for bf in n["base_features"]
                ]
                centroid = np.array(cluster_coords).mean(axis=0)
                new_features.append({
                    "geometry": {
                        "type": "Point",
                        "coordinates": [centroid[0], centroid[1]],
                    },
                    "net_tuple": net_tuple,
                    "base_features": all_base,
                })
            else:
                new_features.append(cluster_nodes[0])

    return new_features, features_consolidated


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def merge_terminals(
    input_file: str,
    output_file: str,
    buffer_dist_km: float = 1.5,
) -> None:
    """
    Merge close terminal nodes based on distance and shared service networks.
    Iteratively consolidates centroids until convergence.

    Parameters
    ----------
    input_file : str
        Path to input GeoJSON file.
    output_file : str
        Path to output GeoJSON file.
    buffer_dist_km : float, optional
        Merge buffer distance in km (default 1.5).
    """
    input_path = Path(input_file)
    if not input_path.exists():
        logger.error(f"Input file {input_file} does not exist.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    original_features = data["features"]
    logger.info(f"Loaded {len(original_features)} original features.")

    # Pre-calculate global averages for fallback
    global_averages = _compute_global_averages(original_features)

    # Initialise iterative features
    current_features = _initialise_working_features(original_features)

    # Iterative clustering until convergence
    max_iterations = 10
    for iteration in range(1, max_iterations + 1):
        logger.info(f"Iteration {iteration}: {len(current_features)} nodes...")

        new_features, consolidated = _cluster_and_merge_iteration(
            current_features, buffer_dist_km,
        )

        if not consolidated:
            logger.info("Convergence reached.")
            break

        logger.info(
            f"Iteration {iteration} complete: "
            f"{len(current_features)} -> {len(new_features)}"
        )
        current_features = new_features

    # Final aggregation
    final_features = [
        {
            "type": "Feature",
            "geometry": f["geometry"],
            "properties": _aggregate_properties(f["base_features"], global_averages),
        }
        for f in current_features
    ]

    # Save to GeoJSON
    output_data = {
        "type": "FeatureCollection",
        "name": Path(output_file).stem,
        "crs": data.get(
            "crs",
            {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        ),
        "features": final_features,
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Merged {len(original_features)} original features into "
        f"{len(final_features)} final features. Output saved to {output_file}"
    )


if __name__ == "__main__":
    # Default execution for IDE
    # Adjust these paths as needed for local testing
    default_input = "terminals_osm_enriched.geojson"
    default_output = "terminals_merged_example.geojson"
    default_buffer = 1.5

    import sys
    # If args provided, use them (rudimentary check)
    if len(sys.argv) > 1:
        import argparse
        parser = argparse.ArgumentParser(description="Merge close terminal nodes.")
        parser.add_argument("input_file", help="Path to input GeoJSON file")
        parser.add_argument("output_file", help="Path to output GeoJSON file")
        parser.add_argument("--buffer", type=float, default=1.5, help="Merge buffer distance in km")
        args = parser.parse_args()
        merge_terminals(args.input_file, args.output_file, args.buffer)
    else:
        # IDE / No-arg execution
        print(f"Running in IDE mode with defaults: {default_input} -> {default_output}")
        if Path(default_input).exists():
            merge_terminals(default_input, default_output, default_buffer)
        else:
            print(f"Input file {default_input} not found in current directory.")
