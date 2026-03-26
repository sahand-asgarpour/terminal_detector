"""
Script to clean and consolidate attributes in the terminals GeoJSON file.

Reads the input GeoJSON, normalises terminal names and service networks
from multiple data-source conventions, computes capacity metrics, and
writes a cleaned output file.
"""

import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INPUT_FILE: str = "terminals_rhine_rotterdam_DE_etis_2017_NL_case.geojson"
OUTPUT_FILE: str = "terminals_rhine_rotterdam_DE_etis_2017_NL_case_cleaned.geojson"

MIN_MOVE_CRANE_PER_HR: float = 30.0
MOVE_UNIT_TEU: float = 1.75
CAP_PER_CRANE_TON_PER_HR: float = 470.0
TONNES_PER_TEU: float = 8.95

# Mapping from German 'Typ' values to semicolon-separated network strings.
# The encoded characters handle UTF-8 / Latin-1 artefacts in the source file.
TYP_MAPPING: dict[str, str] = {
    "Trimodal": "rail;road;waterway",
    "Schiene/Straße": "rail;road",
    "Schiene/StraÃe": "rail;road",          # encoding artefact variant
    "Schiene/Stra\u00c3\u009fe": "rail;road",  # Ã\x9f encoding artefact
    "Schiene/Strasse": "rail;road",
    "Wasserstraße/Straße": "road;waterway",
    "WasserstraÃe/StraÃe": "road;waterway",  # encoding artefact variant
    "Wasserstra\u00c3\u009fe/Stra\u00c3\u009fe": "road;waterway",  # Ã\x9f variant
    "Wasserstrasse/Strasse": "road;waterway",
}

# Attributes to keep in the cleaned output (in order).
ATTRIBUTES_TO_KEEP: list[str] = [
    "terminal_name",
    "service_networks",
    "cranes",
    "terminal_area",
    "open_hours",
    "open_days",
    "rail_service_per_week",
    "water_service_per_week",
    "capacity_teu_per_year",
    "min_move_crane_per_hr",
    "move_unit_teu",
    "cap_per_crane_ton_per_hr",
    "terminal_cap_teu_per_hr",
    "terminal_cap_ton_per_hr",
]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _is_empty(value: object) -> bool:
    """Return True if *value* is None, empty string, or zero (for numerics).

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True when the value is considered "no data".
    """
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, (int, float)) and value == 0:
        return True
    return False


def _normalise_modes(modes_str: str) -> str:
    """Normalise a semicolon-separated modes string.

    Fixes known truncation issues (e.g. ``"waterwa"`` → ``"waterway"``)
    and sorts components alphabetically.

    Parameters
    ----------
    modes_str : str
        Raw modes string, e.g. ``"rail;road;waterwa"``.

    Returns
    -------
    str
        Cleaned and sorted semicolon-separated string.
    """
    parts: list[str] = [p.strip() for p in modes_str.split(";") if p.strip()]
    normalised: list[str] = []
    for part in parts:
        # Fix known truncation
        if part.lower().startswith("waterwa") and part.lower() != "waterway":
            part = "waterway"
        normalised.append(part.lower())
    return ";".join(sorted(set(normalised)))


def _resolve_terminal_name(props: dict) -> str | None:
    """Determine the best terminal name from available source fields.

    Priority: ``terminal_name`` → ``terminal`` → ``name``.

    Parameters
    ----------
    props : dict
        Feature properties dictionary.

    Returns
    -------
    str | None
        The resolved terminal name, or None if none found.
    """
    if not _is_empty(props.get("terminal_name")):
        return props["terminal_name"]
    if not _is_empty(props.get("terminal")):
        return props["terminal"]
    if not _is_empty(props.get("name")):
        return props["name"]
    return None


def _resolve_service_networks(props: dict) -> str | None:
    """Derive service_networks from the best available source.

    Priority order:
    1. Existing ``service_networks`` if populated.
    2. ``modes`` attribute (NL features).
    3. ``Typ`` attribute (German DE features).
    4. ``connects_to_x`` flags (ETIS features).

    Parameters
    ----------
    props : dict
        Feature properties dictionary.

    Returns
    -------
    str | None
        Semicolon-separated network string, or None.
    """
    # 1. Already populated
    if not _is_empty(props.get("service_networks")):
        return _normalise_modes(props["service_networks"])

    # 2. From 'modes'
    if not _is_empty(props.get("modes")):
        return _normalise_modes(props["modes"])

    # 3. From 'Typ'
    typ_value: str | None = props.get("Typ")
    if typ_value and typ_value in TYP_MAPPING:
        return TYP_MAPPING[typ_value]

    # 4. From connects_to_x flags
    networks: list[str] = []
    if props.get("connects_to_rail") == 1:
        networks.append("rail")
    if props.get("connects_to_road") == 1:
        networks.append("road")
    if props.get("connects_to_iww") == 1:
        networks.append("waterway")
    if props.get("connects_to_sea") == 1:
        networks.append("sea")
    if networks:
        return ";".join(sorted(networks))

    return None


def _compute_average_open_hours_days(
    features: list[dict],
) -> tuple[float, float]:
    """Compute average open_hours and open_days across features with data.

    Only features where the value is > 0 are included in the average.

    Parameters
    ----------
    features : list[dict]
        List of GeoJSON feature dictionaries.

    Returns
    -------
    tuple[float, float]
        (average_open_hours, average_open_days).
    """
    hours_vals: list[float] = []
    days_vals: list[float] = []
    for feat in features:
        props: dict = feat["properties"]
        oh: float | None = props.get("open_hours")
        od: float | None = props.get("open_days")
        if oh is not None and oh > 0:
            hours_vals.append(oh)
        if od is not None and od > 0:
            days_vals.append(od)

    avg_hours: float = sum(hours_vals) / len(hours_vals) if hours_vals else 12.0
    avg_days: float = sum(days_vals) / len(days_vals) if days_vals else 5.0
    return avg_hours, avg_days


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_geojson(input_path: str, output_path: str) -> None:
    """Read, clean, and write the terminals GeoJSON file.

    Parameters
    ----------
    input_path : str
        Path to the source GeoJSON file.
    output_path : str
        Path for the cleaned output GeoJSON file.
    """
    # Load input
    with open(input_path, "r", encoding="utf-8") as fh:
        data: dict = json.load(fh)

    features: list[dict] = data["features"]
    print(f"Loaded {len(features)} features from '{input_path}'.")

    # Pre-compute averages for open_hours / open_days
    avg_hours, avg_days = _compute_average_open_hours_days(features)
    print(f"Average open_hours = {avg_hours:.2f}, average open_days = {avg_days:.2f}")

    # Process each feature
    for feat in features:
        props: dict = feat["properties"]

        # --- Terminal name ---
        props["terminal_name"] = _resolve_terminal_name(props)

        # --- Service networks ---
        props["service_networks"] = _resolve_service_networks(props)

        # --- Rename capacity_teu → capacity_teu_per_year ---
        cap_teu: float | None = props.pop("capacity_teu", None)
        props["capacity_teu_per_year"] = cap_teu if not _is_empty(cap_teu) else None

        # --- Set constants ---
        props["min_move_crane_per_hr"] = MIN_MOVE_CRANE_PER_HR
        props["move_unit_teu"] = MOVE_UNIT_TEU
        props["cap_per_crane_ton_per_hr"] = CAP_PER_CRANE_TON_PER_HR

        # --- Capacity TEU per hour from annual capacity ---
        if (
            props["capacity_teu_per_year"] is not None
            and props["capacity_teu_per_year"] > 0
        ):
            oh: float = props.get("open_hours", 0) or 0
            od: float = props.get("open_days", 0) or 0
            # Use feature values if available, otherwise averages
            eff_hours: float = oh if oh > 0 else avg_hours
            eff_days: float = od if od > 0 else avg_days
            annual_hours: float = eff_days * 52.0 * eff_hours
            if annual_hours > 0:
                props["terminal_cap_teu_per_hr"] = round(
                    props["capacity_teu_per_year"] / annual_hours, 2
                )

        # --- Compute terminal_cap_teu_per_hr (crane-based, if still empty) ---
        cranes: int | None = props.get("cranes")
        if _is_empty(props.get("terminal_cap_teu_per_hr")):
            if not _is_empty(cranes):
                props["terminal_cap_teu_per_hr"] = round(
                    cranes * MIN_MOVE_CRANE_PER_HR * MOVE_UNIT_TEU, 2
                )
            else:
                props["terminal_cap_teu_per_hr"] = None

        # --- Compute terminal_cap_ton_per_hr ---
        if _is_empty(props.get("terminal_cap_ton_per_hr")):
            if not _is_empty(cranes):
                # Crane-based: cranes × cap_per_crane_ton_per_hr
                props["terminal_cap_ton_per_hr"] = round(
                    cranes * CAP_PER_CRANE_TON_PER_HR, 2
                )
            elif not _is_empty(props.get("terminal_cap_teu_per_hr")):
                # TEU-based fallback: terminal_cap_teu_per_hr × tonnes_per_teu
                props["terminal_cap_ton_per_hr"] = round(
                    props["terminal_cap_teu_per_hr"] * TONNES_PER_TEU, 2
                )
            else:
                props["terminal_cap_ton_per_hr"] = None

        # --- Build clean properties dict with only kept attributes ---
        clean_props: dict = {}
        for attr in ATTRIBUTES_TO_KEEP:
            clean_props[attr] = props.get(attr)

        feat["properties"] = clean_props

    # Build output GeoJSON structure (preserve CRS)
    output: dict = {
        "type": "FeatureCollection",
        "name": data.get("name", "terminals_cleaned"),
        "crs": data.get("crs"),
        "features": features,
    }

    # Write output
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, ensure_ascii=False)

    print(f"Wrote {len(features)} cleaned features to '{output_path}'.")


if __name__ == "__main__":
    # Allow running from IDE with default paths
    # or via command line if preferred (could add argparse back if needed, 
    # but for this specific request we focus on IDE runnability).
    
    # Defaults
    in_file = INPUT_FILE
    out_file = OUTPUT_FILE
    
    # If running directly, we can just call it
    process_geojson(in_file, out_file)
