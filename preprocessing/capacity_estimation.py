"""
Standalone module for terminal capacity estimation logic.
"""

import logging

logger = logging.getLogger(__name__)

# Formula constants for capacity estimation
MIN_MOVE_CRANE_PER_HR: float = 30.0
MOVE_UNIT_TEU: float = 1.75
CAP_PER_CRANE_TON_PER_HR: float = 470.0

def estimate_hourly_capacity(cranes: float) -> dict:
    """
    Estimate hourly TEU and Ton capacity based on crane count.
    
    Parameters
    ----------
    cranes : float
        Number of cranes.
        
    Returns
    -------
    dict
        Dictionary containing:
        - terminal_cap_teu_per_hr
        - terminal_cap_ton_per_hr
    """
    if cranes is None or cranes <= 0:
        return {
            "terminal_cap_teu_per_hr": 0.0,
            "terminal_cap_ton_per_hr": 0.0
        }
    
    teu_cap = round(cranes * MIN_MOVE_CRANE_PER_HR * MOVE_UNIT_TEU, 2)
    ton_cap = round(cranes * CAP_PER_CRANE_TON_PER_HR, 2)
    
    return {
        "terminal_cap_teu_per_hr": teu_cap,
        "terminal_cap_ton_per_hr": ton_cap
    }
