"""
Container Terminal Detection Module

A module for identifying container terminals from OpenStreetMap data,
estimating crane placement lengths, and detecting serving modes.
"""

from .terminal_analyzer import TerminalAnalyzer
from .visualizer import create_terminal_map, save_map

__version__ = "0.1.0"
__all__ = ["TerminalAnalyzer", "create_terminal_map", "save_map"]
