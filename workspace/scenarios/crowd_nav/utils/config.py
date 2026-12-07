"""Config files of the crowd-navigation scenario (scenarios/crowd_nav/config/).

sim_config.yaml and mppi_config.yaml both import robot_config.yaml, which imports
common_params.yaml; load_config follows the imports (see config/config_loader.py).
"""
from __future__ import annotations

from pathlib import Path

from ..config.config_loader import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
SIM_CONFIG = CONFIG_DIR / "sim_config.yaml"
MPPI_CONFIG = CONFIG_DIR / "mppi_config.yaml"

__all__ = ["CONFIG_DIR", "SIM_CONFIG", "MPPI_CONFIG", "load_config"]
