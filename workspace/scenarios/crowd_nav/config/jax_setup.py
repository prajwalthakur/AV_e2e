"""Process-wide JAX settings for the crowd-navigation scenario.

Call configure_jax() once, at program start, before anything uses JAX (entry points only:
utils/main.py, utils/close_loop.py, check/test scripts, ROS nodes). Libraries (sim.py,
mppi_bridge.py, the MPPI classes and critics) only use JAX and assume it is configured.

Settings come from the "jax" section of common_params.yaml.
"""
from __future__ import annotations

import os
import sys


def configure_jax(cfg: dict) -> None:
    """cfg: the "jax" section of common_params.yaml (enable_x64, debug_nans, preallocate, platform)."""
    # Environment variables only take effect before JAX starts its backends; fail loudly
    # instead of silently ignoring them.
    if "jax" in sys.modules:
        from jax._src import xla_bridge   # private, but the only way to check
        if xla_bridge.backends_are_initialized():
            raise RuntimeError("configure_jax() must run before any JAX computation in this process")
    if not cfg.get("preallocate", False):
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if cfg.get("platform"):
        os.environ["JAX_PLATFORMS"] = str(cfg["platform"])

    import jax
    jax.config.update("jax_enable_x64", bool(cfg.get("enable_x64", True)))
    jax.config.update("jax_debug_nans", bool(cfg.get("debug_nans", False)))
