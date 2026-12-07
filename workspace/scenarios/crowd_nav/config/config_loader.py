#!/usr/bin/env python3
"""YAML configs that can import other YAML files.

A file may start with

    imports: [robot_config.yaml]      # paths relative to this file

Each file owns its top-level keys. Loading merges the file's sections with those of its
imports (recursively); a file reached twice (e.g. common_params.yaml via two routes) is read
once. Two different files defining the same top-level key is an error, so no value is ever
silently overridden.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(*paths) -> dict:
    """Load and merge one or more config files (and everything they import)."""
    merged: dict = {}
    owner: dict = {}
    seen: set = set()

    def visit(path: Path, stack: tuple) -> None:
        path = Path(path).resolve()
        if path in stack:
            raise ValueError(f"import cycle: {' -> '.join(p.name for p in stack + (path,))}")
        if path in seen:
            return
        seen.add(path)
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        for imp in cfg.pop("imports", None) or []:
            visit(path.parent / imp, stack + (path,))
        for key, val in cfg.items():
            if key in merged:
                raise ValueError(f"config key '{key}' is defined in both {owner[key].name} and {path.name}")
            merged[key] = val
            owner[key] = path

    for p in paths:
        visit(Path(p), ())
    return merged


def configLoader(path: str):
    """Kept for the ROS nodes; same as load_config(path)."""
    return load_config(path)
