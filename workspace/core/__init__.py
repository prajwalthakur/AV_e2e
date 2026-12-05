"""Shared backbone for all paper reproductions.

Rule: paper folders (``papers/<name>/``) import ``core``; ``core`` never imports a paper,
and papers never import each other. Code moves into ``core`` once a second paper needs it.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
