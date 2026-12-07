#!/usr/bin/env python3
"""Vanilla with DRA's sampling (std (0.2, 0.5), temperature 1) vs vanilla baseline and DRA, all with
reverse on, seed 0, first 80 univ episodes, paired. Same tables as 2026-12-07_reverse/compare.py.

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_vanilla_matched/compare.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import importlib.util  # noqa: E402

# reverse/compare.py under another name: it imports step1's compare.py as "compare" itself
_spec = importlib.util.spec_from_file_location("reverse_compare", HERE.parent / "2026-12-07_reverse" / "compare.py")
rev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rev)

R = HERE.parent / "2026-12-07_reverse"
rev.RUNS = {
    "vanilla_base": R / "vanilla_rev",                       # std (0.8, 1.0), temperature 5
    "vanilla_match": HERE / "vanilla_sv0.2_sw0.5_temp1",     # std (0.2, 0.5), temperature 1
    "dra": R / "dra_rev",                                    # std (0.2, 0.5), temperature 1
}
rev.PAIRS = [("vanilla_match", "vanilla_base"), ("dra", "vanilla_match"), ("dra", "vanilla_base")]

if __name__ == "__main__":
    rev.main()
