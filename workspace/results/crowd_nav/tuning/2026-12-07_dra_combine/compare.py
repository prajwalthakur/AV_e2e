#!/usr/bin/env python3
"""risk.combine sum vs union at the tuned DRA defaults, seeds 0 and 1 (paired, same episodes).

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_dra_combine/compare.py

Needs collision_events.csv in every run (classify_collisions.py) for the not-passive counts.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TUNING = HERE.parent
sys.path.insert(0, str(TUNING / "2026-12-07_dra_step1"))
from compare import boot, load  # noqa: E402  (same metrics as the earlier steps)

RUNS = {
    "vanilla_seed0": TUNING / "2026-12-07_dra_step1" / "vanilla_base",
    "vanilla_seed1": TUNING / "2026-12-07_dra_stepC" / "vanilla_base_seed1",
    "union_seed0": TUNING / "2026-12-07_dra_stepC" / "dra_g0.8_soft100_temp1",
    "union_seed1": HERE / "dra_union_seed1",
    "sum_seed0": HERE / "dra_sum",
    "sum_seed1": HERE / "dra_sum_seed1",
}
PAIRS = [("sum_seed0", "union_seed0"), ("sum_seed1", "union_seed1"),
         ("union_seed0", "vanilla_seed0"), ("sum_seed0", "vanilla_seed0"),
         ("union_seed1", "vanilla_seed1"), ("sum_seed1", "vanilla_seed1")]


def not_passive(run: Path) -> tuple[int, int, int, int]:
    """(events, episodes, steps) of collisions that are not passive, and passive events."""
    ev = list(csv.DictReader(open(run / "collision_events.csv")))
    act = [e for e in ev if e["category"] != "passive"]
    return len(act), len({e["episode"] for e in act}), sum(int(e["steps"]) for e in act), len(ev) - len(act)


def eta_median(run: Path) -> float:
    e = [np.load(f)["solve_eta"] for f in sorted((run / "episodes").glob("*.npz"))]
    return float(np.median(np.concatenate(e))) if "solve_eta" in np.load(next((run / "episodes").glob("*.npz"))) else np.nan


def main():
    runs = {k: v for k, v in RUNS.items() if (v / "summary.csv").exists()}
    data = {k: load(v) for k, v in runs.items()}
    keys = data["vanilla_seed0"]["keys"]
    for k, d in data.items():
        assert (d["keys"] == keys).all(), f"{k}: different episodes"
    cols = ["reached", "collided", "collision_steps", "min_clearance", "time_vs_human", "abs_dw", "all_risky"]
    print("80 episodes; min_clearance = median, others = mean. all_risky = share of solves where every rollout\n"
          "is risky (union runs: union > 0.2; sum runs: sum > 0.2, not comparable one-to-one).\n")
    print(f"{'run':15s}" + "".join(f"{c:>16s}" for c in cols) + f"{'not-passive ev (ep, steps)':>30s}{'passive ev':>11s}{'eta med':>9s}")
    for k, d in data.items():
        vals = [np.nanmedian(d[c]) if c == "min_clearance" else np.nanmean(d[c]) for c in cols]
        np_ev, np_ep, np_st, pas = not_passive(runs[k])
        print(f"{k:15s}" + "".join(f"{v:16.3f}" for v in vals) + f"{f'{np_ev} ({np_ep}, {np_st})':>30s}{pas:>11d}{eta_median(runs[k]):9.2f}")
    print("\nPaired differences A - B (mean [95% CI]); * = CI excludes 0")
    for c in ("collided", "collision_steps", "reached", "min_clearance", "time_vs_human", "abs_dw"):
        print(f"  {c}")
        for a, b in PAIRS:
            if a in data and b in data:
                m, lo, hi = boot(data[a][c].astype(float) - data[b][c].astype(float))
                star = " *" if lo > 0 or hi < 0 else ""
                print(f"    {a:12s} - {b:14s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]{star}")


if __name__ == "__main__":
    main()
