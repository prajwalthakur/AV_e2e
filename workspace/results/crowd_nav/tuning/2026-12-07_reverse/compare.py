#!/usr/bin/env python3
"""Reverse driving (v_min -0.3, PreferForwardCritic on) vs forward-only, DRA (defaults, union) and
vanilla, seed 0, first 80 univ episodes, paired over the same episodes.

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_reverse/compare.py

Collision events are split by closing speed as in 2026-12-07_fault_split (robot-driven: the robot moved
toward the person and closed faster than the person); "stopped" = |v| < 0.1 m/s at the onset.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = HERE.parent
sys.path.insert(0, str(T / "2026-12-07_dra_step1"))
sys.path.insert(0, str(T / "2026-12-07_fault_split"))
from compare import boot, load  # noqa: E402
from fault_split import events  # noqa: E402

RUNS = {
    "vanilla_fwd": T / "2026-12-07_dra_step1" / "vanilla_base",
    "vanilla_rev": HERE / "vanilla_rev",
    "dra_fwd": T / "2026-12-07_dra_stepC" / "dra_g0.8_soft100_temp1",     # = current DRA defaults
    "dra_rev": HERE / "dra_rev",
}
PAIRS = [("vanilla_rev", "vanilla_fwd"), ("dra_rev", "dra_fwd"), ("dra_rev", "vanilla_rev"), ("dra_fwd", "vanilla_fwd")]
DT = 0.2


def reverse_stats(run: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per episode: share of steps with v < 0, and mean length [s] of reversing stretches (nan if none)."""
    frac, dur = [], []
    for f in sorted((run / "episodes").glob("*.npz")):
        rev = np.load(f)["u"][1:, 0] < -1e-6
        frac.append(rev.mean() if len(rev) else 0.0)
        starts = np.flatnonzero(rev & ~np.r_[False, rev[:-1]])
        ends = np.flatnonzero(rev & ~np.r_[rev[1:], False])
        dur.append(np.mean(ends - starts + 1) * DT if len(starts) else np.nan)
    return np.asarray(frac), np.asarray(dur)


def main():
    from scenarios.crowd_nav.config.config_loader import load_config
    from scenarios.crowd_nav.config.jax_setup import configure_jax
    from scenarios.crowd_nav.utils.config import SIM_CONFIG
    configure_jax(load_config(SIM_CONFIG)["jax"])

    data = {k: load(v) for k, v in RUNS.items()}
    keys = next(iter(data.values()))["keys"]
    for k, d in data.items():
        assert (d["keys"] == keys).all(), f"{k}: different episodes"
    for k, run in RUNS.items():
        ev, n = events(run)
        rd = np.zeros(n)
        for e in ev:
            rd[e["episode"]] += e["robot_driven"]
        d = data[k]
        d["robot_driven"], d["ev"] = rd, ev
        d["rev_frac"], d["rev_dur"] = reverse_stats(run)

    cols = ["reached", "collided", "collision_steps", "min_clearance", "time_vs_human", "abs_dw"]
    print("80 episodes, seed 0; min_clearance = median, others = mean; time_vs_human over reached episodes.\n")
    print(f"{'run':12s}" + "".join(f"{c:>16s}" for c in cols))
    for k, d in data.items():
        vals = [np.nanmedian(d[c]) if c == "min_clearance" else np.nanmean(d[c]) for c in cols]
        print(f"{k:12s}" + "".join(f"{v:16.3f}" for v in vals))

    print(f"\n{'run':12s}{'events':>8s}{'robot-driven (ep, steps)':>26s}{'person-driven':>15s}"
          f"{'stopped at onset':>18s}{'reversing at onset':>20s}{'steps v<0':>11s}{'ep with v<0':>13s}{'mean rev [s]':>14s}")
    for k, d in data.items():
        ev = d["ev"]
        rd = [e for e in ev if e["robot_driven"]]
        stopped = sum(abs(e["v_robot"]) < 0.1 for e in ev)
        reversing = sum(e["v_robot"] < -0.1 for e in ev)
        rd_s = f"{len(rd)} ({len({e['episode'] for e in rd})}, {sum(e['steps'] for e in rd)})"
        print(f"{k:12s}{len(ev):8d}{rd_s:>26s}{len(ev) - len(rd):15d}{stopped:18d}{reversing:20d}"
              f"{d['rev_frac'].mean():11.3f}{(d['rev_frac'] > 0).mean():13.3f}{np.nanmean(d['rev_dur']) if np.isfinite(d['rev_dur']).any() else 0:14.2f}")

    print("\nPaired differences A - B (mean [95% CI]); * = CI excludes 0")
    for c in ("collided", "collision_steps", "robot_driven", "reached", "min_clearance", "time_vs_human", "abs_dw"):
        print(f"  {c}")
        for a, b in PAIRS:
            x = data[a][c].astype(float) - data[b][c].astype(float)
            x = x[np.isfinite(x)]
            m, lo, hi = boot(x)
            star = " *" if lo > 0 or hi < 0 else ""
            print(f"    {a:12s} - {b:12s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]{star}   (n={len(x)})")


if __name__ == "__main__":
    main()
