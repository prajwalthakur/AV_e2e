#!/usr/bin/env python3
"""Compare close_loop runs on the same episodes (paired bootstrap).

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_dra_stepA/compare.py

Runs: every run folder in this directory plus Step 1's dra_thr0.2 (hard 50) and vanilla_base.
Each run is compared with both (paired, same episodes and noise).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEP1 = HERE.parent / "2026-12-07_dra_step1"
DT = 0.2


def load(run: Path) -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(open(run / "summary.csv")))
    m = {
        "reached": [r["reached"] == "True" for r in rows],
        "collided": [int(r["collision_steps"]) > 0 for r in rows],
        "collision_steps": [int(r["collision_steps"]) for r in rows],
        "min_clearance": [float(r["min_clearance"]) for r in rows],
        "time_vs_human": [float(r["time_vs_human"]) if r["time_vs_human"] else np.nan for r in rows],
        "path_length": [float(r["path_length"]) for r in rows],
        "solve_ms": [float(r["solve_ms_mean"]) for r in rows],
    }
    dw, all_risky = [], []
    for i in range(len(rows)):
        d = np.load(run / "episodes" / f"{i:03d}.npz")
        dw.append(np.mean(np.abs(np.diff(d["u"][1:, 1]))) / DT if len(d["u"]) > 2 else np.nan)
        all_risky.append(np.mean(d["solve_risky_frac"] >= 0.999) if "solve_risky_frac" in d else np.nan)
    m["abs_dw"], m["all_risky"] = dw, all_risky
    m["keys"] = [(r["recording"], r["ped_id"], r["f0"]) for r in rows]
    return {k: np.asarray(v) for k, v in m.items()}


def boot(x, n=5000, seed=0):
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    b = x[idx].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def main():
    runs = {"vanilla_base": STEP1 / "vanilla_base", "dra_thr0.2_hard50": STEP1 / "dra_thr0.2"} | {p.name: p for p in sorted(HERE.iterdir()) if (p / "summary.csv").exists()}
    data = {k: load(v) for k, v in runs.items()}
    keys = data["vanilla_base"]["keys"]
    for k, d in data.items():
        assert (d["keys"] == keys).all(), f"{k}: different episodes"
    cols = ["reached", "collided", "collision_steps", "min_clearance", "time_vs_human", "abs_dw", "all_risky", "solve_ms"]
    print(f"{len(keys)} episodes; min_clearance = median, others = mean; all_risky = share of solves where every rollout is risky\n")
    print(f"{'run':22s}" + "".join(f"{c:>16s}" for c in cols))
    for k, d in data.items():
        vals = [np.nanmedian(d[c]) if c == "min_clearance" else np.nanmean(d[c]) for c in cols]
        print(f"{k:22s}" + "".join(f"{v:16.3f}" for v in vals))
    for ref in ("dra_thr0.2_hard50", "vanilla_base"):
        if ref not in data:
            continue
        print(f"\nPaired differences vs {ref} (mean [95% CI]); * = CI excludes 0")
        for c in ("collided", "collision_steps", "reached", "min_clearance", "time_vs_human", "abs_dw"):
            print(f"  {c}")
            for k, d in data.items():
                if k == ref:
                    continue
                m, lo, hi = boot(d[c].astype(float) - data[ref][c].astype(float))
                star = " *" if lo > 0 or hi < 0 else ""
                print(f"    {k:22s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]{star}")


if __name__ == "__main__":
    main()
