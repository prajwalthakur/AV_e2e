#!/usr/bin/env python3
"""Compare close_loop runs on the same episodes (paired bootstrap).

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_dra_stepC/compare.py

Runs: every run folder here plus vanilla_base (Step 1) and dra_g0.8_soft100 (Step B, seed 0).
Seed-1 runs are compared with vanilla_base_seed1; the others with vanilla_base and with
dra_g0.8_soft100 (paired, same episodes).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STEP1 = HERE.parent / "2026-12-07_dra_step1"
STEPB = HERE.parent / "2026-12-07_dra_stepB"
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
    runs = {"vanilla_base": STEP1 / "vanilla_base", "dra_g0.8_soft100": STEPB / "dra_g0.8_soft100"} | \
        {p.name: p for p in sorted(HERE.iterdir()) if (p / "summary.csv").exists()}
    data = {k: load(v) for k, v in runs.items()}
    keys = data["vanilla_base"]["keys"]
    for k, d in data.items():
        assert (d["keys"] == keys).all(), f"{k}: different episodes"
    cols = ["reached", "collided", "collision_steps", "min_clearance", "time_vs_human", "abs_dw", "all_risky", "solve_ms"]
    print(f"{len(keys)} episodes; min_clearance = median, others = mean; all_risky = share of solves where every rollout is risky\n")
    print(f"{'run':26s}" + "".join(f"{c:>16s}" for c in cols))
    for k, d in data.items():
        vals = [np.nanmedian(d[c]) if c == "min_clearance" else np.nanmean(d[c]) for c in cols]
        print(f"{k:26s}" + "".join(f"{v:16.3f}" for v in vals))
    pairs = []
    for k in data:
        if k.endswith("_seed1") and k != "vanilla_base_seed1" and "vanilla_base_seed1" in data:
            pairs.append((k, "vanilla_base_seed1"))
        elif not k.endswith("_seed1") and k != "vanilla_base":
            pairs.append((k, "vanilla_base"))
    pairs += [(k, "dra_g0.8_soft100") for k in data if k.startswith("dra_") and k != "dra_g0.8_soft100"]
    if "vanilla_base_seed1" in data:
        pairs.append(("vanilla_base_seed1", "vanilla_base"))
    print("\nPaired differences A - B (mean [95% CI]); * = CI excludes 0")
    for c in ("collided", "collision_steps", "reached", "min_clearance", "time_vs_human", "abs_dw"):
        print(f"  {c}")
        for a, b in pairs:
            m, lo, hi = boot(data[a][c].astype(float) - data[b][c].astype(float))
            star = " *" if lo > 0 or hi < 0 else ""
            print(f"    {a:24s} - {b:20s} {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]{star}")


if __name__ == "__main__":
    main()
