"""Summary of the sweep (run_all.sh). Same 39 episodes and noise in every setting -> paired.

    python results/crowd_nav/tuning/2026-12-07_filter_constraints/analyze.py
"""
import json
import sys
from pathlib import Path

import numpy as np

DIR = Path(__file__).parent
DT = 0.2
A_LIM = np.array([1.0, 3.2])      # robot_config.yaml max |acceleration| (v, w)


def episode_metrics(e):
    st = e["steps"]
    u = np.array([[0.0, 0.0]] + [s["u_applied"] for s in st])          # starts at rest
    du = np.diff(u, axis=0) / DT
    w = u[1:, 1]
    sign_flips = np.sum(np.abs(np.diff(np.sign(w[np.abs(w) > 0.05])))) / 2 if len(w) > 1 else 0
    f = lambda k: np.mean([s[k] for s in st], axis=0)
    m = {
        "reached": float(e["reached"]),
        "collided": float(e["collision_steps"] > 0),
        "collision_steps": e["collision_steps"],
        "min_clearance": e["min_clearance"],
        "time_vs_human": e["time_vs_human"] if e["reached"] else np.nan,
        "mean_v": float(np.mean(u[1:, 0])),
        "abs_dv": float(np.mean(np.abs(du[:, 0]))),          # m/s^2
        "abs_dw": float(np.mean(np.abs(du[:, 1]))),          # rad/s^2
        "w_flips_per_s": float(sign_flips / (len(st) * DT)),
        "at_acc_limit": float(np.mean(np.any(np.abs(du) >= A_LIM - 1e-6, axis=1))),
        "viol_frac": f("viol_frac"),
        "viol_weight": f("viol_weight"),
        "wviol_v": f("weighted_violation")[0], "wviol_w": f("weighted_violation")[1],
        "avg_excess_v": f("avg_excess")[0], "avg_excess_w": f("avg_excess")[1],
        "smooth_chg_v": f("smoother_change")[0], "smooth_chg_w": f("smoother_change")[1],
        "clamp0_v": f("clamp_change_0")[0], "clamp0_w": f("clamp_change_0")[1],
        "clamp_v": f("clamp_change")[0], "clamp_w": f("clamp_change")[1],
        "solve_ms": 1e3 * float(np.median([s["solve_s"] for s in st[1:]])),
    }
    if st[0].get("plan_cp_max") is not None:
        m["plan_cp_max"] = f("plan_cp_max")
    return m


def load():
    runs = {}
    for p in sorted(DIR.glob("*.json")):
        d = json.loads(p.read_text())
        runs[p.stem] = {tuple(e["key"]): episode_metrics(e) for e in d["episodes"]}
    return runs


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


COLS = ["reached", "collided", "collision_steps", "min_clearance", "time_vs_human", "mean_v",
        "abs_dv", "abs_dw", "w_flips_per_s", "at_acc_limit",
        "viol_frac", "viol_weight", "wviol_v", "wviol_w", "avg_excess_v", "avg_excess_w",
        "smooth_chg_v", "smooth_chg_w", "clamp0_v", "clamp0_w", "plan_cp_max", "solve_ms"]


def main():
    runs = load()
    common = set.intersection(*(set(r) for r in runs.values()))
    print(f"{len(runs)} settings, {len(common)} episodes in common\n")
    names = sorted(runs)
    w = max(len(n) for n in names)
    for block in (COLS[:10], COLS[10:]):
        print(f"{'setting':<{w}} " + " ".join(f"{c:>13}" for c in block))
        for n in names:
            vals = []
            for c in block:
                x = [runs[n][k].get(c, np.nan) for k in common]
                vals.append(np.nanmedian(x) if c == "min_clearance" else np.nanmean(x))
            print(f"{n:<{w}} " + " ".join(f"{v:>13.3f}" for v in vals))
        print()
    pairs = [(a, b) for a, b in [
        ("dra_w7_cr0_cw4", "dra_w5_cr0_cw4"), ("dra_w5_cr0_cw4", "dra_w0_cr0_cw4"),
        ("dra_w7_cr1_cw4", "dra_w5_cr1_cw4"), ("dra_w5_cr1_cw4", "dra_w0_cr1_cw4"),
        ("dra_w5_cr1_cw4", "dra_w5_cr0_cw4"),
        ("dra_w5_cr0_cw20", "dra_w5_cr0_cw4"), ("dra_w5_cr0_cw100", "dra_w5_cr0_cw4"),
        ("vanilla_w7_cr0_cw4", "vanilla_w5_cr0_cw4"), ("vanilla_w5_cr0_cw4", "vanilla_w0_cr0_cw4"),
        ("vanilla_w5_cr1_cw4", "vanilla_w5_cr0_cw4")] if a in runs and b in runs]
    print("Paired differences (A - B), mean [95% bootstrap CI] over common episodes")
    for c in ["collided", "collision_steps", "reached", "time_vs_human", "abs_dv", "abs_dw",
              "w_flips_per_s", "at_acc_limit", "clamp0_v", "clamp0_w", "viol_weight"]:
        print(f"\n  {c}")
        for a, b in pairs:
            d = [runs[a][k][c] - runs[b][k][c] for k in common]
            m, lo, hi = boot_ci(d)
            print(f"    {a:<{w}} - {b:<{w}}  {m:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")


if __name__ == "__main__":
    sys.exit(main())
