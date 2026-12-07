#!/usr/bin/env python3
"""Step 0 of DRA tuning: why does DRA collide? Classifies every collision event of a close_loop run.

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_dra_step0/classify_collisions.py RUN_DIR [RUN_DIR ...]

A collision event is a run of consecutive collision steps; its onset is log step j (time t_j).
The solve made at log step j-k planned step index k-1 for time t_j, so for k = 1..H we read what
the planner expected at the collision time, 0.2-4.0 s ahead. "Seen" = the plan's collision
probability at t_j above sigma_threshold. Categories (first match):

  passive     robot (nearly) stopped, or moving away from the person it hits: the person walked
              into it; tuning cannot help much
  unforeseen  never seen in any solve of the last H steps: the prediction (mean or covariance)
              missed the person
  late        first seen less than LATE_S before t_j: too late to react (prediction caught it late)
  trapped     first seen in time, but then >= TRAP of the rollouts were already risky at t_j:
              no safe option among the samples
  accepted    seen in time with safe rollouts available: the cost chose the risk
              (risk weight too low against goal progress, or the safe rollouts got little weight)
  active      (vanilla runs, which have no risk values) any collision that is not passive
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

LATE_S = 1.0      # [s] seen later than this before the collision = too late to react
TRAP = 0.95       # fraction of risky rollouts that counts as no way out
V_STOP = 0.1      # [m/s]


def load_episodes(run: Path):
    from scenarios.crowd_nav.utils.episodes import all_scene_episodes
    from scenarios.crowd_nav.utils.main import PROJECT_ROOT
    cfg = json.loads((run / "run.json").read_text())
    eps = all_scene_episodes(cfg["sim_config"], PROJECT_ROOT)
    by_key = {tuple(map(str, e.key)): e for e in eps}
    return cfg, [by_key[tuple(k)] for k in cfg["episodes"]]


def classify_run(run: Path) -> list[dict]:
    from scenarios.crowd_nav.utils.sim import EpisodeSim
    cfg, episodes = load_episodes(run)
    sim_cfg = cfg["sim_config"]
    thr = float(cfg["planner_config"].get("risk", {}).get("sigma_threshold", np.nan))
    dt = float(sim_cfg["common"]["dt"])
    events = []
    for i, ep in enumerate(episodes):
        d = np.load(run / "episodes" / f"{i:03d}.npz")
        coll = d["collision"]
        onsets = np.flatnonzero(coll & ~np.r_[False, coll[:-1]])
        if len(onsets) == 0:
            continue
        sim = EpisodeSim(ep, {**sim_cfg, "predictor": {**sim_cfg["predictor"], "type": "none"}})
        for j in onsets:
            length = int(np.argmax(~coll[j:])) if not coll[j:].all() else len(coll) - j
            # who: the nearest person at the onset; is the robot closing in on them?
            people = sim.people_at(float(d["t"][j]))
            dist = np.linalg.norm(people - d["state"][j, :2], axis=1)
            p = int(np.nanargmin(dist))
            v, yaw = d["u"][j, 0], d["state"][j, 2]
            to_person = people[p] - d["state"][j, :2]
            closing = v * (np.cos(yaw) * to_person[0] + np.sin(yaw) * to_person[1]) / max(np.linalg.norm(to_person), 1e-9)
            if "solve_plan_cp" not in d:                                          # vanilla: no risk values
                cat = "passive" if abs(v) < V_STOP or closing <= 0 else "active"
                events.append({"run": run.name, "episode": i, "onset_t": float(d["t"][j]), "steps": length,
                               "category": cat, "v": float(v), "closing_speed": float(closing),
                               "min_dist": float(d["min_dist"][j:j + length].min()), "lead_s": np.nan,
                               "risky_at_first_sight": np.nan, "cp_last": np.nan, "risky_last": np.nan})
                continue
            H = d["solve_plan_cp"].shape[1]
            ks = [k for k in range(1, H + 1) if j - k >= 0]                        # 1 = last solve before t_j
            cp = np.array([d["solve_plan_cp"][j - k, k - 1] for k in ks])          # P at t_j, as planned k steps before
            risky = np.array([d["solve_risky_frac_step"][j - k, k - 1] for k in ks])
            seen = np.flatnonzero(cp > thr)
            k_first = ks[seen.max()] if len(seen) else 0                           # earliest solve that saw it
            lead_s = k_first * dt
            risky_first = float(risky[seen.max()]) if len(seen) else np.nan
            if abs(v) < V_STOP or closing <= 0:
                cat = "passive"
            elif not len(seen):
                cat = "unforeseen"
            elif lead_s < LATE_S:
                cat = "late"
            elif risky_first >= TRAP:
                cat = "trapped"
            else:
                cat = "accepted"
            events.append({"run": run.name, "episode": i, "onset_t": float(d["t"][j]), "steps": length,
                           "category": cat, "v": float(v), "closing_speed": float(closing),
                           "min_dist": float(d["min_dist"][j:j + length].min()),
                           "lead_s": lead_s, "risky_at_first_sight": risky_first,
                           "cp_last": float(cp[0]) if len(cp) else np.nan,
                           "risky_last": float(risky[0]) if len(risky) else np.nan})
    return events


def main():
    from scenarios.crowd_nav.config.config_loader import load_config
    from scenarios.crowd_nav.config.jax_setup import configure_jax
    from scenarios.crowd_nav.utils.config import SIM_CONFIG
    configure_jax(load_config(SIM_CONFIG)["jax"])        # the sim's robot model needs float64 JAX
    runs = [Path(a) for a in sys.argv[1:]]
    for run in runs:
        ev = classify_run(run)
        n_ep = len(json.loads((run / "run.json").read_text())["episodes"])
        rows = list(csv.DictReader(open(run / "summary.csv")))
        n_coll_ep = sum(int(r["collision_steps"]) > 0 for r in rows)
        steps = Counter()
        for e in ev:
            steps[e["category"]] += e["steps"]
        cnt = Counter(e["category"] for e in ev)
        print(f"\n{run.name}: {n_ep} episodes, {n_coll_ep} with a collision, {len(ev)} collision events, "
              f"{sum(steps.values())} collision steps")
        print(f"  {'category':11s} {'events':>7s} {'steps':>6s}  {'mean v':>6s} {'lead s':>6s} {'risky@1st':>9s}")
        for c in ("passive", "unforeseen", "late", "trapped", "accepted", "active"):
            sel = [e for e in ev if e["category"] == c]
            if sel:
                print(f"  {c:11s} {cnt[c]:7d} {steps[c]:6d}  {np.mean([e['v'] for e in sel]):6.2f}"
                      f" {np.mean([e['lead_s'] for e in sel]):6.1f} {np.mean([e['risky_at_first_sight'] for e in sel]):9.2f}")
            elif c != "active":
                print(f"  {c:11s} {0:7d} {0:6d}")
        out = run / "collision_events.csv"
        if ev:
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ev[0]))
                w.writeheader()
                w.writerows(ev)
            print(f"  events -> {out}")


if __name__ == "__main__":
    main()
