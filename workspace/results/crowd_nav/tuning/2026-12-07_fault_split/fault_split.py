#!/usr/bin/env python3
"""Who closed the gap? Re-splits every collision event of saved close_loop runs by closing speed.

    PYTHONPATH=. python results/crowd_nav/tuning/2026-12-07_fault_split/fault_split.py

For each collision event (run of consecutive collision steps; onset = first step, time t) with the
person nearest to the robot at the onset, along the line between them:
  robot closing speed   v_r = robot velocity . unit(robot -> person)      (robot: v (cos yaw, sin yaw))
  person closing speed  v_p = person velocity . unit(person -> robot)     (person: displacement over the
                                                                           last 0.4 s, one annotation step)
  robot-driven   v_r > 0 and v_r > v_p  (the robot moved toward the person and closed the gap faster
                 than the person did)
  person-driven  otherwise
The old rule ("not passive") counted every event with v_r > 0 and |v| >= 0.1 against the robot.
No simulation is re-run: positions come from the episode recordings, robot states from the npz logs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = HERE.parent
RUNS = {
    "vanilla_seed0": T / "2026-12-07_dra_step1" / "vanilla_base",
    "vanilla_seed1": T / "2026-12-07_dra_stepC" / "vanilla_base_seed1",
    "dra_seed0": T / "2026-12-07_dra_stepC" / "dra_g0.8_soft100_temp1",       # tuned DRA defaults
    "dra_seed1": T / "2026-12-07_dra_combine" / "dra_union_seed1",
    "dra_paper_like": T / "2026-12-07_dra_step0" / "dra_sv0.2_sw0.5",          # before tuning (thr 0.05, soft 1)
}
PAIRS = [("dra_seed0", "vanilla_seed0"), ("dra_seed1", "vanilla_seed1")]
LOOKBACK = 0.4    # [s] person velocity from the displacement over this interval
V_STOP = 0.1      # [m/s] old rule


def events(run: Path):
    from scenarios.crowd_nav.utils.episodes import all_scene_episodes
    from scenarios.crowd_nav.utils.main import PROJECT_ROOT
    from scenarios.crowd_nav.utils.sim import EpisodeSim
    cfg = json.loads((run / "run.json").read_text())
    sc = cfg["sim_config"]
    by_key = {tuple(map(str, e.key)): e for e in all_scene_episodes(sc, PROJECT_ROOT)}
    eps = [by_key[tuple(k)] for k in cfg["episodes"]]
    out = []
    for i, ep in enumerate(eps):
        d = np.load(run / "episodes" / f"{i:03d}.npz")
        coll = d["collision"]
        onsets = np.flatnonzero(coll & ~np.r_[False, coll[:-1]])
        if not len(onsets):
            continue
        sim = EpisodeSim(ep, {**sc, "predictor": {**sc["predictor"], "type": "none"}})
        for j in onsets:
            length = int(np.argmax(~coll[j:])) if not coll[j:].all() else len(coll) - j
            t = float(d["t"][j])
            xy, yaw, v = d["state"][j, :2], d["state"][j, 2], float(d["u"][j, 0])
            now = sim.people_at(t)
            p = int(np.nanargmin(np.linalg.norm(now - xy, axis=1)))
            before = sim.people_at(max(t - LOOKBACK, 0.0))[p]
            if np.isnan(before[0]):                                   # just appeared: shorter interval
                before = sim.people_at(max(t - 0.2, 0.0))[p]
            dt_p = LOOKBACK if not np.isnan(before[0]) else np.nan
            v_person = (now[p] - before) / dt_p if np.isfinite(dt_p) else np.zeros(2)
            u = (now[p] - xy) / max(np.linalg.norm(now[p] - xy), 1e-9)   # robot -> person
            v_r = v * (np.cos(yaw) * u[0] + np.sin(yaw) * u[1])
            v_p = float(v_person @ -u)
            out.append({"episode": i, "onset_t": t, "steps": length, "v_robot": v, "v_r": v_r, "v_p": v_p,
                        "person_speed": float(np.linalg.norm(v_person)),
                        "old_rule_robot": bool(abs(v) >= V_STOP and v_r > 0),
                        "robot_driven": bool(v_r > 0 and v_r > v_p)})
    return out, len(eps)


def boot(x, n=5000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    b = x[idx].mean(1)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def main():
    from scenarios.crowd_nav.config.config_loader import load_config
    from scenarios.crowd_nav.config.jax_setup import configure_jax
    from scenarios.crowd_nav.utils.config import SIM_CONFIG
    configure_jax(load_config(SIM_CONFIG)["jax"])
    per_ep = {}
    print(f"{'run':16s} {'events':>6s} | {'old rule: robot':>16s} | {'robot-driven: events (ep, steps)':>34s} | "
          f"{'person-driven':>13s} | {'median v_r / v_p (robot-driven)':>32s}")
    for name, run in RUNS.items():
        ev, n_ep = events(run)
        with open(HERE / f"{name}_events.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ev[0]))
            w.writeheader()
            w.writerows(ev)
        rd = [e for e in ev if e["robot_driven"]]
        old = sum(e["old_rule_robot"] for e in ev)
        med = (f"{np.median([e['v_r'] for e in rd]):.2f} / {np.median([e['v_p'] for e in rd]):.2f}" if rd else "-")
        print(f"{name:16s} {len(ev):6d} | {old:16d} | "
              f"{f'{len(rd)} ({len({e[chr(101)+'pisode'] for e in rd})}, {sum(e['steps'] for e in rd)})':>34s} | "
              f"{len(ev) - len(rd):13d} | {med:>32s}")
        cnt = np.zeros(n_ep)
        for e in rd:
            cnt[e["episode"]] += 1
        per_ep[name] = cnt
    print("\nRobot-driven events per episode, paired difference DRA - vanilla (same seed), mean [95% CI]:")
    for a, b in PAIRS:
        m, lo, hi = boot(per_ep[a] - per_ep[b])
        m2, lo2, hi2 = boot((per_ep[a] > 0).astype(float) - (per_ep[b] > 0).astype(float))
        print(f"  {a} - {b}: events {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   episodes with one {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]")


if __name__ == "__main__":
    main()
