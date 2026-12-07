#!/usr/bin/env python3
"""Closed-loop runs: an MPPI planner (vanilla | dra) drives the robot through ETH/UCY episodes.

    python -m scenarios.crowd_nav.utils.close_loop --planner dra
    python -m scenarios.crowd_nav.utils.close_loop --planner vanilla --predictor cv --episodes 0:20
    python -m scenarios.crowd_nav.utils.close_loop --planner dra --set sampling.std.v=0.2 --tag sv02
    python -m scenarios.crowd_nav.utils.close_loop --planner dra --set "robot.control_limit=[[-0.3, 1.2], [-1.5, 1.5]]"
        (robot.* overrides go to the sim and the planner: they share one robot)

Writes results/crowd_nav/runs/<date>_<scene>_<planner>_<predictor>[_<tag>]/:
    run.json          settings (both configs after overrides), episode keys, timings
    summary.csv       one row per episode (sim.summary() + solve-time and packing stats)
    episodes/NNN.npz  per-step log: sim state/u/min_dist/collision [S+1], planner info [S]
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

from .config import SIM_CONFIG, load_config
from .main import PROJECT_ROOT, load_tpp

RUNS_DIR = PROJECT_ROOT / "results" / "crowd_nav" / "runs"


def episode_seed(ep) -> int:
    """Stable per-episode seed: same noise for an episode in every run (paired comparisons).
    (Python's hash() of a str changes between processes, crc32 does not.)"""
    return zlib.crc32(json.dumps(list(ep.key), default=str).encode())


def apply_overrides(cfg: dict, items: list[str]) -> None:
    """--set a.b.c=value; value parsed as YAML (0.2 -> float, true -> bool). Keys must exist."""
    for item in items:
        path, _, value = item.partition("=")
        *head, last = path.split(".")
        d = cfg
        for k in head:
            d = d[k]
        if last not in d:
            raise KeyError(f"--set {path}: not in the planner config")
        d[last] = yaml.safe_load(value)


def parse_slice(s: str | None) -> slice:
    if s is None:
        return slice(None)
    parts = [int(p) if p else None for p in s.split(":")]
    return slice(*parts) if len(parts) > 1 else slice(parts[0], parts[0] + 1)


def run_episode(bridge, sim, save_plans: bool) -> tuple[list[dict], list[np.ndarray]]:
    solves, plans = [], []
    while not sim.done:
        plan, info = bridge.plan(sim, sim.predict())
        sim.step(plan)
        info["u_cmd"] = plan.controls[0].copy()
        solves.append(info)
        if save_plans:
            plans.append(plan.optimal)
    return solves, plans


def save_npz(path: Path, sim, solves: list[dict], plans: list[np.ndarray]) -> None:
    log = sim.log
    arrays = {
        "t": np.array([s.t for s in log]),
        "state": np.array([s.state for s in log]),
        "u": np.array([s.u for s in log]),                 # applied in the step that led here
        "min_dist": np.array([s.min_dist for s in log]),
        "collision": np.array([s.collision for s in log]),
        "trace": np.asarray(sim.trace),
    }
    for k in (solves[0] if solves else {}):
        if k != "idx":                                     # varies in length; n_in is kept
            name = k if k.startswith("solve") else f"solve_{k}"      # solve_s stays solve_s
            arrays[name] = np.asarray([s[k] for s in solves])
    if plans:
        arrays["plan_xy"] = np.stack(plans)                # [S, H+1, 2]
    np.savez_compressed(path, **arrays)


def summary_row(i: int, ep, seed: int, sim, solves: list[dict]) -> dict:
    s = sim.summary()
    solve = np.array([x["solve_s"] for x in solves]) if solves else np.zeros(1)
    dropped = np.array([x["n_dropped"] for x in solves]) if solves else np.zeros(1)
    row = {"episode": i, "recording": ep.key[0], "ped_id": ep.key[1], "f0": ep.key[2], "seed": seed,
           **s, "steps": len(solves),
           "path_length": float(np.linalg.norm(np.diff(np.asarray(sim.trace), axis=0), axis=1).sum()),
           "solve_ms_mean": 1e3 * solve.mean(), "solve_ms_max": 1e3 * solve.max(),
           "n_dropped_max": int(dropped.max()), "frac_steps_dropped": float((dropped > 0).mean())}
    if solves and "plan_cp" in solves[0]:
        row["plan_cp_max"] = float(np.max([x["plan_cp"] for x in solves]))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--planner", choices=("dra", "vanilla"), required=True)
    ap.add_argument("--predictor", choices=("tpp", "cv", "none"), default="tpp")
    ap.add_argument("--sim-config", type=Path, default=SIM_CONFIG)
    ap.add_argument("--episodes", default=None, help="slice of the scene's episodes, e.g. 0:20 or ::5 or 7")
    ap.add_argument("--seed", type=int, default=0, help="added to every episode's seed")
    ap.add_argument("--max-dist", type=float, default=8.0, help="people farther than this are not packed [m]")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="planner config override, repeatable (e.g. sampling.std.v=0.2); "
                         "robot.* also changes the simulated robot")
    ap.add_argument("--save-plans", action="store_true", help="store the optimal path of every step")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", type=Path, default=None, help="run folder (default: runs/<date>_...)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    sim_cfg = copy.deepcopy(load_config(args.sim_config))
    from ..config.jax_setup import configure_jax
    configure_jax(sim_cfg["jax"])                          # before anything imports JAX
    from .episodes import all_scene_episodes
    from .mppi_bridge import PLANNERS, MppiBridge
    from .sim import EpisodeSim

    sim_cfg["predictor"]["type"] = args.predictor
    sim_cfg["controller"]["type"] = "mppi"
    tpp = load_tpp(sim_cfg)
    episodes = all_scene_episodes(sim_cfg, PROJECT_ROOT)[parse_slice(args.episodes)]
    if not episodes:
        raise SystemExit("no episodes selected")

    pcfg = copy.deepcopy(load_config(PLANNERS[args.planner][0]))
    apply_overrides(pcfg, args.set)
    apply_overrides(sim_cfg, [s for s in args.set if s.startswith("robot.")])   # one robot for both
    if pcfg["robot"] != sim_cfg["robot"]:
        raise SystemExit("planner and sim robot configs differ")
    bridge = MppiBridge(args.planner, args.seed, args.max_dist, cfg=pcfg)
    # The sim and the planner must agree on time step and horizon (both read common_params.yaml).
    if (bridge.dt, bridge.H) != (float(sim_cfg["common"]["dt"]), int(sim_cfg["common"]["horizon"])):
        raise SystemExit(f"planner dt/H {bridge.dt}/{bridge.H} != sim {sim_cfg['common']}")

    name = f"{datetime.date.today()}_{sim_cfg['data']['scene']}_{args.planner}_{args.predictor}"
    out = args.out or RUNS_DIR / (name + (f"_{args.tag}" if args.tag else ""))
    if (out / "run.json").exists() and not args.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite or --tag)")
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    # Warm-up: one solve compiles everything, so solve times below exclude compilation.
    sim = EpisodeSim(episodes[0], sim_cfg, tpp)
    t0 = time.perf_counter()
    bridge.plan(sim, sim.predict())
    compile_s = time.perf_counter() - t0
    print(f"{args.planner}/{args.predictor}: {len(episodes)} episodes, first solve {compile_s:.1f} s -> {out}")

    run = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "started": datetime.datetime.now().isoformat(timespec="seconds"),
           "compile_s": compile_s, "episodes": [list(map(str, ep.key)) for ep in episodes],
           "sim_config": sim_cfg, "planner_config": pcfg}
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))

    rows, t_start = [], time.time()
    for i, ep in enumerate(episodes):
        seed = episode_seed(ep)
        bridge.reset(seed)                                 # key = PRNGKey(args.seed + seed)
        sim = EpisodeSim(ep, sim_cfg, tpp)
        solves, plans = run_episode(bridge, sim, args.save_plans)
        save_npz(out / "episodes" / f"{i:03d}.npz", sim, solves, plans)
        rows.append(summary_row(i, ep, seed, sim, solves))
        r = rows[-1]
        print(f"[{i + 1}/{len(episodes)}] {r['end_reason']:8s} t={r['t']:5.1f}s coll_steps={r['collision_steps']}"
              f" clearance={r['min_clearance']:+.2f} solve={r['solve_ms_mean']:.0f}ms", flush=True)

    fields = list(dict.fromkeys(k for r in rows for k in r))   # plan_cp_max only for dra
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    reached = np.mean([r["reached"] for r in rows])
    collided = np.mean([r["collision_steps"] > 0 for r in rows])
    run.update(finished=datetime.datetime.now().isoformat(timespec="seconds"),
               wall_min=(time.time() - t_start) / 60,
               totals={"reached": reached, "collided": collided,
                       "collision_steps_mean": float(np.mean([r["collision_steps"] for r in rows])),
                       "solve_ms_mean": float(np.mean([r["solve_ms_mean"] for r in rows]))})
    (out / "run.json").write_text(json.dumps(run, indent=1, default=str))
    print(f"reached {reached:.0%}  collided {collided:.0%}  ({run['wall_min']:.1f} min)")


if __name__ == "__main__":
    main()
