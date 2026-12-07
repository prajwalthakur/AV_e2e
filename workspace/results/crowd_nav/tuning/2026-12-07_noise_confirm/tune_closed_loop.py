"""Closed-loop tuning runs (scratch; close_loop.py is still to be written).

One planner config per process. Every episode: reset the planner, key from the episode key
(same noise for every setting -> paired comparison), Trajectron++ predictions, nearest
num_obs people within MAX_DIST of the robot (by their first predicted step) with a mask.

    PYTHONPATH=. python tune_closed_loop.py --planner dra --window 5 --out results/...
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from scenarios.crowd_nav.config.config_loader import load_config
from scenarios.crowd_nav.config.jax_setup import configure_jax
from scenarios.crowd_nav.utils.config import CONFIG_DIR, MPPI_CONFIG, SIM_CONFIG

MAX_DIST = 8.0
PLANNER_CONFIGS = {"dra": MPPI_CONFIG, "vanilla": CONFIG_DIR / "vanilla_mppi_config.yaml"}


def pack(sim, pred, n_max, H):
    mean = np.zeros((n_max, H, 2)); cov = np.tile(np.eye(2), (n_max, H, 1, 1)); mask = np.zeros((n_max, H), bool)
    if pred is None or len(pred.idx) == 0:
        return mean, cov, mask, 0, 0
    d = np.linalg.norm(pred.mean[:, 0] - sim.robot, axis=1)
    near = np.flatnonzero(d <= MAX_DIST)
    order = near[np.argsort(d[near])]
    keep = order[:n_max]
    n = len(keep)
    mean[:n], cov[:n], mask[:n] = pred.mean[keep], pred.cov[keep], True
    return mean, cov, mask, n, len(order) - n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=list(PLANNER_CONFIGS), required=True)
    ap.add_argument("--window", type=int, required=True, help="SG window; 0 = filter off")
    ap.add_argument("--constraint-weight", type=float, default=None)
    ap.add_argument("--clamp-raw", type=int, choices=[0, 1], default=None)
    ap.add_argument("--std-v", type=float, default=None)
    ap.add_argument("--std-w", type=float, default=None)
    ap.add_argument("--num-obs", type=int, default=None, help="default: config (48)")
    ap.add_argument("--stride", type=int, default=1, help="use every stride-th episode")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sim_cfg = load_config(SIM_CONFIG)
    configure_jax(sim_cfg["jax"])
    import jax
    from scenarios.crowd_nav.utils.episodes import all_scene_episodes
    from scenarios.crowd_nav.utils.main import PROJECT_ROOT, load_tpp
    from scenarios.crowd_nav.utils.sim import EpisodeSim, Plan

    sim_cfg["predictor"]["type"] = "tpp"
    tpp = load_tpp(sim_cfg)
    episodes = all_scene_episodes(sim_cfg, PROJECT_ROOT)[::args.stride][:args.max_episodes]

    pcfg = load_config(PLANNER_CONFIGS[args.planner])
    if args.window == 0:
        pcfg["smoother"]["enabled"] = False
    else:
        pcfg["smoother"]["window_size"] = args.window
    if args.constraint_weight is not None:
        pcfg["critics"]["ConstraintCritic"]["cost_weight"] = args.constraint_weight
    if args.clamp_raw is not None:
        pcfg["mppi"]["clamp_raw_controls"] = bool(args.clamp_raw)
    if args.num_obs is not None:
        pcfg["obstacle"]["num_obs"] = args.num_obs
    if args.std_v is not None:
        pcfg["sampling"]["std"]["v"] = args.std_v
    if args.std_w is not None:
        pcfg["sampling"]["std"]["w"] = args.std_w
    if args.planner == "dra":
        from scenarios.crowd_nav.mppi_planner.mppi_planner.dyn_risk_mppi.dyn_risk_mppi_class import MPPI
    else:
        from scenarios.crowd_nav.mppi_planner.mppi_planner.vanilla_mppi.mppi_class import MPPI
    planner = MPPI(pcfg, jax.random.PRNGKey(args.seed))
    H, N, T0 = planner.horizon_length, planner.num_obs, float(pcfg["sampling"]["temperature"])

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    t_start = time.time()
    for i, ep in enumerate(episodes):
        ep_seed = zlib.crc32(json.dumps(list(ep.key), default=str).encode()) + args.seed
        planner.key = jax.random.PRNGKey(ep_seed)
        planner.temperature = T0
        planner._init_mppi()
        sim = EpisodeSim(ep, sim_cfg, tpp)
        goal = np.array([*ep.goal, 0.0])
        steps = []
        while not sim.done:
            pred = sim.predict()
            mean, cov, mask, n_in, n_drop = pack(sim, pred, N, H)
            t0 = time.perf_counter()
            u0, X, _ = planner.compute_control(sim.state.copy(), sim.u.copy(), goal, mean, cov, mask)
            solve_s = time.perf_counter() - t0
            u_cmd = np.asarray(planner.u_seqs)
            sim.step(Plan(np.vstack([sim.robot[None], X[:, :2]]), u_cmd))
            inf = planner.info
            steps.append({
                "u_asked": u_cmd[0].tolist(), "u_applied": sim.u.tolist(), "solve_s": solve_s,
                "n_in": n_in, "n_dropped": n_drop,
                "viol_frac": float(inf["rollout_violation_frac"]), "viol_weight": float(inf["rollout_violation_weight"]),
                "weighted_violation": inf["weighted_violation"].tolist(),
                "avg_excess": inf["avg_excess"].tolist(), "smoother_change": inf["smoother_change"].tolist(),
                "clamp_change": inf["clamp_change"].tolist(), "clamp_change_0": inf["clamp_change_0"].tolist(),
                "eta": float(inf["eta"]),
                "plan_cp_max": float(inf["plan_cp"].max()) if "plan_cp" in inf else None,
                "plan_cp_0": float(inf["plan_cp"][0]) if "plan_cp" in inf else None,
                "plan_clear_min": float(inf["plan_clearance"].min()),
            })
        s = sim.summary()
        s["key"] = list(map(str, ep.key))
        s["path_length"] = float(np.sum(np.linalg.norm(np.diff(np.asarray(sim.trace), axis=0), axis=1)))
        s["steps"] = steps
        records.append(s)
        if (i + 1) % 10 == 0 or i + 1 == len(episodes):
            el = time.time() - t_start
            print(f"{args.planner} w={args.window}: {i+1}/{len(episodes)} episodes, {el/60:.1f} min", flush=True)
            out.write_text(json.dumps({"args": vars(args), "episodes": records}))
    out.write_text(json.dumps({"args": vars(args), "episodes": records}))


if __name__ == "__main__":
    main()
