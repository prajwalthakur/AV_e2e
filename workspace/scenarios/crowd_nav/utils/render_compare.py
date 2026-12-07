#!/usr/bin/env python3
"""Side-by-side mp4 of one episode: vanilla MPPI (left) vs DRA-MPPI (right), same people, same predictions.

    python -m scenarios.crowd_nav.utils.render_compare --episode 2
    python -m scenarios.crowd_nav.utils.render_compare --episode 43 --fps 10 --out results/crowd_nav/demo/ep43.mp4

Both planners use their config files as they are (plus --set overrides, applied to both) and the
per-episode seed of close_loop.py, so with --seed 0 the outcome matches a close_loop run with the
same settings. When one robot finishes, its panel holds the last frame until the other is done.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np

from .close_loop import apply_overrides, episode_seed
from .config import SIM_CONFIG, load_config
from .main import PROJECT_ROOT, load_tpp

LABELS = {"vanilla": "Vanilla MPPI (predicted means)", "dra": "DRA-MPPI (means + covariances)"}
DEMO = {  # title, subtitle, colour (as in docs/architecture/crowd_nav_pipeline.png)
    "vanilla": ("Vanilla MPPI", "avoids where people are predicted to be (means only)", "#eb6834"),
    "dra": ("DRA-MPPI (risk-aware)", "also weighs how uncertain each prediction is", "#2a78d6"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episode", type=int, required=True, help="index into the scene's episodes (as in close_loop)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override for both planners")
    ap.add_argument("--fps", type=float, default=5.0, help="5 = real time (dt 0.2 s)")
    ap.add_argument("--rollouts", type=int, default=60, help="rollouts drawn per step (0 = none)")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--plan-radius", action="store_true", help="draw the dashed planning radii (off: less clutter)")
    ap.add_argument("--pred-ellipses", action="store_true", help="draw prediction covariance ellipses (off: less clutter)")
    ap.add_argument("--human-path", action="store_true", help="draw the replaced pedestrian's recorded path")
    ap.add_argument("--style", choices=("demo", "debug"), default="demo",
                    help="demo: clean presentation view (demo_viz.py); debug: the interactive viewer's view")
    ap.add_argument("--snapshots", default="", help="also save PNG frames at these times [s], e.g. 4,8,12")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    sim_cfg = copy.deepcopy(load_config(SIM_CONFIG))
    from ..config.jax_setup import configure_jax
    configure_jax(sim_cfg["jax"])
    import imageio_ffmpeg
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    from .episodes import all_scene_episodes
    from .mppi_bridge import PLANNERS, MppiBridge
    from .sim import EpisodeSim, Plan
    from .demo_viz import DemoPanel, legend_handles
    from .viz import CrowdNavViz

    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    sim_cfg["predictor"]["type"] = "tpp"
    sim_cfg["controller"]["type"] = "mppi"
    sim_cfg["viz"]["show_plan_radius"] = args.plan_radius
    sim_cfg["viz"]["show_pred_ellipses"] = args.pred_ellipses
    sim_cfg["viz"]["show_human_path"] = args.human_path
    apply_overrides(sim_cfg, [s for s in args.set if s.startswith("robot.")])
    tpp = load_tpp(sim_cfg)
    episodes = all_scene_episodes(sim_cfg, PROJECT_ROOT)
    ep = episodes[args.episode]
    out = args.out or PROJECT_ROOT / "results" / "crowd_nav" / "demo" / f"{sim_cfg['data']['scene']}_ep{args.episode:03d}_vanilla_vs_dra.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    demo = args.style == "demo"
    fig, axes = plt.subplots(1, 2, figsize=(16, 9) if demo else (16, 8.4))
    agents = []
    for planner, ax in zip(("vanilla", "dra"), axes):
        pcfg = copy.deepcopy(load_config(PLANNERS[planner][0]))
        apply_overrides(pcfg, args.set)
        bridge = MppiBridge(planner, args.seed, cfg=pcfg)
        bridge.reset(episode_seed(ep))
        sim = EpisodeSim(ep, sim_cfg, tpp)
        if demo:
            title, sub, color = DEMO[planner]
            viz = DemoPanel(ax, color, title, sub)
            viz.reset(sim)
        else:
            viz = CrowdNavViz(fig, ax, sim_cfg["viz"])
            viz.reset(sim, args.episode, len(episodes))
            viz.header = f"{LABELS[planner]} | episode {args.episode}"
        agents.append({"planner": planner, "bridge": bridge, "sim": sim, "viz": viz,
                       "rng": np.random.default_rng(0)})
    if demo:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.08, wspace=0.06)
        fig.suptitle("Same crowd, same Trajectron++ predictions: which planner gets through?",
                     fontsize=19, fontweight="bold", color="#1f1f1d", y=0.975)
        fig.text(0.5, 0.935, f"Real pedestrians replayed from ETH/UCY {sim_cfg['data']['scene']} "
                 f"(episode {args.episode}); the robot takes the place of one of them",
                 ha="center", fontsize=12, color="#8a8984", va="top")
        fig.legend(handles=legend_handles({DEMO[p][0]: DEMO[p][2] for p in ("vanilla", "dra")}),
                   loc="lower center", ncol=7, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.005))
    else:
        fig.tight_layout()
        fig.subplots_adjust(top=0.95)                      # room for the per-step titles
    snaps = sorted(float(x) for x in args.snapshots.split(",") if x)

    def draw(a, plan, pred):
        if plan is not None and plan.rollouts is not None and args.rollouts >= 0:
            k = min(args.rollouts, len(plan.rollouts))
            idx = a["rng"].choice(len(plan.rollouts), k, replace=False) if k else []
            plan = Plan(plan.optimal, plan.controls, plan.rollouts[idx] if k else None)
        s = a["sim"]
        if demo:
            a["viz"].draw(s, plan, pred)
        else:
            hint = "reached the goal" if s.reached else ("timed out" if s.done else "")
            a["viz"].draw(s, plan, pred, hint=hint)

    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out), dpi=args.dpi):
        while not all(a["sim"].done for a in agents):
            for a in agents:
                if a["sim"].done:
                    continue                                 # hold the last frame
                pred = a["sim"].predict()
                plan, _ = a["bridge"].plan(a["sim"], pred)
                draw(a, plan, pred)
                a["sim"].step(plan)
                a["last"] = (plan, pred)
            for a in agents:                                 # show the state after the step
                if a["sim"].done and not a.get("final"):
                    draw(a, *a["last"])
                    a["final"] = True
            writer.grab_frame()
            t_now = max(a["sim"].t for a in agents)
            while snaps and t_now >= snaps[0] - 1e-6:
                fig.savefig(out.with_name(f"{out.stem}_t{snaps.pop(0):04.1f}.png"), dpi=args.dpi)
        fig.savefig(out.with_name(f"{out.stem}_final.png"), dpi=args.dpi) if args.snapshots else None
        for _ in range(int(2 * args.fps)):                   # 2 s on the final frame
            writer.grab_frame()

    for a in agents:
        s = a["sim"].summary()
        print(f"{a['planner']:8s} reached={s['reached']} t={s['t']:.1f}s collision_steps={s['collision_steps']} "
              f"min_clearance={s['min_clearance']:+.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
