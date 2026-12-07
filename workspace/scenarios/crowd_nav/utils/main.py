"""Crowd-navigation scenario runner: ETH/UCY replay with a step-by-step viewer.

    python -m scenarios.crowd_nav.utils.main                     # settings from config/sim_config.yaml
    python -m scenarios.crowd_nav.utils.main --headless          # no window; saves PNGs
    python -m scenarios.crowd_nav.utils.main --config other_sim_config.yaml --episode 3
    python -m scenarios.crowd_nav.utils.main --predictor tpp        # Trajectron++ (precomputed)

Keys (interactive): n / right arrow = next step, space = play / pause,
e = next episode, r = restart episode, q = quit.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
KEY_HELP = "[n/→] step  [space] play/pause  [e] next episode  [r] restart  [q] quit"


from .config import SIM_CONFIG, load_config


class KeyState:
    """Collects key presses from the figure; the main loop polls it."""

    def __init__(self, autoplay: bool):
        self.steps = 0
        self.playing = autoplay
        self.next_episode = False
        self.restart = False
        self.quit = False

    def on_key(self, event) -> None:
        k = event.key
        if k in ("n", "right"):
            self.steps += 1
            self.playing = False
        elif k == " ":
            self.playing = not self.playing
        elif k == "e":
            self.next_episode = True
        elif k == "r":
            self.restart = True
        elif k in ("q", "escape"):
            self.quit = True


def load_tpp(cfg: dict):
    """The precomputed Trajectron++ store when predictor.type is tpp, else None."""
    if cfg["predictor"]["type"] != "tpp":
        return None
    from .tpp_store import TppStore

    path = (PROJECT_ROOT / cfg["tpp"]["out_dir"]
            / f"{cfg['data']['scene']}__{cfg['predictor']['tpp_checkpoint']}.npz")
    if not path.exists():
        raise SystemExit(f"{path} not found; run scenarios/crowd_nav/utils/run_tpp.sh first")
    store = TppStore(path)
    print(f"Trajectron++ predictions: {path.name} ({store.checkpoint})")
    return store


def run_interactive(cfg: dict, episodes: list, start_idx: int, tpp=None) -> None:
    import matplotlib.pyplot as plt

    from .sim import EpisodeSim
    from .viz import CrowdNavViz

    if plt.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        raise SystemExit(f"matplotlib backend '{plt.get_backend()}' cannot open a window. "
                         "Install a GUI backend (e.g. `pip install pyqt6` or python3-tk) "
                         "or run with --headless.")

    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:
        plt.rcParams[k] = []  # free the keys for this viewer (e.g. 'q', 'r', 'e')
    fig, ax = plt.subplots(figsize=(9, 9))
    viz = CrowdNavViz(fig, ax, cfg["viz"])
    keys = KeyState(cfg["viz"]["autoplay"])
    fig.canvas.mpl_connect("key_press_event", keys.on_key)
    plt.ion()
    fig.show()

    ep_i = start_idx
    while not keys.quit and plt.fignum_exists(fig.number):
        sim = EpisodeSim(episodes[ep_i], cfg, tpp)
        viz.reset(sim, ep_i, len(episodes))
        pred = sim.predict()
        plan = sim.plan(pred)
        viz.draw(sim, plan, pred, KEY_HELP)
        keys.next_episode = keys.restart = False
        while not keys.quit and plt.fignum_exists(fig.number):
            if keys.next_episode:
                ep_i = (ep_i + 1) % len(episodes)
                break
            if keys.restart:
                break
            if (keys.playing or keys.steps > 0) and not sim.done:
                keys.steps = max(keys.steps - 1, 0)
                sim.step(plan)
                pred = sim.predict()
                plan = sim.plan(pred)
                hint = KEY_HELP + ("   — episode finished, press e" if sim.done else "")
                viz.draw(sim, plan, pred, hint)
                if sim.done:
                    keys.playing = False
                    print(f"episode {ep_i}: {sim.summary()}")
                plt.pause(cfg["viz"]["play_interval"] if keys.playing else 0.001)
            else:
                keys.steps = 0 if sim.done else keys.steps
                plt.pause(0.05)
    plt.close("all")


def run_headless(cfg: dict, episodes: list, ep_i: int, tpp=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .sim import EpisodeSim
    from .viz import CrowdNavViz

    out = PROJECT_ROOT / cfg["viz"]["headless_out"] / f"{cfg['data']['scene']}_ep{ep_i:03d}_{cfg['predictor']['type']}"
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 9))
    viz = CrowdNavViz(fig, ax, cfg["viz"])
    sim = EpisodeSim(episodes[ep_i], cfg, tpp)
    viz.reset(sim, ep_i, len(episodes))
    step = 0
    while True:
        pred = sim.predict()
        plan = sim.plan(pred)
        viz.draw(sim, plan, pred)
        if step % cfg["viz"]["headless_every"] == 0 or sim.done:
            fig.savefig(out / f"step_{step:04d}.png", dpi=90)
        if sim.done:
            break
        sim.step(plan)
        step += 1
    print(f"episode {ep_i}: {sim.summary()}")
    print(f"frames written to {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SIM_CONFIG)
    ap.add_argument("--episode", type=int, default=None, help="episode index (overrides config)")
    ap.add_argument("--headless", action="store_true", help="no window; save PNG frames")
    ap.add_argument("--predictor", choices=("cv", "tpp", "none"), default=None,
                    help="predictor (overrides config predictor.type)")
    args = ap.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    from ..config.jax_setup import configure_jax
    configure_jax(cfg["jax"])                     # before anything uses JAX
    if args.predictor is not None:
        cfg["predictor"]["type"] = args.predictor
    from .episodes import load_scene_episodes

    stats: dict = {}
    episodes = load_scene_episodes(cfg, PROJECT_ROOT, stats)
    if not episodes:
        raise SystemExit("No episode meets the selection criteria; relax config.episode.")
    msg = f"scene {cfg['data']['scene']}: {stats['qualifying']} qualifying episodes, using {len(episodes)}"
    if "group_walkers" in stats:
        msg += (f" | group walkers: {stats['group_walkers']}/{stats['people']} people, "
                f"{stats.get('rejected_group', 0)} episodes excluded")
    msg += f" | {stats.get('rejected_short_data', 0)} excluded for too little recording after the start"
    print(msg)
    ep_i = args.episode if args.episode is not None else cfg["episode"]["index"]
    ep_i %= len(episodes)

    tpp = load_tpp(cfg)
    if args.headless or cfg["viz"]["mode"] == "headless":
        run_headless(cfg, episodes, ep_i, tpp)
    else:
        run_interactive(cfg, episodes, ep_i, tpp)


if __name__ == "__main__":
    main()
