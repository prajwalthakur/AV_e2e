"""Matplotlib view of a crowd-navigation episode.

Styled after PlannerSandbox's non_ros/dyn_visualization.py: green start, red goal, blue
robot, black obstacles (here: moving pedestrians), red optimal path, light-grey MPPI
rollouts, purple dots for the traced robot path, grid and equal aspect.
Additions for crowds: pedestrian history tails, predicted paths with covariance
ellipses, the replaced pedestrian's recorded path, and a status line.
"""
from __future__ import annotations

import numpy as np
from matplotlib import patches
from matplotlib.ticker import MultipleLocator

from .sim import EpisodeSim, Plan, Prediction

COLORS = {
    "start": "green",
    "goal": "red",
    "robot": "blue",
    "robot_hit": "orange",
    "ped": "black",
    "tail": "0.55",
    "pred": "tab:cyan",
    "pred_fallback": "tab:pink",   # seen once: standing-still prediction
    "optimal": "red",
    "rollout": "grey",
    "trace": "purple",
    "human": "green",
}


class CrowdNavViz:
    def __init__(self, fig, ax, viz_cfg: dict):
        self.fig, self.ax, self.cfg = fig, ax, viz_cfg
        self.rollout_lines: list = []

    # ------------------------------------------------------------------ setup
    def reset(self, sim: EpisodeSim, ep_number: int, n_episodes: int) -> None:
        ax, ep = self.ax, sim.ep
        ax.clear()
        self.rollout_lines = []
        self.header = f"Episode {ep_number + 1}/{n_episodes}: {ep.title}"

        # View: start, goal and the recorded path, plus a margin.
        pts = np.vstack([ep.human_path, ep.start, ep.goal])
        lo, hi = pts.min(0) - self.cfg["view_margin"], pts.max(0) + self.cfg["view_margin"]
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        ax.grid(True, alpha=0.4)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")

        r = sim.r_robot
        ax.add_patch(patches.Circle(ep.start, r, fc=COLORS["start"], alpha=0.5, label="start pose"))
        ax.add_patch(patches.Circle(ep.goal, r, fc=COLORS["goal"], alpha=0.5, label="goal pose"))
        if self.cfg.get("show_human_path", True):
            ax.plot(*ep.human_path.T, ls="--", lw=1.2, color=COLORS["human"], alpha=0.6,
                    label="human reference path")

        # Pedestrians: one circle + one history tail per person in the episode.
        P = ep.people_pos.shape[1]
        show_plan = self.cfg.get("show_plan_radius", True)
        self.ped_patches, self.ped_plan_patches, self.tails = [], [], []
        for i in range(P):
            c = patches.Circle((0, 0), sim.r_ped, fc=COLORS["ped"], alpha=0.85, visible=False,
                               label="_nolegend_")
            ax.add_patch(c)
            self.ped_patches.append(c)
            if show_plan:
                o = patches.Circle((0, 0), sim.r_ped_plan, fc="none", ec=COLORS["ped"], ls="--", lw=0.7,
                                   alpha=0.5, visible=False)
                ax.add_patch(o)
                self.ped_plan_patches.append(o)
            (tail,) = ax.plot([], [], lw=1, color=COLORS["tail"])
            self.tails.append(tail)
        ax.scatter([], [], s=90, c=COLORS["ped"], label="pedestrian")  # legend handle

        # Predictions (pooled artists, created on demand).
        self.pred_lines: list = []
        self.pred_ellipses: list = []
        (self.pred_legend,) = ax.plot([], [], ls=":", lw=1.5, color=COLORS["pred"],
                                      label="predicted path (2σ)" if self.cfg.get("show_pred_ellipses", True) else "predicted path")

        # Planner output.
        (self.opt_line,) = ax.plot([], [], lw=3, color=COLORS["optimal"], label="optimal predicted path",
                                   zorder=6)
        (self.trace_line,) = ax.plot([], [], ls="none", marker="o", ms=2.5, color=COLORS["trace"],
                                     label="traced robot path", zorder=6)
        self.robot_patch = patches.Circle(sim.robot, r, fc=COLORS["robot"], alpha=0.7, label="robot pose",
                                          zorder=7)
        ax.add_patch(self.robot_patch)
        self.robot_plan_patch = None
        if show_plan:
            self.robot_plan_patch = patches.Circle(sim.robot, sim.r_robot_plan, fc="none", ec=COLORS["robot"],
                                                   ls="--", lw=0.9, zorder=7, label="planning radius")
            ax.add_patch(self.robot_plan_patch)

        self.status = ax.text(0.01, 0.01, "", transform=ax.transAxes, fontsize=8, va="bottom",
                              family="monospace", bbox=dict(fc="white", alpha=0.85, ec="0.7"))
        ax.legend(loc="upper right", framealpha=0.9, fontsize=8)

    # ------------------------------------------------------------------ per step
    def draw(self, sim: EpisodeSim, plan: Plan | None, pred: Prediction | None, hint: str = "") -> None:
        people = sim.people_at()
        tails = sim.history(self.cfg["history_tail_sec"])
        for i, c in enumerate(self.ped_patches):
            present = not np.isnan(people[i, 0])
            c.set_visible(present)
            if present:
                c.center = people[i]
            if self.ped_plan_patches:
                self.ped_plan_patches[i].set_visible(present)
                if present:
                    self.ped_plan_patches[i].center = people[i]
            tail = tails[:, i]
            tail = tail[~np.isnan(tail[:, 0])]
            self.tails[i].set_data(tail[:, 0], tail[:, 1]) if present and len(tail) else self.tails[i].set_data([], [])

        self._draw_predictions(pred, sim.robot)

        if plan is not None:
            self.opt_line.set_data(plan.optimal[:, 0], plan.optimal[:, 1])
            self._draw_rollouts(plan.rollouts)

        trace = np.asarray(sim.trace)
        self.trace_line.set_data(trace[:, 0], trace[:, 1])
        self.robot_patch.center = sim.robot
        if self.robot_plan_patch is not None:
            self.robot_plan_patch.center = sim.robot
        hit = sim.log[-1].collision
        self.robot_patch.set_facecolor(COLORS["robot_hit"] if hit else COLORS["robot"])

        s = sim.summary()
        clear = sim.log[-1].min_dist - sim.r_robot - sim.r_ped
        state = "GOAL" if sim.reached else ("DONE" if sim.done else "")
        self.ax.set_title(f"{self.header}   t = {sim.t:4.1f} s {state}", fontsize=9)
        self.status.set_text(
            f"controller={sim.cfg['controller']['type']}  predictor={sim.cfg['predictor']['type']}\n"
            f"clearance now {clear:+.2f} m   min {s['min_clearance']:+.2f} m   "
            f"collision steps {s['collision_steps']}   inside planning buffer {s['plan_violation_steps']}"
            + (f"\n{hint}" if hint else "")
        )
        self.fig.canvas.draw_idle()

    def _draw_predictions(self, pred: Prediction | None, robot: np.ndarray) -> None:
        show = self.cfg["show_predictions"] and pred is not None
        if show:  # only people near the robot, to keep the view readable
            near = np.linalg.norm(pred.mean[:, 0] - robot, axis=1) <= self.cfg["pred_radius"]
            fb = pred.fallback[near] if pred.fallback is not None else None
            pred = Prediction(pred.mean[near], pred.cov[near], pred.idx[near], fb)
        n = len(pred.idx) if show else 0
        while len(self.pred_lines) < n:
            (ln,) = self.ax.plot([], [], ls=":", lw=1.5, color=COLORS["pred"], zorder=3)
            self.pred_lines.append(ln)
        for j, ln in enumerate(self.pred_lines):
            if j < n:
                ln.set_data(pred.mean[j, :, 0], pred.mean[j, :, 1])
            else:
                ln.set_data([], [])
        for e in self.pred_ellipses:
            e.remove()
        self.pred_ellipses = []
        if not show or not self.cfg.get("show_pred_ellipses", True):
            return
        k = self.cfg["pred_sigma_scale"]
        for j in range(n):
            fallback = pred.fallback is not None and pred.fallback[j]
            color = COLORS["pred_fallback" if fallback else "pred"]
            for h in range(self.cfg["pred_every"] - 1, pred.mean.shape[1], self.cfg["pred_every"]):
                vals, vecs = np.linalg.eigh(pred.cov[j, h])
                ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
                e = patches.Ellipse(pred.mean[j, h], 2 * k * np.sqrt(vals[1]), 2 * k * np.sqrt(vals[0]),
                                    angle=ang, fc="none", ec=color, lw=0.8, alpha=0.6, zorder=3)
                self.ax.add_patch(e)
                self.pred_ellipses.append(e)

    def _draw_rollouts(self, rollouts: np.ndarray | None) -> None:
        n = 0 if rollouts is None else len(rollouts)
        while len(self.rollout_lines) < n:
            first = not self.rollout_lines
            (ln,) = self.ax.plot([], [], lw=1, color=COLORS["rollout"], alpha=0.3, zorder=2,
                                 label="MPPI rollouts" if first else "_nolegend_")
            self.rollout_lines.append(ln)
            if first:
                self.ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
        for j, ln in enumerate(self.rollout_lines):
            if j < n:
                ln.set_data(rollouts[j, :, 0], rollouts[j, :, 1])
            else:
                ln.set_data([], [])
