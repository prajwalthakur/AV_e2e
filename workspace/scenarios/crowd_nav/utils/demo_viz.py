"""Presentation view of one planner in an episode (for demo videos, not debugging).

Used by render_compare.py (--style demo). Compared with viz.CrowdNavViz: no grid or axis ticks,
the planner's own colour for the robot, its trail and its plan, a small readout (time, speed,
contacts), people hit by the robot drawn in red, and an outcome banner when the episode ends.
"""
from __future__ import annotations

import numpy as np
from matplotlib import patches
from matplotlib.collections import LineCollection

from .sim import EpisodeSim, Plan, Prediction

INK = "#1f1f1d"
MUTED = "#8a8984"
PERSON = "#3d3d3a"
HIT = "#d62728"
PRED = "#2bb5c9"
GOOD = "#1baf7a"
BAD = "#d62728"


class DemoPanel:
    def __init__(self, ax, color: str, title: str, subtitle: str, view_margin: float = 3.0,
                 pred_radius: float = 5.0, tail_sec: float = 1.6):
        self.ax, self.color, self.title, self.subtitle = ax, color, title, subtitle
        self.margin, self.pred_radius, self.tail_sec = view_margin, pred_radius, tail_sec

    def reset(self, sim: EpisodeSim) -> None:
        ax, ep = self.ax, sim.ep
        ax.clear()
        pts = np.vstack([ep.human_path, ep.start, ep.goal])
        lo, hi = pts.min(0) - self.margin, pts.max(0) + self.margin
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#fbfbf9")
        for s in ax.spines.values():
            s.set_color("#d9d8d3")
        ax.text(0.0, 1.075, self.title, transform=ax.transAxes, fontsize=17, fontweight="bold", color=self.color)
        ax.text(0.0, 1.025, self.subtitle, transform=ax.transAxes, fontsize=11, color=MUTED)

        # scale bar (1 m), top right (the outcome banner sits at the bottom)
        x1, y0 = hi[0] - 0.6, hi[1] - 0.8
        ax.plot([x1 - 1.0, x1], [y0, y0], color=INK, lw=2.5, solid_capstyle="butt")
        ax.text(x1 - 0.5, y0 + 0.18, "1 m", ha="center", va="bottom", fontsize=10, color=INK)

        ax.plot(*ep.start, marker="o", ms=11, mfc="none", mec=MUTED, mew=2, zorder=4)
        ax.plot(*ep.goal, marker="*", ms=24, color="#f2b705", mec=INK, mew=0.8, zorder=4)

        n = sim.ep.people_pos.shape[1]
        self.people = [patches.Circle((0, 0), sim.r_ped, fc=PERSON, ec="none", zorder=5, visible=False)
                       for _ in range(n)]
        for c in self.people:
            ax.add_patch(c)
        self.tails = LineCollection([], colors=PERSON, linewidths=1.2, alpha=0.25, zorder=3)
        ax.add_collection(self.tails)
        self.preds = LineCollection([], colors=PRED, linewidths=1.4, linestyles=(0, (1.5, 2)), alpha=0.9, zorder=3)
        ax.add_collection(self.preds)
        self.rollouts = LineCollection([], colors=self.color, linewidths=0.8, alpha=0.08, zorder=2)
        ax.add_collection(self.rollouts)
        self.trail = LineCollection([], colors=self.color, zorder=6, capstyle="butt", joinstyle="round")
        ax.add_collection(self.trail)
        (self.plan_line,) = ax.plot([], [], color=self.color, lw=3.2, alpha=0.95, zorder=7,
                                    solid_capstyle="round")
        self.robot = patches.Circle(sim.robot, sim.r_robot, fc=self.color, ec="white", lw=1.5, zorder=9)
        ax.add_patch(self.robot)
        self.ring = patches.Circle(sim.robot, sim.r_robot + 0.17, fc="none", ec=HIT, lw=2.5, zorder=9, visible=False)
        ax.add_patch(self.ring)
        self.heading = ax.annotate("", xy=(0, 0), xytext=(0, 0), zorder=10,
                                   arrowprops=dict(arrowstyle="-|>", color=self.color, lw=2.2, mutation_scale=14))
        self.hud = ax.text(0.02, 0.975, "", transform=ax.transAxes, va="top", ha="left", fontsize=12,
                           family="DejaVu Sans Mono", color=INK, zorder=11,
                           bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#d9d8d3", alpha=0.92))
        self.banner = ax.text(0.5, 0.06, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=17,
                              fontweight="bold", color="white", zorder=12, visible=False,
                              bbox=dict(boxstyle="round,pad=0.6", fc=GOOD, ec="none", alpha=0.95))

    def draw(self, sim: EpisodeSim, plan: Plan | None, pred: Prediction | None) -> None:
        people = sim.people_at()
        present = ~np.isnan(people[:, 0])
        d = np.where(present, np.linalg.norm(np.nan_to_num(people) - sim.robot, axis=1), np.inf)
        hit = d < sim.r_robot + sim.r_ped
        for i, c in enumerate(self.people):
            c.set_visible(bool(present[i]))
            if present[i]:
                c.center = people[i]
                c.set_facecolor(HIT if hit[i] else PERSON)

        hist = sim.history(self.tail_sec)
        segs = []
        for i in np.flatnonzero(present):
            h = hist[:, i]
            h = h[~np.isnan(h[:, 0])]
            if len(h) > 1:
                segs.append(np.vstack([h, people[i]]))
        self.tails.set_segments(segs)

        psegs = []
        if pred is not None:
            near = np.linalg.norm(pred.mean[:, 0] - sim.robot, axis=1) <= self.pred_radius
            psegs = list(pred.mean[near])
        self.preds.set_segments(psegs)

        if plan is not None:
            self.plan_line.set_data(plan.optimal[:, 0], plan.optimal[:, 1])
            self.rollouts.set_segments(list(plan.rollouts) if plan.rollouts is not None else [])

        tr = np.asarray(sim.trace)
        if len(tr) > 1:
            seg = np.stack([tr[:-1], tr[1:]], axis=1)
            w = np.linspace(1.0, 4.0, len(seg))
            a = np.linspace(0.3, 1.0, len(seg))[:, None]            # old -> faded toward the background
            rgb = a * np.array(_rgb(self.color)) + (1 - a) * np.array(_rgb("#fbfbf9"))
            self.trail.set_segments(seg)
            self.trail.set_linewidths(w)
            self.trail.set_color(np.hstack([rgb, np.ones((len(seg), 1))]))

        x, y, th = sim.state
        self.robot.center = (x, y)
        self.ring.center = (x, y)
        self.ring.set_visible(bool(hit.any()))
        self.heading.xy = (x + 0.55 * np.cos(th), y + 0.55 * np.sin(th))
        self.heading.set_position((x, y))

        s = sim.summary()
        contacts = s["collision_steps"]
        v = float(sim.u[0])
        self.hud.set_text(f"t      {sim.t:5.1f} s\nspeed  {v:+5.2f} m/s\ncontact steps  {contacts}")
        self.hud.get_bbox_patch().set_edgecolor(HIT if hit.any() else "#d9d8d3")

        if sim.done:
            if sim.reached:
                txt, fc = f"✓  GOAL in {sim.t:.1f} s  ·  {contacts} contact steps", GOOD
            else:
                txt, fc = f"✗  TIMED OUT  ·  {contacts} contact steps", BAD
            self.banner.set_text(txt)
            self.banner.get_bbox_patch().set_facecolor(fc)
            self.banner.set_visible(True)
            self.plan_line.set_data([], [])
            self.rollouts.set_segments([])


def _rgb(color: str) -> tuple:
    from matplotlib.colors import to_rgb
    return to_rgb(color)


def legend_handles(colors: dict[str, str]) -> list:
    """Shared legend entries for the figure."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="none", ms=10, mfc=PERSON, mec="none", label="pedestrian (replayed)"),
         Line2D([], [], color=PRED, lw=1.6, ls=(0, (1.5, 2)), label="Trajectron++ prediction"),
         Line2D([], [], marker="o", ls="none", ms=10, mfc=HIT, mec="none", label="contact"),
         Line2D([], [], marker="o", ls="none", ms=9, mfc="none", mec=MUTED, mew=2, label="start"),
         Line2D([], [], marker="*", ls="none", ms=16, color="#f2b705", mec=INK, mew=0.8, label="goal")]
    for name, c in colors.items():
        h.append(Line2D([], [], color=c, lw=3.2, label=f"{name}: robot, trail, plan"))
    return h
