"""Matplotlib scene plots, shared by every paper.

``plot_scene`` draws one batch element in the agent frame and returns the ``Axes`` so
paper code can add its own layers on top (e.g. CoBL's barrier circles and goal marker).

Legend:  lanes = light grey · neighbours: history solid grey, future dotted grey ·
ego history = blue · ego ground-truth future = green · predictions = orange.
"""
from __future__ import annotations

from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # headless by default; scripts save PNGs
import matplotlib.pyplot as plt
import numpy as np
import torch

from core.data.batch import SceneBatch

COLORS = dict(lane="#c8c8c8", neigh="#7f7f7f", hist="#1f77b4", fut="#2ca02c", pred="#ff7f0e")


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def plot_scene(
    batch: SceneBatch,
    i: int,
    preds=None,
    ax: Optional[plt.Axes] = None,
    *,
    show_lanes: bool = True,
    show_neighbors: bool = True,
    show_neighbor_futures: bool = True,
    title: Optional[str] = None,
    legend: bool = True,
) -> plt.Axes:
    """Plot element ``i`` of ``batch``.

    preds: optional predicted ego futures for this element, shape [S, Tf, 2] or [Tf, 2].
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    if show_lanes and batch.lanes is not None:
        lanes, lmask = _np(batch.lanes[i]), _np(batch.lane_mask[i])
        for k in np.flatnonzero(lmask):
            ax.plot(lanes[k, :, 0], lanes[k, :, 1], color=COLORS["lane"], lw=1.0, zorder=1)

    if show_neighbors:
        nh, nhm = _np(batch.neigh_hist[i]), _np(batch.neigh_hist_mask[i])
        nf, nfm = _np(batch.neigh_fut[i]), _np(batch.neigh_fut_mask[i])
        for m in np.flatnonzero(_np(batch.neigh_mask[i])):
            h = nh[m][nhm[m]]
            if len(h):
                ax.plot(h[:, 0], h[:, 1], color=COLORS["neigh"], lw=1.0, zorder=2)
                ax.scatter(h[-1, 0], h[-1, 1], s=12, color=COLORS["neigh"], zorder=3)
            if show_neighbor_futures:
                f = nf[m][nfm[m]]
                if len(f):
                    ax.plot(f[:, 0], f[:, 1], color=COLORS["neigh"], lw=1.0, ls=":", zorder=2)

    h = _np(batch.ego_hist[i])[_np(batch.ego_hist_mask[i])]
    f = _np(batch.ego_fut[i])[_np(batch.ego_fut_mask[i])]
    ax.plot(h[:, 0], h[:, 1], color=COLORS["hist"], lw=2.0, label="history", zorder=5)
    if len(f):
        fut = np.vstack([h[-1:, :2], f[:, :2]])  # connect to "now"
        ax.plot(fut[:, 0], fut[:, 1], color=COLORS["fut"], lw=2.0, label="ground truth", zorder=5)
        ax.scatter(f[-1, 0], f[-1, 1], marker="*", s=80, color=COLORS["fut"], zorder=6)

    if preds is not None:
        p = _np(preds)
        p = p[None] if p.ndim == 2 else p
        for s in range(p.shape[0]):
            ax.plot(p[s, :, 0], p[s, :, 1], color=COLORS["pred"], lw=1.0, alpha=0.6,
                    label="prediction" if s == 0 else None, zorder=4)

    ax.scatter(0, 0, s=30, color="black", zorder=7, label="now")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.set_xlabel("x [m] (agent frame)")
    ax.set_ylabel("y [m]")
    if title is None:
        title = f"{batch.scene_ids[i]} | agent {batch.agent_names[i]} | t={int(batch.scene_ts[i])}"
    ax.set_title(title, fontsize=8)
    if legend:
        ax.legend(fontsize=7, loc="best")
    return ax


def plot_grid(
    batch: SceneBatch,
    idxs: Optional[Sequence[int]] = None,
    preds=None,
    *,
    ncols: int = 4,
    panel_size: float = 4.0,
    **scene_kwargs,
) -> plt.Figure:
    """Grid of ``plot_scene`` panels. ``preds`` (optional) is indexable per element."""
    idxs = list(range(min(batch.batch_size, 8))) if idxs is None else list(idxs)
    nrows = int(np.ceil(len(idxs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size * ncols, panel_size * nrows), squeeze=False)
    for ax in axes.flat[len(idxs):]:
        ax.axis("off")
    for n, (ax, i) in enumerate(zip(axes.flat, idxs)):
        plot_scene(batch, i, None if preds is None else preds[i], ax=ax, legend=(n == 0), **scene_kwargs)
    fig.tight_layout()
    return fig
