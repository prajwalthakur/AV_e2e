"""Lane centerlines as fixed-size tensors in the agent frame.

The nearest-lane search is done in **2D** here on purpose: trajdata's lane KD-tree measures
distance in 3D (x, y, z), and our states carry no z, so querying it at z=0 can miss every
lane in cities with real elevation. AV2 per-scenario maps are small, so a brute-force 2D
scan over the scenario's lanes is cheap.
"""
from __future__ import annotations

import numpy as np


def _resample(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a polyline [N, 2] to n points evenly spaced by arc length."""
    if len(points) == 1:
        return np.repeat(points, n, axis=0)
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.repeat(points[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])], axis=-1)


def lanes_in_agent_frame(
    vec_map,
    agent_from_world: np.ndarray,
    *,
    radius: float,
    max_lanes: int,
    points_per_lane: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lanes [K, P, 2], mask [K]) for the K lanes closest to the agent (within radius)."""
    out = np.zeros((max_lanes, points_per_lane, 2), dtype=np.float32)
    mask = np.zeros((max_lanes,), dtype=bool)
    if vec_map is None or len(vec_map.lanes) == 0:
        return out, mask

    rot, trans = agent_from_world[:2, :2], agent_from_world[:2, 2]
    candidates = []
    for lane in vec_map.lanes:
        pts = (lane.center.points[:, :2] @ rot.T) + trans  # world -> agent frame
        d = np.linalg.norm(pts, axis=1).min()
        if d <= radius:
            candidates.append((d, pts))

    candidates.sort(key=lambda c: c[0])
    for k, (_, pts) in enumerate(candidates[:max_lanes]):
        out[k] = _resample(pts, points_per_lane)
        mask[k] = True
    return out, mask
