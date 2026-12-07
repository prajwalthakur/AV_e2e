"""ETH/UCY loading and episode selection for the crowd-navigation scenario.

An episode = one raw recording, a start frame t0, a window, and one real pedestrian
whom the robot replaces (selection rules: episode: in config/sim_config.yaml).
The replaced pedestrian is removed from the people the robot sees.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    """One raw ETH/UCY file on a regular frame grid."""

    name: str
    dt: float
    frame_ids: np.ndarray   # [F] raw frame ids (regular grid, gaps filled with NaN rows)
    ped_ids: np.ndarray     # [P] raw pedestrian ids
    pos: np.ndarray         # [F, P, 2] positions in metres, NaN where not observed

    @property
    def valid(self) -> np.ndarray:  # [F, P]
        return ~np.isnan(self.pos[..., 0])


@dataclass
class Episode:
    recording: str
    ped_id: int             # raw id of the replaced pedestrian
    ped_idx: int            # column of the replaced pedestrian in Recording.pos
    f0: int                 # start frame index (robot starts here)
    f1: int                 # end frame index (inclusive; goal is the pedestrian's position here)
    dt: float
    start: np.ndarray       # [2]
    goal: np.ndarray        # [2]
    human_path: np.ndarray  # [f1 - f0 + 1, 2] recorded path of the replaced pedestrian
    human_time: float       # [s] recorded travel time (window length)
    people_pos: np.ndarray  # [F_ep, P_ep, 2] everyone else, frames f0 - hist .. f0 + time limit, NaN = absent
    people_ids: np.ndarray  # [P_ep]
    hist_frames: int        # number of frames before f0 included in people_pos

    @property
    def key(self) -> tuple[str, int, int]:
        """Unique id shared by the predictor, the sim and the metrics."""
        return (self.recording, self.ped_id, self.f0)

    @property
    def f_end(self) -> int:
        """Last recording row in people_pos (f0 + the robot's time limit)."""
        return self.f0 - self.hist_frames + len(self.people_pos) - 1

    @property
    def title(self) -> str:
        return f"{self.recording} | ped {self.ped_id} | frames {self.f0}-{self.f1}"


def load_recording(path: Path, dt: float, frame_step: int) -> Recording:
    d = np.loadtxt(path)
    frames = d[:, 0].astype(int)
    peds = d[:, 1].astype(int)
    f_min, f_max = frames.min(), frames.max()
    frame_ids = np.arange(f_min, f_max + frame_step, frame_step)
    ped_ids = np.unique(peds)
    fi = (frames - f_min) // frame_step
    pi = np.searchsorted(ped_ids, peds)
    pos = np.full((len(frame_ids), len(ped_ids), 2), np.nan)
    pos[fi, pi] = d[:, 2:4]
    return Recording(path.stem, dt, frame_ids, ped_ids, pos)


def _contiguous(valid_col: np.ndarray, a: int, b: int) -> bool:
    """True if the pedestrian is observed at every frame in [a, b]."""
    return a >= 0 and b < len(valid_col) and bool(valid_col[a : b + 1].all())


def find_companions(rec: Recording, min_frames: int, dist: float, frac: float) -> list[set[int]]:
    """Companion rule (project-specific, defined in config/sim_config.yaml): for each pedestrian column, the columns
    of people who were present together for >= min_frames frames and within ``dist`` of
    them in >= ``frac`` of those frames."""
    valid = rec.valid
    P = valid.shape[1]
    out: list[set[int]] = [set() for _ in range(P)]
    for p in range(P):
        both = valid & valid[:, [p]]                                  # [F, P]
        n_both = both.sum(axis=0)
        d = np.linalg.norm(rec.pos - rec.pos[:, [p]], axis=-1)       # [F, P], NaN where absent
        close = (np.nan_to_num(d, nan=np.inf) < dist) & both
        is_comp = (n_both >= min_frames) & (close.sum(axis=0) >= frac * np.maximum(n_both, 1))
        is_comp[p] = False
        out[p] = set(np.flatnonzero(is_comp).tolist())
    return out


def select_episodes(rec: Recording, ep_cfg: dict, stats: dict | None = None) -> list[Episode]:
    """All episodes in one recording that meet the selection criteria (episode: in config/sim_config.yaml).
    If ``stats`` is given, counts of rejected candidates are added to it."""
    dt = rec.dt
    win = int(round(ep_cfg["window_sec"] / dt))
    hist = int(round(ep_cfg["history_sec"] / dt))
    run = int(round(ep_cfg["timeout_factor"] * ep_cfg["window_sec"] / dt))  # robot's time limit in rows
    valid = rec.valid
    F, P = valid.shape
    stats = {} if stats is None else stats
    companions = None
    if ep_cfg.get("exclude_groups", False):
        companions = find_companions(rec, ep_cfg["companion_min_frames"], ep_cfg["companion_dist"],
                                     ep_cfg["companion_frac"])
        stats["people"] = stats.get("people", 0) + P
        stats["group_walkers"] = stats.get("group_walkers", 0) + sum(bool(c) for c in companions)

    candidates: list[tuple[int, int]] = []  # (ped column, f0)
    for p in range(P):
        frames_p = np.flatnonzero(valid[:, p])
        if len(frames_p) < hist + win + 1:
            continue
        last_end = -1
        # Step through possible starts; windows of the same pedestrian must not overlap.
        for f0 in frames_p:
            f1 = f0 + win
            if f0 <= last_end or not _contiguous(valid[:, p], f0 - hist, f1):
                continue
            path = rec.pos[f0 : f1 + 1, p]
            if np.linalg.norm(path[-1] - path[0]) < ep_cfg["min_displacement"]:
                continue
            others = np.delete(rec.pos[f0 : f1 + 1], p, axis=1)  # [win+1, P-1, 2]
            dist = np.linalg.norm(others - path[:, None], axis=-1)
            near = np.nan_to_num(dist, nan=np.inf) < ep_cfg["neighbor_radius"]
            if near.sum(axis=1).max() < ep_cfg["min_neighbors"]:
                continue
            if companions is not None and companions[p]:
                stats["rejected_group"] = stats.get("rejected_group", 0) + 1
                last_end = f1  # keep the same non-overlapping windows as without the filter
                continue
            if f0 + run > F - 1:
                # Not enough recording after the start for the robot's full time limit; every
                # later start of this pedestrian is even closer to the end, so stop here.
                stats["rejected_short_data"] = stats.get("rejected_short_data", 0) + 1
                break
            candidates.append((p, f0))
            last_end = f1

    return [_make_episode(rec, p, f0, win, hist, run) for p, f0 in candidates]


def _make_episode(rec: Recording, p: int, f0: int, win: int, hist: int, run: int) -> Episode:
    f1 = f0 + win
    lo = max(f0 - hist, 0)
    f_end = f0 + run                                  # up to the robot's time limit (checked in select)
    keep = np.ones(rec.pos.shape[1], bool)
    keep[p] = False                                   # the replaced pedestrian is removed
    people = rec.pos[lo : f_end + 1][:, keep]
    present = ~np.isnan(people[..., 0]).all(axis=0)   # only people seen during the episode
    path = rec.pos[f0 : f1 + 1, p].copy()
    return Episode(
        recording=rec.name,
        ped_id=int(rec.ped_ids[p]),
        ped_idx=p,
        f0=f0,
        f1=f1,
        dt=rec.dt,
        start=path[0],
        goal=path[-1],
        human_path=path,
        human_time=win * rec.dt,
        people_pos=people[:, present],
        people_ids=rec.ped_ids[keep][present],
        hist_frames=f0 - lo,
    )


def load_scene_episodes(cfg: dict, project_root: Path, stats: dict | None = None) -> list[Episode]:
    """Episodes for the configured scene: pooled over its recordings, then a seeded random
    subset of at most ``episode.max_episodes``, sorted by recording and start frame.
    ``stats`` (optional dict) receives selection counts."""
    d = cfg["data"]
    stats = {} if stats is None else stats
    episodes: list[Episode] = []
    for name in d["scene_files"][d["scene"]]:
        rec = load_recording(project_root / d["raw_dir"] / f"{name}.txt", d["dt"], d["frame_step"])
        episodes += select_episodes(rec, cfg["episode"], stats)
    stats["qualifying"] = len(episodes)
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(episodes))[: cfg["episode"]["max_episodes"]]
    chosen = [episodes[i] for i in order]
    chosen.sort(key=lambda e: (e.recording, e.f0, e.ped_id))
    return chosen


def split_by_training_rows(episodes: list[Episode], train_rows_end: dict,
                           hist_rows: int) -> dict[str, list[Episode]]:
    """Split episodes by where they sit relative to the scene's own checkpoint's training rows.

    seen      - every row (history + window) is a training row
    heldout   - every row is held back (never seen by the scene's own checkpoint)
    straddle  - crosses the boundary (fair to neither comparison; excluded)
    """
    out: dict[str, list[Episode]] = {"seen": [], "heldout": [], "straddle": []}
    for e in episodes:
        end = train_rows_end[e.recording]
        if e.f1 < end:
            out["seen"].append(e)
        elif e.f0 - hist_rows >= end:
            out["heldout"].append(e)
        else:
            out["straddle"].append(e)
    return out


def all_scene_episodes(cfg: dict, project_root: Path, stats: dict | None = None) -> list[Episode]:
    """Every qualifying episode of the configured scene (no cap, no sampling)."""
    d = cfg["data"]
    episodes: list[Episode] = []
    for name in d["scene_files"][d["scene"]]:
        rec = load_recording(project_root / d["raw_dir"] / f"{name}.txt", d["dt"], d["frame_step"])
        episodes += select_episodes(rec, cfg["episode"], stats)
    return episodes
