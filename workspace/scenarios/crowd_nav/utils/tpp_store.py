"""Precomputed Trajectron++ predictions for the sim (numpy only, no torch).

The file comes from predict_tpp.py: one row per (episode, annotated frame, person) with the
mean and covariance at 0.4, 0.8, ... 4.8 s after that frame. The sim asks for times on its
own 0.2 s grid; ``lookup`` interpolates linearly between the knots, with the person's
observed position (zero covariance) as the knot at 0 s.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np


class TppStore:
    def __init__(self, path: Path):
        z = np.load(path)
        self.path = Path(path)
        self.checkpoint = str(z["checkpoint"])
        self.dt = float(z["dt"])                     # 0.4 s between knots
        self.horizon = int(z["horizon"])             # 12 knots
        self.max_tau = round(self.dt * self.horizon, 6)   # 4.8 s
        self._mean = z["mean_world"].astype(np.float64)               # [R, 12, 2]
        cov = z["cov_world"].astype(np.float64)                       # [R, 12, 2, 2], saved as float32
        self._cov = 0.5 * (cov + cov.swapaxes(-1, -2))                # remove float32 asymmetry (~5e-7)
        rows: dict = defaultdict(dict)               # (rec, ped, f0) -> ts -> {agent: row}
        for r, (rec, ped, f0, ts, ag) in enumerate(zip(
                z["ep_recording"].tolist(), z["ep_ped"].tolist(), z["ep_f0"].tolist(),
                z["ts"].tolist(), z["agent"].tolist())):
            rows[(rec, ped, f0)].setdefault(ts, {})[ag] = r
        self._rows = dict(rows)

    def has_episode(self, key: tuple) -> bool:
        return key in self._rows

    def lookup(self, key: tuple, ts: int, agents: np.ndarray, pos_obs: np.ndarray,
               tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean [N, H, 2] and covariance [N, H, 2, 2] at times tau [H] after frame ts.

        key: Episode.key; ts: absolute frame of the prediction; agents: raw ids [N];
        pos_obs: their observed positions at ts [N, 2]. Raises if a row is missing or tau
        leaves the predicted range (no extrapolation).
        """
        if tau.min() <= 0 or tau.max() > self.max_tau + 1e-9:
            raise ValueError(f"tau must lie in (0, {self.max_tau}] s, got {tau.min():.2f}..{tau.max():.2f}; "
                             "the planner horizon is longer than the Trajectron++ prediction")
        at = self._rows.get(key, {}).get(int(ts))
        if at is None:
            raise KeyError(f"no Trajectron++ predictions for episode {key} at frame {ts}")
        try:
            r = np.array([at[int(a)] for a in agents], dtype=int)
        except KeyError as e:
            raise KeyError(f"no Trajectron++ prediction for person {e} in episode {key} at frame {ts}") from None
        n = len(r)
        # Knots at 0, dt, ..., horizon*dt; the 0 s knot is the observation with zero covariance.
        mk = np.concatenate([pos_obs[:, None], self._mean[r]], axis=1)                 # [N, 13, 2]
        ck = np.concatenate([np.zeros((n, 1, 2, 2)), self._cov[r]], axis=1)            # [N, 13, 2, 2]
        u = tau / self.dt
        lo = np.minimum(np.floor(u + 1e-9).astype(int), self.horizon - 1)
        a = (u - lo)                                                                   # [H] in [0, 1]
        mean = (1 - a)[None, :, None] * mk[:, lo] + a[None, :, None] * mk[:, lo + 1]
        cov = (1 - a)[None, :, None, None] * ck[:, lo] + a[None, :, None, None] * ck[:, lo + 1]
        return mean, cov
