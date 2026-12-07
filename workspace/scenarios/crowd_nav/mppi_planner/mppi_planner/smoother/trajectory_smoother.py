#!/usr/bin/env python3
"""Savitzky-Golay filter for the optimal control sequence, adapted from nav2_mppi_controller
(utils::savitskyGolayFilter).

Edges are padded the nav2 way, not with zeros:
  - before step 0: the last `half` commands actually sent to the robot (the history);
  - after the last step: the last value repeated.
So a sequence that already continues the past smoothly (e.g. constant) passes unchanged.
Differences from nav2: the window and order are configurable (nav2: fixed 9 points), the
history holds the commands sent (nav2 stores the filtered value before its final limits),
and the filter runs for any horizon >= window (nav2 skips horizons under 20 points).
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np


class TrajectorySmoother:
    def __init__(self, cfg, dim, horizon):
        self.enabled = bool(cfg.get("enabled", True))
        self.window_size = int(cfg["window_size"])
        self.poly_order = int(cfg["poly_order"])
        self.dim = dim
        if self.window_size % 2 != 1:
            raise ValueError(f"smoother.window_size must be odd, got {self.window_size}")
        if not self.poly_order < self.window_size:
            raise ValueError(f"smoother.poly_order ({self.poly_order}) must be < window_size ({self.window_size})")
        if self.window_size > horizon:
            raise ValueError(f"smoother.window_size ({self.window_size}) must be <= horizon ({horizon})")
        self.half = self.window_size // 2
        # 1-D SG kernel; symmetric, so convolution and correlation are the same.
        self.kernel = jnp.asarray(self.savgol_kernel(self.window_size, self.poly_order))

    @property
    def history_len(self) -> int:
        """Number of past commands the filter needs (0 when disabled)."""
        return self.half if self.enabled else 0

    @staticmethod
    def savgol_kernel(window_size: int, poly_order: int) -> np.ndarray:
        """Weights giving the value at the centre of a least-squares polynomial fit."""
        half = window_size // 2
        x = np.arange(-half, half + 1, dtype=np.float64)
        A = np.vander(x, poly_order + 1, increasing=True)      # [W, p+1]
        coeffs = np.linalg.pinv(A)                              # [p+1, W]
        return coeffs[0]

    @functools.partial(jax.jit, static_argnums=0)
    def __call__(self, seq, history):
        """
        :param seq:     [T, dim] control sequence to smooth
        :param history: [half, dim] last commands sent, oldest first
        :return:        [T, dim]
        """
        if not self.enabled:
            return seq
        h = self.half
        padded = jnp.concatenate([history.astype(seq.dtype), seq,
                                  jnp.repeat(seq[-1:], h, axis=0)], axis=0)   # [T + 2h, dim]
        T = seq.shape[0]
        # out[t] = sum_j kernel[j] * padded[t + j]
        windows = jnp.stack([padded[j:j + T] for j in range(self.window_size)], axis=0)   # [W, T, dim]
        return jnp.einsum("w,wtd->td", self.kernel.astype(seq.dtype), windows)
