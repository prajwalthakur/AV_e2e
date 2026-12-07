#!/usr/bin/env python3
"""Penalises rollouts whose velocities leave the robot's speed limits.

Adapted from nav2_mppi_controller ConstraintCritic (differential-drive branch):
    cost_k = (weight * sum_t [max(v - v_max, 0) + max(v_min - v, 0)] * dt) ** power
Rollouts are only acceleration-limited (DifferentialDrive.limit_acceleration), so they can
exceed the speed limits; the final sequence is clamped (apply_constraints), and this critic
keeps the weighted average close to feasible so that clamp changes little.

Differences from nav2: scores the whole trajectory once (called after the rollout scan,
not per step), limits come from robot.control_limit, and include_wz also penalises
|w| beyond its limit (nav2 checks v only for a differential drive).
"""
import functools

import jax
import jax.numpy as jnp


class ConstraintCritic:
    def __init__(self, cfg, control_limit, dt):
        self.enabled = bool(cfg["enabled"])
        self.weight = float(cfg["cost_weight"])
        self.power = int(cfg["cost_power"])
        self.include_wz = bool(cfg.get("include_wz", True))
        limit = jnp.asarray(control_limit)       # [[v_min, v_max], [w_min, w_max]]
        self.lo, self.hi = limit[:, 0], limit[:, 1]
        self.dt = float(dt)

    @functools.partial(jax.jit, static_argnums=0)
    def __call__(self, u):
        """
        :param u: [K, T, 2] rollout velocities (v, w)
        :return:  [K] cost per rollout
        """
        if not self.enabled:
            return jnp.zeros(u.shape[0], dtype=u.dtype)
        viol = jnp.maximum(u - self.hi, 0.0) + jnp.maximum(self.lo - u, 0.0)   # [K, T, 2]
        viol = viol.sum(-1) if self.include_wz else viol[..., 0]               # [K, T]
        cost = self.weight * viol.sum(-1) * self.dt
        return cost if self.power == 1 else cost ** self.power
