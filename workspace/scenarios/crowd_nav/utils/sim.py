"""Non-reactive replay of one episode: people follow the recording, the robot is controlled.

Time t = 0 is the episode start frame f0. The robot is stepped every ``common.dt``
(0.2 s); people are annotated every 0.4 s and interpolated in between for collision
checks and drawing. Predictors only use frames observed at or before t.

The robot moves through the MPPI planner's own model (DifferentialDrive, built from
config/robot_config.yaml), so the planner and the sim cannot disagree about the robot.
The sim is the real robot: whatever (v, omega) a controller asks for, it applies the
acceleration limit (relative to the last applied command) and the speed limits first.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .episodes import Episode
from .tpp_store import TppStore


@dataclass
class Prediction:
    mean: np.ndarray   # [N, H, 2]
    cov: np.ndarray    # [N, H, 2, 2]
    idx: np.ndarray    # [N] columns of Episode.people_pos that were predicted
    fallback: np.ndarray | None = None   # [N] bool: seen once, predicted standing still
    valid: np.ndarray | None = None

@dataclass
class Plan:
    """What the controller intends; drawn by the visualizer."""
    optimal: np.ndarray                    # [H+1, 2] planned robot path, starting at the robot
    controls: np.ndarray                   # [H, 2] commanded (v, omega); the sim applies controls[0]
    rollouts: np.ndarray | None = None     # [K, H+1, 2] sampled MPPI rollouts (None for controllers without rollouts)


@dataclass
class StepLog:
    t: float
    state: np.ndarray      # [3] x, y, yaw
    u: np.ndarray          # [2] (v, omega) applied in the step that led here (0 at t = 0)
    min_dist: float
    collision: bool


_MODELS: dict = {}


class RobotModel:
    """The planner's DifferentialDrive (built from cfg["robot"] and cfg["common"]["dt"]) as the
    sim's robot: each step applies the speed limits, then the acceleration limit w.r.t. the last
    applied command (DifferentialDrive.constrain_step, the same step the planner's
    apply_constraints uses on its output), then one dynamics_step.

    One compiled call runs any number of steps (lax.scan), on the CPU: the calls are tiny,
    and the GPU is left to the planner. Needs float64 JAX (jax.enable_x64 in common_params.yaml,
    applied by config/jax_setup.configure_jax at program start).
    """

    def __init__(self, cfg: dict):
        import jax
        import jax.numpy as jnp

        if not jax.config.jax_enable_x64:
            raise RuntimeError("the sim needs float64 JAX: call configure_jax(cfg['jax']) "
                               "(scenarios/crowd_nav/config/jax_setup.py) at program start, "
                               "with jax.enable_x64: true")
        from ..mppi_planner.mppi_planner.models import DifferentialDrive

        self.dt = float(cfg["common"]["dt"])
        self.model = DifferentialDrive({**cfg["robot"], "dt": self.dt})
        self.u_lim = np.asarray(cfg["robot"]["control_limit"], dtype=np.float64)   # [[v_min, v_max], [w_min, w_max]]
        self._cpu = jax.devices("cpu")[0]
        m, dt = self.model, self.dt

        def body(carry, cmd):
            st, u = carry
            u = m.constrain_step(u, cmd)
            st = m.dynamics_step(st, u, dt)
            return (st, u), (st, u)

        @jax.jit
        def run(state, u_prev, controls):
            _, (states, us) = jax.lax.scan(body, (state, u_prev), controls)
            return states, us

        self._run = run
        self._jnp = jnp

    def run(self, state: np.ndarray, u_prev: np.ndarray, controls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """States [n, 3] after each step and the applied (limited) commands [n, 2]."""
        import jax

        with jax.default_device(self._cpu):
            states, us = self._run(self._jnp.asarray(state, dtype=self._jnp.float64),
                                   self._jnp.asarray(u_prev, dtype=self._jnp.float64),
                                   self._jnp.asarray(np.atleast_2d(controls), dtype=self._jnp.float64))
        return np.asarray(states), np.asarray(us)


def robot_model(cfg: dict) -> RobotModel:
    """Cached per robot config and dt."""
    key = json.dumps([cfg["robot"], cfg["common"]["dt"]], sort_keys=True)
    if key not in _MODELS:
        _MODELS[key] = RobotModel(cfg)
    return _MODELS[key]


@dataclass
class EpisodeSim:
    ep: Episode
    cfg: dict
    tpp: TppStore | None = None     # precomputed Trajectron++ predictions (predictor.type = tpp)
    t: float = 0.0
    robot: np.ndarray = field(init=False)   # [2] position (= state[:2])
    state: np.ndarray = field(init=False)   # [3] x, y, yaw
    u: np.ndarray = field(init=False)       # [2] last applied (v, omega)
    trace: list = field(default_factory=list)
    log: list = field(default_factory=list)
    done: bool = False
    reached: bool = False
    end_reason: str | None = None   # "goal" | "timeout" | "data_end"

    def __post_init__(self):
        # Start at rest, facing the goal.
        d = self.ep.goal - self.ep.start
        self.state = np.array([*self.ep.start, np.arctan2(d[1], d[0])], dtype=np.float64)
        self.u = np.zeros(2)
        self.robot = self.state[:2].copy()
        self.trace = [self.robot.copy()]
        self.dt_plan = float(self.cfg["common"]["dt"])
        self.H = int(self.cfg["common"]["horizon"])
        self.model = robot_model(self.cfg)
        # Planning radii (conservative, for the planner) and evaluation radii (collision checks).
        self.r_robot_plan = float(self.cfg["robot"]["plan_radius"])
        self.r_ped_plan = float(self.cfg["pedestrian"]["plan_radius"])
        self.r_robot = float(self.cfg["robot"]["eval_radius"])
        self.r_ped = float(self.cfg["pedestrian"]["eval_radius"])
        if self.r_robot > self.r_robot_plan or self.r_ped > self.r_ped_plan:
            raise ValueError("eval_radius must not exceed plan_radius")
        self.goal_tol = float(self.cfg["robot"].get("goal_tolerance", 0.3))
        self.timeout = round(float(self.cfg["episode"]["timeout_factor"]) * self.ep.human_time, 6)
        if self.cfg["predictor"]["type"] == "tpp":
            if self.tpp is None:
                raise ValueError("predictor.type is tpp but no TppStore was given")
            if not self.tpp.has_episode(self.ep.key):
                raise KeyError(f"episode {self.ep.key} is not in {self.tpp.path.name}")
        self._record()

    # ------------------------------------------------------------------ people
    def _frame(self, t: float) -> float:
        """Fractional row of Episode.people_pos at episode time t."""
        return self.ep.hist_frames + t / self.ep.dt

    def people_at(self, t: float | None = None) -> np.ndarray:
        """True (interpolated) positions [P, 2] at time t; NaN for people not present."""
        t = self.t if t is None else t
        f = self._frame(t)
        f_lo = int(np.floor(f + 1e-9))
        f_hi = min(f_lo + 1, len(self.ep.people_pos) - 1)
        a = f - f_lo
        lo, hi = self.ep.people_pos[f_lo], self.ep.people_pos[f_hi]
        if a < 1e-9:
            return lo.copy()
        return (1 - a) * lo + a * hi  # NaN if either end is missing

    def history(self, tail_sec: float) -> np.ndarray:
        """Observed positions [T, P, 2] of the last tail_sec, up to the latest frame <= t."""
        f_now = int(np.floor(self._frame(self.t) + 1e-9))
        n = int(round(tail_sec / self.ep.dt))
        return self.ep.people_pos[max(f_now - n, 0) : f_now + 1]

    # ------------------------------------------------------------------ predictor
    def predict(self) -> Prediction | None:
        """Predictions for everyone visible at the latest annotated frame <= t (causal).

        People with 2+ observations: constant velocity (cv) or Trajectron++ (tpp).
        People seen once (no velocity yet, 0.4 s at most): standing still, with a std that
        grows as fallback_sigma_rate * tau (per axis); flagged in Prediction.fallback. Same rule in both modes.
        """
        p = self.cfg["predictor"]
        kind = p["type"]
        if kind == "none":
            return None
        if kind not in ("cv", "tpp"):
            raise ValueError(f"unknown predictor {kind!r}")
        f_now = int(np.floor(self._frame(self.t) + 1e-9))
        t_obs = (f_now - self.ep.hist_frames) * self.ep.dt     # time of that frame (<= t)
        cur, prev = self.ep.people_pos[f_now], self.ep.people_pos[f_now - 1]
        seen = ~np.isnan(cur[:, 0])
        two = seen & ~np.isnan(prev[:, 0])
        idx = np.flatnonzero(two)
        once = np.flatnonzero(seen & ~two)
        steps = np.arange(1, self.H + 1)
        tau = (self.t - t_obs) + steps * self.dt_plan          # [H] time after the observed frame

        if kind == "cv":
            vel = (cur[idx] - prev[idx]) / self.ep.dt          # backward difference (causal)
            mean = cur[idx, None] + vel[:, None] * tau[None, :, None]
            # DRA-MPPI paper, eqs. 20-22: Sigma_0 = Sigma_w, Sigma_{k+1} = Sigma_k + Sigma_w dt^2.
            var = float(p["sigma_w"]) ** 2 * (1.0 + steps * self.dt_plan**2)
            cov = np.broadcast_to(var[None, :, None, None] * np.eye(2), (len(idx), self.H, 2, 2)).copy()
        else:
            ts = self.ep.f0 + f_now - self.ep.hist_frames      # absolute frame of the prediction
            mean, cov = self.tpp.lookup(self.ep.key, ts, self.ep.people_ids[idx], cur[idx], tau)

        sd = float(p["fallback_sigma_rate"]) * tau                # [H]
        mean_f = np.broadcast_to(cur[once, None], (len(once), self.H, 2))
        cov_f = np.broadcast_to((sd**2)[None, :, None, None] * np.eye(2), (len(once), self.H, 2, 2))
        return Prediction(np.concatenate([mean, mean_f]), np.concatenate([cov, cov_f]),
                          np.concatenate([idx, once]),
                          np.concatenate([np.zeros(len(idx), bool), np.ones(len(once), bool)]))

    # ------------------------------------------------------------------ robot
    def rollout(self, controls: np.ndarray) -> np.ndarray:
        """Positions [len+1, 2] the robot would follow with these commands (limits applied)."""
        states, _ = self.model.run(self.state, self.u, controls)
        return np.vstack([self.state[None, :2], states[:, :2]])

    def plan(self, pred: Prediction | None) -> Plan:
        """Built-in controllers (MPPI lives in close_loop.py)."""
        c = self.cfg["controller"]
        if c["type"] == "straight":
            # Constant (vx, 0): the robot starts facing the goal, so this is a straight line at it.
            controls = np.tile([float(c["straight"]["vx"]), 0.0], (self.H, 1))
            return Plan(self.rollout(controls), controls)
        raise ValueError(f"controller {c['type']!r} is not built into the sim (mppi: use close_loop.py)")

    def step(self, plan: Plan) -> None:
        """Apply the plan's first command for one dt."""
        if self.done:
            return
        states, us = self.model.run(self.state, self.u, plan.controls[:1])
        self.state, self.u = states[0], us[0]
        self.robot = self.state[:2].copy()
        self.t = round(self.t + self.dt_plan, 9)
        self.trace.append(self.robot.copy())
        self._record()

    # ------------------------------------------------------------------ metrics
    def _record(self) -> None:
        people = self.people_at()
        d = np.linalg.norm(people - self.robot, axis=1)
        d = d[~np.isnan(d)]
        min_dist = float(d.min()) if len(d) else np.inf
        collision = min_dist < self.r_robot + self.r_ped          # evaluation radii
        self.log.append(StepLog(self.t, self.state.copy(), self.u.copy(), min_dist, collision))
        self.reached = np.linalg.norm(self.robot - self.ep.goal) <= self.goal_tol
        # Stop at the goal, at the time limit, or (should not happen) when the recording runs out.
        out_of_data = self._frame(self.t + self.dt_plan) > len(self.ep.people_pos) - 1
        if self.reached:
            self.end_reason = "goal"
        elif self.t >= self.timeout - 1e-9:
            self.end_reason = "timeout"
        elif out_of_data:
            self.end_reason = "data_end"
        self.done = self.end_reason is not None

    def summary(self) -> dict:
        md = [s.min_dist for s in self.log]
        return {
            "t": self.t,
            "end_reason": self.end_reason,
            "reached": bool(self.reached),
            "time_limit": self.timeout,
            "time_vs_human": self.t / self.ep.human_time if self.reached else None,
            "dist_to_goal_at_end": float(np.linalg.norm(self.robot - self.ep.goal)),
            "collision_steps": int(sum(s.collision for s in self.log)),
            "min_clearance": float(min(md)) - self.r_robot - self.r_ped,   # w.r.t. evaluation radii
            "plan_violation_steps": int(sum(s.min_dist < self.r_robot_plan + self.r_ped_plan for s in self.log)),
            "human_time": self.ep.human_time,
        }
