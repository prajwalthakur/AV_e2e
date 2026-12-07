#!/usr/bin/env python3
"""DRA-MPPI: MPPI with the dynamic-risk (collision probability) cost of arXiv 2506.21205.

The update follows nav2_mppi_controller (Optimizer class of the ROS 2 Navigation stack):
sample -> acceleration-limited rollouts -> critics -> weighted average -> Savitzky-Golay
filter (padded with the sent-command history) -> speed + acceleration constraints.

Process-wide JAX settings (float64, debug NaNs, GPU memory) are not set on import:
the program calls scenarios/crowd_nav/config/jax_setup.configure_jax() at start.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from ..models import DifferentialDrive
from ..smoother import TrajectorySmoother
from ..critics import GoalCritic, GoalAngleCritic, DynObstaclesCritic, PreferForwardCritic, PathAngleCritic, ConstraintCritic


class MPPI:
    def __init__(self, cfg, mppi_key):
        """
        cfg: full loaded config (config/mppi_config.yaml with its imports)
        mppi_key: jax.random key
        """
        self.cfg = cfg

        # -----------------------
        # Shared with the simulator (config/common_params.yaml, config/robot_config.yaml)
        # -----------------------
        common_cfg = cfg["common"]
        robot_cfg = cfg["robot"]
        self.dim_st = int(robot_cfg["dim_state"])
        self.dim_ctrl = int(robot_cfg["dim_control"])
        self.dim_euclid = int(robot_cfg["dim_euclid"])
        self.dt = float(common_cfg["dt"])
        self.ctrlTs = self.dt
        self.horizon_length = int(common_cfg["horizon"])
        self.robot_r = float(robot_cfg["plan_radius"])
        self.obs_r = float(cfg["pedestrian"]["plan_radius"])

        # -----------------------
        # MPPI core
        # -----------------------
        mppi_cfg = cfg["mppi"]
        self.mppi_num_rollouts = int(mppi_cfg["num_rollouts"])
        self.is_close_loop = bool(mppi_cfg["is_close_loop"])
        self.do_timeshift = bool(mppi_cfg["do_timeshift"])
        # nav2 clamp_raw_controls: average the limited rollout controls (true) or the raw samples (false)
        self.clamp_raw_controls = bool(mppi_cfg["clamp_raw_controls"])
        self.add_emergency_maneuver = bool(mppi_cfg["add_emergency_maneuver"])

        # -----------------------
        # Sampling / weights
        # -----------------------
        sampling_cfg = cfg["sampling"]
        self.temperature = float(sampling_cfg["temperature"])
        self.is_update_temperature = bool(sampling_cfg["update_temperature"])
        self.temperature_l_bound = float(sampling_cfg["temperature_bounds"]["lower"])
        self.temperature_u_bound = float(sampling_cfg["temperature_bounds"]["upper"])
        self.add_gamma_cost = bool(sampling_cfg["add_gamma_cost"])
        self.gamma_weight = float(sampling_cfg["gamma_weight"])
        self.noise_std = (float(sampling_cfg["std"]["v"]), float(sampling_cfg["std"]["w"]))   # [m/s], [rad/s]

        # -----------------------
        # People passed to the planner: fixed [num_obs, horizon] slots with a mask
        # -----------------------
        self.num_obs = int(cfg["obstacle"]["num_obs"])

        self.key = mppi_key

        # Same model as the simulator
        self.model = DifferentialDrive({**robot_cfg, "dt": self.dt})
        self.ctrl_limit = jnp.asarray(robot_cfg["control_limit"])     # [[v_min, v_max], [w_min, w_max]]

        self.trajectory_smoother = TrajectorySmoother(cfg["smoother"], self.dim_ctrl, self.horizon_length)
        self._load_critics(cfg["critics"], cfg["risk"])
        self._init_mppi()

    # =====================================================
    # Critics
    # =====================================================
    def _load_critics(self, critics_cfg, risk_cfg):
        self.goal_critic = GoalCritic(critics_cfg["GoalCritic"], self.dim_euclid)
        self.goal_angle_critic = GoalAngleCritic(critics_cfg["GoalAngleCritic"], self.dim_euclid)
        obs_critic_cfg = {**critics_cfg["ObstaclesCritic"],
                          "robot_radius": self.robot_r, "obstacles_radius": self.obs_r}
        self.obstacle_critic = DynObstaclesCritic(obs_critic_cfg, risk_cfg, self.dim_euclid)
        # Risk at rollout step t (t = 0 .. T-1) is weighted by time_discount^t, so risk far ahead,
        # where the predictions are least certain, counts less. In dense crowds this keeps the hard
        # term from marking every rollout as risky, which would make the robot freeze.
        gamma = float(risk_cfg.get("time_discount", 1.0))
        if not 0.0 < gamma <= 1.0:
            raise ValueError(f"risk.time_discount must be in (0, 1], got {gamma}")
        self.risk_discount = jnp.asarray(gamma ** np.arange(self.horizon_length))      # [T]
        self.prefer_fwd_critic = PreferForwardCritic(critics_cfg["PreferForwardCritic"], self.dim_euclid, self.ctrlTs)
        self.path_angle_critic = PathAngleCritic(critics_cfg["PathAngleCritic"], self.dim_euclid)
        # whole-trajectory critic: called once after the rollout scan
        self.constraint_critic = ConstraintCritic(critics_cfg["ConstraintCritic"], self.ctrl_limit, self.ctrlTs)

    # =====================================================
    # State
    # =====================================================
    def _init_mppi(self):
        """Reset the warm start and the command history (new episode)."""
        # Sampling noise std per control (sampling.std); the gamma term scales with 1 / std^2
        self.control_cov = jnp.diag(jnp.array([self.noise_std[0] ** 2, self.noise_std[1] ** 2]))
        self.inv_control_cov = jnp.linalg.inv(self.control_cov)
        self.control_mean = jnp.zeros((2, 1))
        self.u_seqs = jnp.zeros((self.horizon_length, self.dim_ctrl))
        # last commands sent, oldest first, for the smoother's edge padding (robot starts at rest)
        self.u_hist = jnp.zeros((self.trajectory_smoother.history_len, self.dim_ctrl))
        self.info = {}

    def prepare(self, rbt_curr_st, rbt_curr_vel, goal_pose, obs_mean, obs_cov, obs_mask):
        N, H = self.num_obs, self.horizon_length
        if obs_mean.shape != (N, H, 2) or obs_cov.shape != (N, H, 2, 2) or obs_mask.shape != (N, H):
            raise ValueError(f"expected obstacles [{N},{H},...], got {obs_mean.shape}, cov-shape {obs_cov.shape}, obs-mask shape {obs_mask.shape}")
        self.rbt_curr_pose = jnp.asarray(rbt_curr_st.reshape((self.dim_st, 1)))
        if self.do_timeshift:
            self.u_seqs = self.timeShift(self.u_seqs)   # receding horizon: shift the previous solution left
        if self.is_close_loop:
            self.rbt_curr_vel = jnp.asarray(rbt_curr_vel.reshape((self.dim_ctrl, 1)))
        else:
            self.rbt_curr_vel = self.u_seqs[0, :].reshape((self.dim_ctrl, 1))
        # time major for lax.scan
        self.obs_mean_t = jnp.asarray(obs_mean).transpose(1, 0, 2)
        self.obs_cov_t = jnp.asarray(obs_cov).transpose(1, 0, 2, 3)
        self.obs_mask_t = jnp.asarray(obs_mask).transpose(1, 0)
        self.prev_control_sequence = self.u_seqs
        self.rbt_goal_pose = jnp.asarray(goal_pose.reshape((self.dim_st, 1)))

    # =====================================================
    # Solve
    # =====================================================
    @functools.partial(jax.jit, static_argnums=0)
    def solve(self, key, temperature, rbt_curr_pose, rbt_curr_vel, prev_control_sequence, u_hist,
              rbt_goal_pose, obs_mean_t, obs_cov_t, obs_mask_t):
        """One MPPI update, in nav2_mppi_controller's order:
        sample -> acceleration-limited rollouts -> critics (+ ConstraintCritic) + gamma term
        -> weighted average -> Savitzky-Golay (padded with the sent-command history)
        -> apply_constraints (speed clamp, then accel clamp; nav2 applyControlSequenceConstraints)
        -> push the command to the history.

        :param rbt_curr_vel: [dim_ctrl, 1] current (v, w); within the speed limits
        :param prev_control_sequence: [T, dim_ctrl] warm start (time-shifted previous solution)
        :param u_hist: [h, dim_ctrl] last commands sent, oldest first (h = smoother.history_len)
        :return: key, control sequence [T, dim_ctrl] (feasible; [0] is the command),
                 new u_hist, rollouts [T, K, dim_st], info (dict of diagnostics)
        """
        key, noise = self.control_pertubations(self.control_mean, self.control_cov, key)
        key, total_cost, u_rollout, mppi_trajs, risky = self.cal_nominal_mppi_cost(
            key, rbt_curr_pose, rbt_curr_vel, rbt_goal_pose, prev_control_sequence,
            obs_mean_t, obs_cov_t, obs_mask_t, noise)

        # Perturbation the update averages (nav2 clamp_raw_controls):
        #   false: the raw sampled noise; each sample is still weighted by its limited rollout's cost
        #   true:  the acceleration-limited rollout controls minus the warm start
        if self.clamp_raw_controls:
            eps = u_rollout - prev_control_sequence[None, :, :]
        else:
            eps = noise
            if self.add_emergency_maneuver:
                # the braking rollout is not a noise sample: use the controls it actually ran
                eps = eps.at[-1].set(u_rollout[-1] - prev_control_sequence)

        if self.add_gamma_cost:
            # prev_control_seq [T,2], eps [K,T,2], inv_control_cov [2,2]
            prod = jnp.einsum('ti,ij,ktj->kt', prev_control_sequence, self.inv_control_cov, eps)
            total_cost = total_cost + self.gamma_weight * jnp.sum(prod, axis=1)

        wght, eta = self.compute_weights(total_cost, temperature)           # [K]
        u_avg = prev_control_sequence + jnp.sum(wght[:, None, None] * eps, axis=0)   # [T, dim_ctrl]
        u_smooth = self.trajectory_smoother(u_avg, u_hist)
        u_seq = self.model.apply_constraints(rbt_curr_vel[:, 0], u_smooth)  # always feasible from the current speed
        if u_hist.shape[0] > 0:
            u_hist = jnp.concatenate([u_hist[1:], u_seq[:1].astype(u_hist.dtype)], axis=0)

        info = self.update_diagnostics(eta, wght, u_rollout, u_avg, u_smooth, u_seq, risky)
        return key, u_seq, u_hist, mppi_trajs, info

    def update_diagnostics(self, eta, wght, u_rollout, u_avg, u_smooth, u_seq, risky):
        """How much the limits matter in this solve (all per control: [v, w]).

        rollout_violation_frac   fraction of rollouts that leave the speed limits at some step
        rollout_violation_weight their share of the MPPI weight
        weighted_violation       sum_k w_k * sum_t (amount outside the limits) * dt  [per control]
        avg_excess               largest amount the weighted average leaves the speed limits by
        smoother_change          largest change made by the Savitzky-Golay filter
        clamp_change             largest change made by the final constraints (any step)
        clamp_change_0           change made by the final constraints to the command sent

        Risk (risky = collision probability above risk.sigma_threshold, the hard cost is on):
        risky_frac               fraction of rollouts risky at some step
        risky_weight             their share of the MPPI weight
        risky_frac_step          [T] fraction of rollouts risky at each step
        """
        lo, hi = self.ctrl_limit[:, 0], self.ctrl_limit[:, 1]
        excess = jnp.maximum(u_rollout - hi, 0.0) + jnp.maximum(lo - u_rollout, 0.0)   # [K, T, 2]
        outside = excess > 0.0
        bad = jnp.any(outside, axis=(1, 2))                               # [K]
        return {
            "eta": eta,
            "rollout_violation_frac": jnp.mean(bad),
            "rollout_violation_weight": jnp.sum(jnp.where(bad, wght, 0.0)),
            "weighted_violation": jnp.einsum("k,ktd->d", wght, excess) * self.ctrlTs,
            "avg_excess": jnp.max(jnp.maximum(u_avg - hi, 0.0) + jnp.maximum(lo - u_avg, 0.0), axis=0),
            "smoother_change": jnp.max(jnp.abs(u_smooth - u_avg), axis=0),
            "clamp_change": jnp.max(jnp.abs(u_seq - u_smooth), axis=0),
            "clamp_change_0": jnp.abs(u_seq[0] - u_smooth[0]),
            "risky_frac": jnp.mean(jnp.any(risky, axis=0)),
            "risky_weight": jnp.sum(jnp.where(jnp.any(risky, axis=0), wght, 0.0)),
            "risky_frac_step": jnp.mean(risky, axis=1),
        }

    def update_temperature(self, eta):
        """Adapt the temperature online (https://arxiv.org/pdf/2307.09105): eta is the sum of the
        unnormalised weights, roughly the number of rollouts that count."""
        if not self.is_update_temperature:
            return
        if eta > self.temperature_u_bound:
            self.temperature = 0.8 * self.temperature
        elif eta < self.temperature_l_bound:
            self.temperature = 1.2 * self.temperature

    def get_optimal_seq(self, rbt_state, u_t):
        rbt_state = self.model.dynamics_step(rbt_state, u_t, self.ctrlTs)
        return rbt_state, rbt_state

    @functools.partial(jax.jit, static_argnums=0)
    def plan_collision_probability(self, key, states, obs_mean_t, obs_cov_t, obs_mask_t):
        """Joint collision probability of the planned path at each step [T] (same estimator as
        the cost; states[t] is compared with the prediction at step t, as in the rollouts)."""
        keys = jax.random.split(key, states.shape[0])

        def one(k, s, mean, cov, mask):
            return self.obstacle_critic.collision_probability(s[None], mean, cov, mask, k)[0]

        return jax.vmap(one)(keys, states, obs_mean_t, obs_cov_t, obs_mask_t)

    @functools.partial(jax.jit, static_argnums=0)
    def plan_clearance(self, states, obs_mean_t, obs_mask_t):
        """Distance [T] from the planned path to the nearest predicted person mean, minus the
        robot and person plan radii (inf when nobody is predicted at that step)."""
        d = jnp.linalg.norm(obs_mean_t - states[:, None, :self.dim_euclid], axis=-1)   # [T, N]
        return jnp.min(jnp.where(obs_mask_t, d, jnp.inf), axis=1) - self.robot_r - self.obs_r

    def compute_control(self, rbt_curr_st, rbt_curr_vel, goal_pose, obs_mean, obs_cov, obs_mask):
        """
        :param rbt_curr_st:  [3] x, y, yaw
        :param rbt_curr_vel: [2] last applied (v, w)
        :param goal_pose:    [3] (yaw is ignored when GoalAngleCritic is disabled)
        :param obs_mean: [num_obs, T, 2], obs_cov: [num_obs, T, 2, 2], obs_mask: [num_obs, T] bool
        :return: command [2, 1], planned states [T, 3], rollouts [K, T, 3].
                 Also sets self.info: diagnostics (see update_diagnostics), "temperature",
                 "plan_cp" [T], the collision probability along the planned path, and
                 "plan_clearance" [T] (see plan_clearance).
        """
        self.prepare(rbt_curr_st, rbt_curr_vel, goal_pose, obs_mean, obs_cov, obs_mask)

        self.key, self.u_seqs, self.u_hist, mppi_trajs, info = self.solve(
            self.key, self.temperature, self.rbt_curr_pose, self.rbt_curr_vel,
            self.prev_control_sequence, self.u_hist, self.rbt_goal_pose,
            self.obs_mean_t, self.obs_cov_t, self.obs_mask_t)
        info = {k: np.asarray(v) for k, v in info.items()}
        info["temperature"] = self.temperature       # used in this solve
        self.update_temperature(float(info["eta"]))

        optimal_control_t = self.u_seqs[0, :].reshape((self.dim_ctrl, 1))
        _, X_optimal_seq = jax.lax.scan(self.get_optimal_seq, jnp.asarray(rbt_curr_st), self.u_seqs)

        self.key, cp_key = jax.random.split(self.key)
        info["plan_cp"] = np.asarray(self.plan_collision_probability(
            cp_key, X_optimal_seq, self.obs_mean_t, self.obs_cov_t, self.obs_mask_t))
        info["plan_clearance"] = np.asarray(self.plan_clearance(X_optimal_seq, self.obs_mean_t, self.obs_mask_t))
        self.info = info

        return np.array(optimal_control_t), np.array(X_optimal_seq), np.array(mppi_trajs).transpose(1, 0, 2)

    def compute_weights(self, S: jnp.ndarray, temperature):
        """Softmax weights of the rollouts; eta = sum of the unnormalised weights."""
        rho = jnp.min(S)
        numerator = jnp.exp((-1.0 / temperature) * (S - rho))
        eta = jnp.sum(numerator)
        return numerator / eta, eta

    # =====================================================
    # Rollouts and costs
    # =====================================================
    def make_step_fn(self, rbt_goal_pose):
        # inputs = (u_rollout [T,K,2], obs_mean_t, obs_cov_t, obs_mask_t, risk_discount [T])
        def step_function(carry, inputs):
            rbt_state, cost, key = carry
            u_t, obs_mean_t, obs_cov_t, obs_mask_t, risk_w = inputs
            rbt_state = self.model.batched_dynamics_step(rbt_state, u_t, self.ctrlTs)
            subkey, key = jax.random.split(key, num=2)
            stage, risky = self.batched_stage_cost(rbt_state, u_t, obs_mean_t, obs_cov_t, obs_mask_t,
                                                   rbt_goal_pose, subkey, risk_w)
            return (rbt_state, cost + stage, key), (rbt_state, risky)
        return step_function

    def cal_nominal_mppi_cost(self, key, rbt_curr_pose, rbt_curr_vel, rbt_goal_pose, prev_control_sequence,
                              obs_mean_t, obs_cov_t, obs_mask_t, delta_u):
        """
        Roll out every sample and score it.

        :param rbt_curr_pose: [dim_st, 1]
        :param rbt_curr_vel:  [dim_ctrl, 1]
        :param rbt_goal_pose: [dim_st, 1]
        :param prev_control_sequence: [T, dim_ctrl] warm start
        :param obs_mean_t: [T, N, 2]; obs_cov_t: [T, N, 2, 2]; obs_mask_t: [T, N]
        :param delta_u: [K, T, dim_ctrl] sampled noise
        :return: key, cost [K], rollout controls [K, T, dim_ctrl] (acceleration-limited),
                 rollout states [T, K, dim_st], risky [T, K] (collision probability > threshold)
        """
        subkey, key = jax.random.split(key, 2)

        # Sampled controls = warm start + noise (raw; may break the limits)
        u_seqs = delta_u + prev_control_sequence
        if self.add_emergency_maneuver:
            # last rollout: brake to a stop as fast as the acceleration limit allows
            u_seqs = u_seqs.at[-1].set(0.0)
        rbt_state = jnp.broadcast_to(rbt_curr_pose[None, :, 0], (self.mppi_num_rollouts, self.dim_st))
        rbt_vel = jnp.broadcast_to(rbt_curr_vel[None, :, 0], (self.mppi_num_rollouts, self.dim_ctrl))
        # Rollout velocities: acceleration limit only (nav2 MotionModel::predict); speeds outside
        # the limits are left to the ConstraintCritic
        u_rollout = self.model.limit_acceleration(rbt_vel, u_seqs)

        cost0 = jnp.zeros((self.mppi_num_rollouts,), dtype=jnp.float64)
        init_carry = (rbt_state, cost0, subkey)
        inputs = (u_rollout.transpose(1, 0, 2), obs_mean_t, obs_cov_t, obs_mask_t, self.risk_discount)
        step_fn = self.make_step_fn(rbt_goal_pose=rbt_goal_pose)
        (rbt_state, cost, _), (mppi_trajs, risky) = jax.lax.scan(step_fn, init_carry, inputs)
        cost = cost + self.constraint_critic(u_rollout)
        return key, cost, u_rollout, mppi_trajs, risky

    def batched_stage_cost(self, rbt_state, rbt_ctrl, obs_mean_t, obs_cov_t, obs_mask_t, rbt_goal_pose, key,
                           risk_w=1.0):
        """
        Cost of every rollout at one step (similar to https://arxiv.org/abs/2210.00153, eqs. 3-6).

        :param rbt_state: [K, 3]; rbt_ctrl: [K, 2]
        :param obs_mean_t: [N, 2]; obs_cov_t: [N, 2, 2]; obs_mask_t: [N]
        :param rbt_goal_pose: [dim_st, 1]
        :param risk_w: weight of the risk cost at this step (risk.time_discount^t)
        :return: cost [K], risky [K] (collision probability above risk.sigma_threshold)
        """
        cost_obs, risky = self.obstacle_critic.cost_and_risky(rbt_state, obs_mean_t, obs_cov_t, obs_mask_t,
                                                              rbt_goal_pose, key)
        cost_to_goal = self.goal_critic(rbt_state, rbt_goal_pose)
        cost_to_goal_orient = self.goal_angle_critic(rbt_state, rbt_goal_pose)
        cost_to_prefer_fwd_dir = self.prefer_fwd_critic(rbt_state, rbt_ctrl, rbt_goal_pose)
        cost_to_prefer_allign_angle = self.path_angle_critic(rbt_state, rbt_goal_pose)
        return risk_w * cost_obs + cost_to_prefer_fwd_dir + cost_to_prefer_allign_angle + cost_to_goal + cost_to_goal_orient, risky

    # =====================================================
    # Sampling
    # =====================================================
    def control_pertubations(self, control_mean, control_cov, key):
        """Gaussian control noise [K, T, dim_ctrl], independent over time."""
        key, subkey = jax.random.split(key)
        L = jnp.linalg.cholesky(control_cov)
        eps = jax.random.normal(subkey, (self.mppi_num_rollouts, self.horizon_length, self.dim_ctrl), dtype=jnp.float32)
        return key, eps @ L.T + control_mean[:, 0]

    @functools.partial(jax.jit, static_argnums=0)
    def timeShift(self, ctrl: jnp.array) -> jnp.array:
        return jnp.vstack([ctrl[1:], ctrl[-1]])
