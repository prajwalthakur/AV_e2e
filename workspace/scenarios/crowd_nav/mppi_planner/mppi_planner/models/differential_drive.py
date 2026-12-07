#!/usr/bin/env python3
import jax
import jax.numpy as jnp
import functools

class DifferentialDrive:
    def __init__(self, cfg):
        self.euclid_dim =  cfg["dim_euclid"]
        self.control_limit = jnp.asarray(cfg["control_limit"])
        min_lin_acc_limit = float(cfg["min_acceleration"]["linear"])
        min_ang_acc_limit = float(cfg["min_acceleration"]["angular"])
        max_lin_acc_limit = float(cfg["max_acceleration"]["linear"])
        max_ang_acc_limit = float(cfg["max_acceleration"]["angular"])
        self.acceleration_limit  = jnp.asarray([[min_lin_acc_limit,max_lin_acc_limit],
                                                [min_ang_acc_limit,max_ang_acc_limit]
                                                ])
        self.dt = float(cfg["dt"])
        self.min_delta_vx =  self.dt*min_lin_acc_limit
        self.max_delta_vx =  self.dt*max_lin_acc_limit
        self.min_delta_ang = self.dt*min_ang_acc_limit
        self.max_delta_ang = self.dt*max_ang_acc_limit
        self.delta = jnp.asarray([[self.min_delta_vx,self.max_delta_vx],
                                  [self.min_delta_ang,self.max_delta_ang]
                                  ])

    # -----------------------------------------------------------------
    # Velocity limits, adapted from nav2_mppi_controller
    #   accel_step / limit_acceleration : MotionModel::predict (accel limit only, rollouts)
    #   constrain_step / apply_constraints : Optimizer::applyControlSequenceConstraints
    #       (speed clamp, then accel clamp w.r.t. the previous step; used for the
    #        planner's output and by the simulator)
    # dt is both the controller period and the model step here, so step 0 uses the same
    # delta as the others (nav2 uses controller_period for step 0).
    # -----------------------------------------------------------------
    def accel_step(self, prev_u, cmd_u):
        """Acceleration limit of one step (nav2 clampVelocityByAccel).

        :param prev_u: [..., 2] previous (v, w)
        :param cmd_u:  [..., 2] requested (v, w)
        :return:       [..., 2] reachable (v, w)
        """
        prev_vx, prev_wz = prev_u[..., 0], prev_u[..., 1]
        # linear: the bounds depend on the direction of motion (braking vs accelerating)
        lower_vx = jnp.where(prev_vx > 0.0, prev_vx + self.min_delta_vx, prev_vx - self.max_delta_vx)
        upper_vx = jnp.where(prev_vx > 0.0, prev_vx + self.max_delta_vx, prev_vx - self.min_delta_vx)
        new_vx = jnp.clip(cmd_u[..., 0], lower_vx, upper_vx)
        # angular: symmetric
        new_wz = jnp.clip(cmd_u[..., 1], prev_wz - self.max_delta_ang, prev_wz + self.max_delta_ang)
        return jnp.stack([new_vx, new_wz], axis=-1)

    def constrain_step(self, prev_u, cmd_u):
        """Speed limits, then the acceleration limit. If prev_u is within the speed limits the
        result is too (it lies between two in-limit values), so this order never breaks either."""
        cmd_u = jnp.clip(cmd_u, self.control_limit[:, 0], self.control_limit[:, 1])
        return self.accel_step(prev_u, cmd_u)

    def _scan_limit(self, step_fn, u0, seq):
        """Apply step_fn along the time axis of seq [..., T, 2], starting from u0 [..., 2]."""
        def body(prev, cmd):
            u = step_fn(prev, cmd)
            return u, u
        _, out = jax.lax.scan(body, u0, jnp.moveaxis(seq, -2, 0))
        return jnp.moveaxis(out, 0, -2)

    @functools.partial(jax.jit, static_argnums=0)
    def limit_acceleration(self, u0, seq):
        """Rollout velocities (nav2 MotionModel::predict): acceleration limit only, no speed clamp
        (out-of-limit speeds are scored by the ConstraintCritic).

        :param u0:  [K, 2] current (v, w), one per rollout
        :param seq: [K, T, 2] sampled controls
        :return:    [K, T, 2]
        """
        return self._scan_limit(self.accel_step, u0, seq)

    @functools.partial(jax.jit, static_argnums=0)
    def apply_constraints(self, u0, seq):
        """Make a control sequence feasible (nav2 applyControlSequenceConstraints): per step,
        speed clamp, then acceleration clamp w.r.t. the previous step (step 0 w.r.t. u0).

        :param u0:  [..., 2] current (v, w); must be within the speed limits
        :param seq: [..., T, 2]
        :return:    [..., T, 2], every step within the speed and acceleration limits
        """
        return self._scan_limit(self.constrain_step, u0, seq)

    @functools.partial(jax.jit, static_argnums=0)
    def batched_dynamics_step(self,st, ut, dt):
        v = ut[:, 0]
        w = ut[:, 1]
        theta = st[:, 2]

        dx = v * jnp.cos(theta)
        dy = v * jnp.sin(theta)

        Xdot = jnp.stack((dx, dy, w), axis=1)
        return st + Xdot * dt
    
    @functools.partial(jax.jit, static_argnums=0)
    def dynamics_step(self,st, ut, dt):
        v = ut[0]
        w = ut[1]
        theta = st[2]

        dx = v * jnp.cos(theta)
        dy = v * jnp.sin(theta)
        Xdot = jnp.array([dx, dy, w])
        return st + Xdot * dt  