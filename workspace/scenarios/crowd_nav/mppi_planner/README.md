# MPPI planners (JAX)

Plain Python package used by the crowd-navigation scenario (`scenarios/crowd_nav/`).
Import as `scenarios.crowd_nav.mppi_planner.mppi_planner...`.

| Module | Contents |
|---|---|
| `dyn_risk_mppi/dyn_risk_mppi_class.py` | DRA-MPPI (arXiv 2506.21205): collision-probability risk cost |
| `vanilla_mppi/mppi_class.py` | MPPI with a distance-based obstacle cost |
| `critics/` | cost terms (goal, goal angle, path angle, prefer forward, obstacles, dynamic-obstacle risk, speed-limit constraint) |
| `models/differential_drive.py` | unicycle model and its speed / acceleration limits, also used by the simulator as the robot |
| `smoother/trajectory_smoother.py` | Savitzky-Golay filter of the control sequence, padded with the sent-command history |

Both planners take, per solve, the robot state and last command, the goal, and per-step
predictions of N people over the H-step horizon: means `[N, H, 2]`, covariances
`[N, H, 2, 2]` and a mask `[N, H]` (`compute_control`).

Each solve follows nav2_mppi_controller (`project_docs/nav2_mppi_controller`):
sample -> rollouts with the acceleration limit only -> critics, including `ConstraintCritic`
for speeds outside the limits -> weighted average (`mppi.clamp_raw_controls`) -> Savitzky-Golay
filter -> `DifferentialDrive.apply_constraints` (speed clamp, then acceleration clamp, per step).
The returned sequence is therefore always feasible from the current speed.
After `compute_control`, `planner.info` holds diagnostics of that solve: how much the limits
mattered (`rollout_violation_*`, `weighted_violation`, `avg_excess`, `smoother_change`,
`clamp_change`, `clamp_change_0`), `eta`, `temperature`, `plan_clearance` [H] and, for DRA,
`plan_cp` [H], the collision probability along the planned path.

Settings: `scenarios/crowd_nav/config/` (`mppi_config.yaml` or `vanilla_mppi_config.yaml`,
which import `robot_config.yaml` and `common_params.yaml`), loaded with
`scenarios/crowd_nav/config/config_loader.load_config`. Call
`scenarios/crowd_nav/config/jax_setup.configure_jax` once at program start.

Originally a ROS 2 package (PlannerSandbox); the ROS nodes, launch, package, Gazebo and RViz
files were removed on 2026-12-07. The original is on GitHub.
