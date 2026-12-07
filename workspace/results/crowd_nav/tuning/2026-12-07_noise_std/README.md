# Sampling-noise sweep (2026-12-07)

Same 39 univ episodes and setup as ../2026-12-07_filter_constraints, with window 5,
clamp_raw_controls true, ConstraintCritic weight 4, num_obs 32. Settings: sampling.std
v in {0.2, 0.4, 0.8} m/s x w in {0.5, 1.0} rad/s, both planners. `python analyze.py`
(output in summary.txt); differences are paired, vs the old std (0.8, 1.0).

Findings
- Smoothness: w std 0.5 is clearly smoother (|dw/dt| -0.25..-0.37 rad/s^2, both planners);
  smaller v std cuts |dv/dt| and steps at the acceleration limit.
- DRA (0.2, 0.5): collided 41% vs 54%, collision steps 1.36 vs 1.64, median min clearance
  +0.06 vs -0.02 m, success 90% vs 85%; none significant on 39 episodes (CIs include 0).
- Vanilla: w 0.5 smoother but collision steps trend higher (+0.67..+0.87, n.s.); best
  collision numbers at (0.4, 1.0) (36% collided, 1.41 steps), also n.s.
- "Rollouts outside the limits" stays ~92% at any std: the plan sits at a speed limit in
  ~36% of steps (v = 1.2: 22-24%, v = 0: 13-14%), so almost every rollout crosses one somewhere.
  The weighted violation does scale with the std (v: 0.17 at 0.2 vs 0.52 at 0.8). With
  clamp_raw_controls true the final clamp changes the command by only 0.03-0.06 m/s.
- Solve times (~110-125 ms) were measured with 4 runs sharing the GPU.
