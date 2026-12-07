# Reverse driving (2026-12-07)

Robot minimum speed −0.3 m/s (sim and planner, via `close_loop --set robot.control_limit=...`),
PreferForwardCritic on (nav2 weight 5, ~0.3 per reversing step). Planner configs otherwise
unchanged: DRA = current defaults (union), vanilla = baseline. Seed 0, first 80 univ episodes,
paired against the forward-only runs `dra_stepC/dra_g0.8_soft100_temp1` and `dra_step1/vanilla_base`.
Run: `run_all.sh`; tables: `compare.py` -> `summary.txt`.

| run | reached | collided | coll. steps | robot-driven ev. | steps v<0 | episodes with v<0 | time vs human |
|---|---|---|---|---|---|---|---|
| vanilla fwd | 93.8% | 40.0% | 2.79 | 7 | 0 | 0 | 0.80 |
| vanilla rev | 88.7% | 32.5% | 1.48 | 2 | 12.0% | 49% | 0.79 |
| DRA fwd | 98.8% | 40.0% | 1.76 | 13 | 0 | 0 | 0.65 |
| DRA rev | 96.3% | 33.8% | 1.36 | 8 | 5.7% | 35% | 0.67 |

- Reverse helps both planners: collision steps −1.31 (vanilla) and −0.40 (DRA), min clearance
  +0.04 m (all significant); episodes with a collision −7.5 / −6.3 points (borderline).
- Cost: goal-reaching −5.0 / −2.5 points (not significant); DRA +0.03 slower (significant).
- Vanilla uses reverse much more (std 0.8 noise; 12% of steps, ~2 s stretches) than DRA
  (std 0.2; 6%, ~0.9 s). Collisions starting while the robot is stopped: vanilla 25 -> 12, DRA 13 -> 10.
- With reverse on both, DRA vs vanilla: reached +7.5 points (sig.), time −0.13 (sig.), collision
  steps and collided now equal; robot-driven events still higher for DRA (8 vs 2, +0.075/episode, sig.).

**Now the default (2026-12-07):** `robot_config.yaml` v limits [-0.3, 1.2] and PreferForwardCritic
enabled in both planner configs; a default run reproduces `dra_rev` / `vanilla_rev` (checked on
episode 13 with `render_compare.py`). Forward-only runs before this date used v_min = 0.
