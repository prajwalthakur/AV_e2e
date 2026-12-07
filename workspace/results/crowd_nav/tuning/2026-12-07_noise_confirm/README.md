# Noise-std confirmation (2026-12-07)

All 195 univ episodes, Trajectron++ predictions, window 5, clamp_raw_controls true, ConstraintCritic
weight 4, num_obs 48. Same per-episode noise in every run (paired). Full tables: summary.txt.
Re-run: ./run_all.sh, then PYTHONPATH=. python analyze.py (from the project root).

| setting | reached | collided | collision steps | median min clearance | abs dw |
|---|---|---|---|---|---|
| DRA (0.2, 0.5) | 88.7% | 48.7% | 2.13 | +0.015 m | 1.35 |
| DRA (0.8, 1.0) | 88.2% | 51.8% | 2.24 | -0.017 m | 1.64 |
| vanilla (0.4, 1.0) | 89.7% | 33.8% | 2.11 | +0.119 m | 1.11 |
| vanilla (0.8, 1.0) | 95.9% | 33.3% | 1.80 | +0.143 m | 1.22 |

- DRA (0.2, 0.5) vs (0.8, 1.0): much smoother (abs dw -0.29 [-0.32, -0.26]); safety and success
  not significantly different. Chosen for DRA tuning.
- vanilla (0.4, 1.0) vs (0.8, 1.0): smoother but reaches the goal less (-6.2 points [-10.3, -2.6]).
  Vanilla is the fixed baseline: it keeps (0.8, 1.0).
- DRA vs vanilla baseline: DRA collides in 49% of episodes vs 33%, reaches 89% vs 96%, and keeps
  less clearance. DRA tuning (results/crowd_nav/tuning/2026-12-07_dra_step0/) starts from here.
