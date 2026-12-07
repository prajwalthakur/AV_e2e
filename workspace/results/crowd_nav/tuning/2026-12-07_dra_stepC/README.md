# DRA robustness of option B's best setting (2026-12-07)

First 80 univ episodes. DRA: noise (0.2, 0.5), threshold 0.2, hard 50 (+ settings below). Paired
comparisons: compare.py (summary.txt); collision categories: classification.txt.

| run | reached | collided | collision steps | median clearance | time vs human | abs dw | not-passive events (episodes) | eta median |
|---|---|---|---|---|---|---|---|---|
| vanilla seed 0 | 93.8% | 40.0% | 2.79 | +0.100 | 0.80 | 1.24 | 13 (12) | 1.5 |
| vanilla seed 1 | 87.5% | 45.0% | 3.75 | +0.086 | 0.82 | 1.21 | 10 (7) | |
| g0.8 soft100 seed 0 | 97.5% | 38.8% | 1.63 | +0.092 | 0.66 | 1.32 | 21 (19) | 1.00 |
| g0.8 soft100 seed 1 | 98.8% | 45.0% | 1.84 | +0.042 | 0.68 | 1.32 | 28 (24) | |
| g0.7 soft100 | 100% | 45.0% | 1.90 | +0.089 | 0.63 | 1.33 | 25 (22) | |
| g0.8 soft50 | 98.8% | 43.8% | 2.00 | +0.083 | 0.63 | 1.30 | 29 (25) | |
| g0.8 soft200 | 97.5% | 40.0% | 2.06 | +0.065 | 0.75 | 1.32 | 21 (17) | 1.00 |
| **g0.8 soft100 temperature 1** | 98.8% | 40.0% | 1.76 | +0.081 | 0.65 | **1.18** | 21 (19) | 1.14 |
| g0.8 soft100 temperature 5 | 96.3% | 52.5% | 2.36 | -0.013 | 0.69 | 0.76 | 34 (27) | 4.6 |

Findings:
- g0.8 soft100 holds on another seed: against vanilla (same seed) collision steps -1.91 [-3.39, -0.64],
  reached +11.3 points, time -0.15, all significant; collided equal.
- Neighbours (g0.7, soft 50, soft 200) behave similarly; none is better than g0.8 soft100.
- Temperature 1 keeps the outcomes of temperature 0.2 and removes DRA's smoothness deficit (abs dw
  -0.14 vs temperature 0.2, significant; vs vanilla -0.06, n.s.). Against vanilla: collided equal,
  collision steps -1.03 *, reached +5.0 points *, time -0.15 *. Best DRA setting so far.
- Temperature 5 averages too much (eta 4.6): much smoother but collides more (+13.8 points vs
  temperature 0.2, significant).
- Remaining gap: collisions where the robot moves into someone. DRA 21-29 events vs vanilla 10-13.
  DRA's lower collision-step count comes from fewer passive collisions (it keeps moving instead of
  stopping in the crowd).
- Seed-to-seed spread of vanilla alone: reached 94% vs 88%, collision steps 2.79 vs 3.75 (significant).
