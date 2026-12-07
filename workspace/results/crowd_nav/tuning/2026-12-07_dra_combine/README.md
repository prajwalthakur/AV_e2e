# risk.combine: sum vs union at the tuned DRA defaults (2026-12-07)

First 80 univ episodes, DRA defaults of mppi_config.yaml (noise (0.2, 0.5), temperature 1, threshold
0.2, time discount 0.8, soft 100, hard 50), seeds 0 and 1. Union seed 0 = Step C's
dra_g0.8_soft100_temp1 (same config; first 5 episodes reproduced). Re-run: ./run_all.sh; then
classify_collisions.py on the runs and PYTHONPATH=. python compare.py (summary.txt, classification.txt).

| run | reached | collided | collision steps | median clearance | time vs human | abs dw | not-passive events (episodes) | passive events |
|---|---|---|---|---|---|---|---|---|
| vanilla seed 0 | 93.8% | 40.0% | 2.79 | +0.100 | 0.80 | 1.24 | 13 (12) | 32 |
| vanilla seed 1 | 87.5% | 45.0% | 3.75 | +0.086 | 0.82 | 1.21 | 10 (7) | 42 |
| union seed 0 | 98.8% | 40.0% | 1.76 | +0.081 | 0.65 | 1.18 | 21 (19) | 20 |
| union seed 1 | 98.8% | 48.8% | 1.93 | +0.015 | 0.68 | 1.17 | 22 (20) | 26 |
| sum seed 0 | 95.0% | 46.3% | 2.98 | +0.068 | 0.69 | 1.19 | 18 (17) | 38 |
| sum seed 1 | 97.5% | 45.0% | 2.25 | +0.036 | 0.70 | 1.18 | 25 (21) | 26 |

Sum minus union, paired on the same seed: collision steps +1.21 [+0.30, +2.30] (seed 0) and +0.33
[-0.34, +1.06] (seed 1); time vs human +0.04 (both significant, slower); collided +6.2 / -3.7 points,
reached -3.7 / -1.3 points, clearance and smoothness: not significant. Not-passive collisions 18 / 25
vs 21 / 22: no change. Eta median 1.12 for both.

Collision categories: only passive vs not-passive is comparable between sum and union runs (it uses
the robot's speed and heading only). trapped / accepted use the risky-rollout share, which in sum runs
counts sum > 0.2, so those counts in classification.txt are not comparable with the union runs.

Conclusion (at the union-tuned weights; the sum was not retuned): the sum does not reduce collisions where DRA drives into someone, and it is slower with
more collision steps (on seed 0 mostly passive: people walking into a hesitating robot). Union stays
the default. The tuned union config holds on seed 1 against vanilla: collision steps -1.83, reached
+11.3 points, time -0.16 (all significant); collided, clearance, smoothness not significantly different.
