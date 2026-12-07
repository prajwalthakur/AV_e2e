# DRA Step 1: risk-cost weights (2026-12-07)

First 80 univ episodes, Trajectron++, paired with Step 0 (DRA, noise (0.2, 0.5)) and the
unchanged vanilla baseline. Re-run: ./run_all.sh; compare: PYTHONPATH=. python compare.py
(summary.txt); collision categories: ../2026-12-07_dra_step0/classify_collisions.py (classification.txt).

| run | reached | collided | at-fault events (episodes) | passive events | time vs human |
|---|---|---|---|---|---|
| vanilla baseline | 94% | 40% | 13 (12) | 32 | 0.80 |
| DRA step 0 (soft 1, hard 50, thr 0.05) | 89% | 50% | 36 (27) | 23 | 0.86 |
| thr 0.2 | 92% | 48% | 33 (24) | 20 | 0.78 |
| soft 20 | 76% | 49% | 32 (26) | 27 | 0.85 |
| soft 100 | 64% | 52% | 33 (26) | 34 | 0.92 |
| soft 100 + hard 200 | 57% | 51% | | | 0.93 |
| soft 20 + goal 4 | 72% | 46% | | | 0.93 |
| soft 20 + thr 0.2 | 88% | 61% | | | 0.80 |

at-fault = not passive (robot moving >= 0.1 m/s towards the person at the onset).

Findings:
- A larger soft weight makes DRA timid (reaches the goal 12-31 points less, significant) without
  fewer collisions: it stops more, and replay people (who do not react) walk into it (passive up).
- thr 0.2 is the only change that does not hurt: faster (-0.09 time, significant), smoother,
  at-fault 33 vs 36 events (n.s.). Saturation (every rollout risky) drops from 52% to 32% of solves.
- Vanilla's collisions are mostly passive (32 of 45 events, 191 of 223 steps, robot speed 0.14 m/s):
  it stops and gets walked into. At-fault: vanilla 13 events in 12 episodes vs DRA 32-36 in 24-27.
  That is the real gap.
- DRA's at-fault collisions are mostly "trapped": every rollout already risky when the risk is first
  seen (3+ s before). With P bounded by 1 and the hard term a step, all rollouts cost the same and
  the goal cost decides; vanilla's per-person, per-step 10000 wall keeps ranking them.
