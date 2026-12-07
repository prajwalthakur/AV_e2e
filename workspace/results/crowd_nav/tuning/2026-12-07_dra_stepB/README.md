# DRA option B: risk.time_discount with soft weights (2026-12-07)

First 80 univ episodes, noise (0.2, 0.5), threshold 0.2, hard 50; compared with Step 1's dra_thr0.2
(no discount) and vanilla_base. Re-run: ./run_all.sh; compare: PYTHONPATH=. python compare.py
(summary.txt); categories: classification.txt.

| run | reached | collided | collision steps | median clearance | time vs human |
|---|---|---|---|---|---|
| vanilla baseline | 93.8% | 40.0% | 2.79 | +0.100 | 0.80 |
| DRA thr 0.2 (no discount) | 92.5% | 47.5% | 2.21 | +0.008 | 0.78 |
| gamma 0.8, soft 100 | 97.5% | 38.8% | 1.63 * | +0.092 | 0.66 * |
| gamma 0.9, soft 1 | 98.8% * | 48.8% | 2.33 | +0.007 * | 0.65 * |
| gamma 0.9, soft 20 | 97.5% | 50.0% | 2.11 | +0.003 | 0.70 * |
| gamma 0.9, soft 100 | 83.8% * | 52.5% * | 2.80 | -0.013 | 0.75 |

\* = paired 95% CI against vanilla excludes 0.

- gamma 0.8 + soft 100 is the first DRA setting at least as good as vanilla on every outcome:
  collision steps -1.16 [-2.46, -0.16] and time -0.14 [-0.20, -0.09] significantly better; reached,
  collided, clearance not significantly different. Collisions not passive: 21 events (vanilla 13,
  DRA thr 0.2 33).
- gamma 0.9 + soft 100 is much worse (froze: 84% reached). The result is sensitive, and the MPPI
  average is still one rollout (eta median 1.00, < 1.5 in 92-93% of solves), so the outcome may be
  partly luck of the samples: check with another seed and neighbouring settings before adopting it.
- DRA is still less smooth than vanilla (abs dw +0.06 to +0.09).
