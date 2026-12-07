# Vanilla MPPI with DRA's sampling settings (2026-12-07)

Question: are DRA's gains from its risk cost, or from its sampling settings? Vanilla run with DRA's
noise std (0.2, 0.5) and temperature 1 (`--set`, config file unchanged); everything else as in
vanilla_mppi_config.yaml. Reverse on, seed 0, first 80 univ episodes, paired with
`2026-12-07_reverse/{vanilla_rev, dra_rev}`. Run: `run_all.sh`; tables: `compare.py` -> `summary.txt`.

| run | reached | collided | coll. steps | min clearance (median) | time vs human | robot-driven ev. |
|---|---|---|---|---|---|---|
| vanilla, std (0.8, 1.0), λ 5 (baseline) | 88.7% | 32.5% | 1.48 | +0.14 m | 0.79 | 2 |
| vanilla, std (0.2, 0.5), λ 1 (DRA's) | 85.0% | 50.0% | 2.96 | −0.01 m | 0.85 | 6 |
| DRA, std (0.2, 0.5), λ 1 | 96.3% | 33.8% | 1.36 | +0.11 m | 0.67 | 8 |

- DRA's sampling makes vanilla worse: collided +17.5 points, collision steps +1.5, clearance −0.10 m,
  slower (+0.05), all significant; goal-reaching −3.7 points (not significant).
- At the same sampling, DRA beats vanilla on everything except robot-driven collisions (8 vs 6, not
  significant): reached +11.3 points, collided −16.3 points, collision steps −1.6, time −0.18.
- So DRA's advantage comes from its risk cost, not from the narrower sampling; vanilla's distance cost
  needs its wide noise and high temperature to keep away from people.
