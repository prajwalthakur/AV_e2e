# Who closed the gap? Collisions re-split by closing speed (2026-12-07)

CPU only, from saved runs (first 80 univ episodes). Re-run: PYTHONPATH=. python fault_split.py
(summary.txt; per-event CSVs <run>_events.csv).

Rule: at the collision onset, along the robot-person line, robot closing speed v_r (robot velocity
toward the person) and person closing speed v_p (person displacement over the last 0.4 s, toward the
robot). Robot-driven: v_r > 0 and v_r > v_p. The old rule ("not passive") counted every event with
robot speed >= 0.1 m/s and v_r > 0.

| run | collision events | old rule: robot | robot-driven events (episodes, steps) | person-driven |
|---|---|---|---|---|
| vanilla seed 0 | 45 | 13 | 7 (6, 17) | 38 |
| vanilla seed 1 | 52 | 10 | 4 (3, 10) | 48 |
| DRA tuned, seed 0 | 41 | 21 | 13 (13, 38) | 28 |
| DRA tuned, seed 1 | 48 | 22 | 14 (13, 40) | 34 |
| DRA before tuning (step 0) | 59 | 36 | 23 (20, 77) | 36 |

DRA - vanilla, robot-driven events per episode (paired, same seed): seed 0 +0.075 [-0.025, +0.175],
seed 1 +0.125 [+0.025, +0.237]; episodes with one: +0.087 [0.000, +0.188], +0.125 [+0.037, +0.212].

Findings:
- The gap is real, not a definition effect: the stricter rule removes about 40% of the old count for
  both planners, and DRA still has about 2-3x vanilla's robot-driven collisions (13-14 vs 4-7).
- The two kinds differ. Vanilla's robot-driven collisions are with moving people (median 0.56-0.61 m/s,
  0-14% under 0.3 m/s) while it drives at 1.2 m/s. DRA's are with slow or standing people (median
  0.21-0.42 m/s, 46-71% under 0.3 m/s) at about 1.0-1.1 m/s, and the planner saw them (8 trapped,
  4 accepted, 2 late per seed; plan collision probability 1.0 at the last solve).
- Tuning already halved DRA's robot-driven collisions (23 -> 13-14).
