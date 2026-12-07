# Filter window / clamp_raw_controls / ConstraintCritic weight sweep (2026-12-07)

39 univ episodes (every 5th of 195), Trajectron++ (univ_base) predictions, same noise per
episode in every setting (paired). Runner: `tune_closed_loop.py` (scratch, not close_loop.py),
`run_all.sh`; summary: `python analyze.py` (output in `summary.txt`).
File names: `<planner>_w<window, 0 = filter off>_cr<clamp_raw_controls>_cw<constraint weight>`.

Findings
- clamp_raw_controls true: the final clamp almost stops acting (command change at step 0:
  v 0.33 -> 0.05 m/s, w 0.16 -> 0.01 rad/s, DRA w5), steps at the acceleration limit 65% -> 18%
  (vanilla 48% -> 7%), |dw/dt| -0.44 rad/s^2; no significant change in collisions or success.
- ConstraintCritic weight 20 / 100: almost no effect (weight share of out-of-limit rollouts
  0.96 -> 0.90 at 100). Nearly every rollout leaves the speed limits because the sampling std
  (v_max/1.5 = 0.8 m/s, w 1.0 rad/s) is large compared with the 0-1.2 m/s range.
- Window 7 vs 5: smoother (|dw/dt| -0.27..-0.36 rad/s^2), DRA success +10-13 points
  (CI lower bound ~0), vanilla -3 points; collision steps trend higher with 7 in all three
  pairs (CIs include 0). Filter vs off: much smoother, outcomes not clearly different.
- Overall: DRA collides in ~50% of episodes, vanilla in ~40%; DRA plans keep a max collision
  probability of ~0.3. Risk weights / temperature not tuned yet.
