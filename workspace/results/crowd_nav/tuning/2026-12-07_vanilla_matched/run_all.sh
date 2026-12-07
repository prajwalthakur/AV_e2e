#!/usr/bin/env bash
# Vanilla MPPI with DRA's sampling settings (noise std (0.2, 0.5), temperature 1), everything else
# as in vanilla_mppi_config.yaml (reverse on). Seed 0, first 80 univ episodes.
# Compare with 2026-12-07_reverse/{vanilla_rev, dra_rev} (same robot, same seeds).
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_vanilla_matched
python -m scenarios.crowd_nav.utils.close_loop --planner vanilla --episodes 0:80 --out $OUT/vanilla_sv0.2_sw0.5_temp1 \
  --set sampling.std.v=0.2 --set sampling.std.w=0.5 --set sampling.temperature=1.0 > $OUT/vanilla_sv0.2_sw0.5_temp1.log 2>&1
echo done
