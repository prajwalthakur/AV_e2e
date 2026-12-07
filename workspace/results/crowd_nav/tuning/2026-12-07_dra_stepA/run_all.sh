#!/usr/bin/env bash
# Step A, larger hard risk weight: hard weight 500 / 2000 / 10000 at
# threshold 0.2, first 80 univ episodes, noise (0.2, 0.5). Compared with Step 1's dra_thr0.2
# (hard 50) and vanilla_base.
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_dra_stepA
NOISE="--set sampling.std.v=0.2 --set sampling.std.w=0.5 --set risk.sigma_threshold=0.2"
run() { name=$1; shift; python -m scenarios.crowd_nav.utils.close_loop --planner dra --episodes 0:80 --out $OUT/$name "$@" > $OUT/$name.log 2>&1; }
export -f run; export OUT
cat <<LIST | xargs -P 3 -L 1 bash -c 'run "$@"' _
dra_thr0.2_hard500 $NOISE --set risk.obs_weights.hard=500
dra_thr0.2_hard2000 $NOISE --set risk.obs_weights.hard=2000
dra_thr0.2_hard10000 $NOISE --set risk.obs_weights.hard=10000
LIST
echo done
