#!/usr/bin/env bash
# Step B, discounted future risk: risk.time_discount with soft weights,
# threshold 0.2, hard 50, first 80 univ episodes, noise (0.2, 0.5). Compared with Step 1's
# dra_thr0.2 (no discount) and vanilla_base.
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_dra_stepB
BASE="--set sampling.std.v=0.2 --set sampling.std.w=0.5 --set risk.sigma_threshold=0.2"
run() { name=$1; shift; python -m scenarios.crowd_nav.utils.close_loop --planner dra --episodes 0:80 --out $OUT/$name "$@" > $OUT/$name.log 2>&1; }
export -f run; export OUT
cat <<LIST | xargs -P 4 -L 1 bash -c 'run "$@"' _
dra_g0.9_soft1 $BASE --set risk.time_discount=0.9
dra_g0.9_soft20 $BASE --set risk.time_discount=0.9 --set risk.obs_weights.soft=20
dra_g0.9_soft100 $BASE --set risk.time_discount=0.9 --set risk.obs_weights.soft=100
dra_g0.8_soft100 $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=100
LIST
echo done
