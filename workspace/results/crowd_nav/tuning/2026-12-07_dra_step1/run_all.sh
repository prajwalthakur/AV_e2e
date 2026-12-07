#!/usr/bin/env bash
# DRA Step 1 screening: risk-cost weights on the first 80 univ episodes (paired with Step 0,
# results/crowd_nav/tuning/2026-12-07_dra_step0/dra_sv0.2_sw0.5). All DRA runs use noise (0.2, 0.5).
# The vanilla baseline runs unchanged (its own config).
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_dra_step1
NOISE="--set sampling.std.v=0.2 --set sampling.std.w=0.5"
run() { name=$1; shift; python -m scenarios.crowd_nav.utils.close_loop --episodes 0:80 --out $OUT/$name "$@" > $OUT/$name.log 2>&1; }
export -f run; export OUT
cat <<LIST | xargs -P 4 -L 1 bash -c 'run "$@"' _
vanilla_base --planner vanilla
dra_soft20 --planner dra $NOISE --set risk.obs_weights.soft=20
dra_soft100 --planner dra $NOISE --set risk.obs_weights.soft=100
dra_thr0.2 --planner dra $NOISE --set risk.sigma_threshold=0.2
dra_soft20_thr0.2 --planner dra $NOISE --set risk.obs_weights.soft=20 --set risk.sigma_threshold=0.2
dra_soft100_hard200 --planner dra $NOISE --set risk.obs_weights.soft=100 --set risk.obs_weights.hard=200
dra_soft20_goal4 --planner dra $NOISE --set risk.obs_weights.soft=20 --set critics.GoalCritic.cost_weight=4
LIST
echo done
