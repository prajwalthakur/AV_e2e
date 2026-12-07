#!/usr/bin/env bash
# Robustness of Step B's best setting (gamma 0.8, soft 100): another seed, neighbouring settings,
# temperature. First 80 univ episodes; DRA: noise (0.2, 0.5), threshold 0.2, hard 50.
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_dra_stepC
BASE="--set sampling.std.v=0.2 --set sampling.std.w=0.5 --set risk.sigma_threshold=0.2"
run() { name=$1; shift; python -m scenarios.crowd_nav.utils.close_loop --episodes 0:80 --out $OUT/$name "$@" > $OUT/$name.log 2>&1; }
export -f run; export OUT
cat <<LIST | xargs -P 4 -L 1 bash -c 'run "$@"' _
vanilla_base_seed1 --planner vanilla --seed 1
dra_g0.8_soft100_seed1 --planner dra --seed 1 $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=100
dra_g0.7_soft100 --planner dra $BASE --set risk.time_discount=0.7 --set risk.obs_weights.soft=100
dra_g0.8_soft50 --planner dra $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=50
dra_g0.8_soft200 --planner dra $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=200
dra_g0.8_soft100_temp1 --planner dra $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=100 --set sampling.temperature=1.0
dra_g0.8_soft100_temp5 --planner dra $BASE --set risk.time_discount=0.8 --set risk.obs_weights.soft=100 --set sampling.temperature=5.0
LIST
echo done
