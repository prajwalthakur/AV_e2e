#!/usr/bin/env bash
# risk.combine: sum vs union at the tuned DRA settings (mppi_config.yaml), first 80 univ
# episodes, seeds 0 and 1. Union seed 0 = Step C's dra_g0.8_soft100_temp1 (same config, reproduced).
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_dra_combine
run() { name=$1; shift; python -m scenarios.crowd_nav.utils.close_loop --planner dra --episodes 0:80 --out $OUT/$name "$@" > $OUT/$name.log 2>&1; }
export -f run; export OUT
cat <<LIST | xargs -P 3 -L 1 bash -c 'run "$@"' _
dra_sum --set risk.combine=sum
dra_sum_seed1 --seed 1 --set risk.combine=sum
dra_union_seed1 --seed 1
LIST
echo done
