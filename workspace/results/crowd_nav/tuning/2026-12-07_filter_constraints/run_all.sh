#!/usr/bin/env bash
# Sweep: planner, SG window (0 = off), clamp_raw_controls, ConstraintCritic weight. 39 episodes (stride 5).
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_filter_constraints
run() { PYTHONPATH=. python $OUT/tune_closed_loop.py --planner $1 --window $2 --clamp-raw $3 --constraint-weight $4 --stride 5 \
        --out $OUT/$1_w$2_cr$3_cw$4.json > $OUT/$1_w$2_cr$3_cw$4.log 2>&1; }
export -f run; export OUT
printf '%s\n' \
  "dra 5 0 4" "dra 7 0 4" "dra 0 0 4" "dra 5 1 4" \
  "dra 7 1 4" "dra 0 1 4" "dra 5 0 20" "dra 5 0 100" \
  "vanilla 5 0 4" "vanilla 7 0 4" "vanilla 0 0 4" "vanilla 5 1 4" \
  | xargs -P 4 -L 1 bash -c 'run $0 $1 $2 $3'
echo done
