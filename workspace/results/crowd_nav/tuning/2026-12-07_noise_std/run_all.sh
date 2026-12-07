#!/usr/bin/env bash
# Sampling-noise sweep: std v x std w, both planners; window 5, clamp_raw_controls true, constraint weight 4.
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_noise_std
run() { PYTHONPATH=. python $OUT/tune_closed_loop.py --planner $1 --window 5 --clamp-raw 1 --constraint-weight 4 \
        --std-v $2 --std-w $3 --stride 5 --out $OUT/$1_sv$2_sw$3.json > $OUT/$1_sv$2_sw$3.log 2>&1; }
export -f run; export OUT
for p in dra vanilla; do for v in 0.2 0.4 0.8; do for w in 0.5 1.0; do echo "$p $v $w"; done; done; done \
  | xargs -P 4 -L 1 bash -c 'run $0 $1 $2'
echo done
