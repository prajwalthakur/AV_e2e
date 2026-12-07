#!/usr/bin/env bash
# Confirmation of the noise sweep on all 195 univ episodes: window 5, clamp_raw_controls true,
# constraint weight 4, num_obs 48 (config). DRA (0.2, 0.5) and vanilla (0.4, 1.0) vs baseline (0.8, 1.0).
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_noise_confirm
run() { PYTHONPATH=. python $OUT/tune_closed_loop.py --planner $1 --window 5 --clamp-raw 1 --constraint-weight 4 \
        --std-v $2 --std-w $3 --stride 1 --out $OUT/$1_sv$2_sw$3.json > $OUT/$1_sv$2_sw$3.log 2>&1; }
export -f run; export OUT
printf "dra 0.2 0.5\ndra 0.8 1.0\nvanilla 0.4 1.0\nvanilla 0.8 1.0\n" | xargs -P 4 -L 1 bash -c 'run $0 $1 $2'
echo done
