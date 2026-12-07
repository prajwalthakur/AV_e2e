#!/usr/bin/env bash
# Reverse driving: v_min -0.3 m/s for the robot (sim and planner), PreferForwardCritic on (nav2
# weight 5: ~0.3 cost per reversing step, only breaks ties toward driving forward).
# Planner configs unchanged otherwise (DRA = current defaults, union; vanilla = baseline). Seed 0,
# first 80 univ episodes. Forward-only baselines: dra_stepC/dra_g0.8_soft100_temp1, dra_step1/vanilla_base.
cd "$(dirname "$0")/../../../.."
OUT=results/crowd_nav/tuning/2026-12-07_reverse
REV=(--set "robot.control_limit=[[-0.3, 1.2], [-1.5, 1.5]]" --set critics.PreferForwardCritic.enabled=true)
python -m scenarios.crowd_nav.utils.close_loop --planner dra --episodes 0:80 --out $OUT/dra_rev "${REV[@]}" > $OUT/dra_rev.log 2>&1 &
python -m scenarios.crowd_nav.utils.close_loop --planner vanilla --episodes 0:80 --out $OUT/vanilla_rev "${REV[@]}" > $OUT/vanilla_rev.log 2>&1 &
wait
echo done
