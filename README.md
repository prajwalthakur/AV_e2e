# Risk-Aware Crowd Navigation with CVAE Trajectory Prediction

> **Not just where people will go, but how sure we are.** A robot crosses real, dense crowds by
> planning with the *uncertainty* of a learned (CVAE) motion forecast, and reaches its goal more often
> and faster than a planner that trusts the forecast's best guess.

A mobile robot has to cross a **real, dense pedestrian crowd** (the ETH/UCY *univ* scene: typically
40+ people around the robot at once) to reach a goal. An off-the-shelf learned predictor, **Trajectron++** (pretrained checkpoint, not trained in this project), forecasts where every
person will walk and **how uncertain** that forecast is. A **risk-aware MPPI planner (DRA-MPPI)** turns
those uncertain forecasts into a collision probability for each of 600 candidate motions, 5 times a
second, and drives the robot along the safest fast one.

![Vanilla MPPI (left) vs DRA-MPPI (right) in the same crowd](/workspace/results/crowd_nav/demo/univ_ep013_vanilla_vs_dra.gif)

*Same crowd, same predictions. **Left, vanilla MPPI** (avoids only where people are expected to be):
detours around the group, gets caught in it and runs out of time (13 collision steps).
**Right, DRA-MPPI** (also weighs how sure each forecast is): finds the gap and reaches the goal
in 14.2 s without touching anyone.

**Result on 80 recorded crowd scenarios** (paired comparison, same seeds):

| | Reached the goal | Travel time vs. the human it replaces | Episodes with a collision |
|---|---|---|---|
| **DRA-MPPI (risk-aware)** | **96.3%** | **0.67×** | 33.8% |
| Vanilla MPPI (mean only) | 88.7% | 0.79× | 32.5% |

DRA-MPPI reaches the goal in **7.5 percentage points more** scenarios and is **about 15% faster**,
with the same collision rate (both differences significant, 95% bootstrap). Where it is still worse
is shown [below](#limitations-and-what-the-numbers-hide).

**The predictor in one paragraph.** [Trajectron++](https://arxiv.org/abs/2001.03093) is a graph-structured
recurrent **CVAE** (conditional variational autoencoder): it encodes each person's last 2.8 s of
motion and their neighbours, conditions a latent variable on that context, and decodes future
positions. Taking the most likely latent mode, it gives for every future step a **Gaussian over the
person's position**: a mean μ<sub>t</sub>
(where they will probably be) and a covariance Σ<sub>t</sub> (how sure the model is; it grows with the
horizon and with erratic motion). Most planners use only μ<sub>t</sub>. The point of this project is to
use Σ<sub>t</sub> as well.

**The planner in one paragraph.** [DRA-MPPI](https://arxiv.org/abs/2506.21205) (Dynamic Risk-Aware
Model Predictive Path Integral control; Trevisan, Mustafa, Notten, Wang and Alonso-Mora, 2025) is a
sampling-based planner. Every 0.2 s it samples 600 candidate control sequences, simulates the robot
along each one for 4 s, scores each rollout, and executes the first command of their cost-weighted average. What makes
it risk-aware is the score: at every step of every rollout it draws samples from each person's
predicted distribution, estimates the probability P<sub>o</sub> of hitting person o, and combines
them into the probability of hitting *anyone*, P = 1 − ∏<sub>o</sub>(1 − P<sub>o</sub>). Rollouts are
penalised by P and, more heavily, when P exceeds a threshold (a chance constraint). Because MPPI
needs no gradients, this works with any predictor that can be sampled, and it runs as one batched
GPU computation. For dense crowds we added a time discount on future risk and retuned the
weights ([how it works](#how-it-works)).

---

## How it works

![Crowd-navigation pipeline](/workspace/docs/architecture/crowd_nav_pipeline.png)

<!-- source: docs/architecture/crowd_nav.drawio (draw.io); re-render: python3 docs/architecture/render_figures.py -->

### The robot

A differential-drive (unicycle) robot. The simulator and both planners use the same model and
limits ([robot_config.yaml](/workspace/scenarios/crowd_nav/config/robot_config.yaml)), so the planners' rollouts
match what the robot actually does.

| | |
|---|---|
| Model | kinematic unicycle; state (x, y, θ), control (v, ω) |
| Motion update | ẋ = v cos θ, ẏ = v sin θ, θ̇ = ω; Euler step every dt = 0.2 s |
| Linear speed v | −0.3 to 1.2 m/s (can back off slowly; a small cost prefers driving forward) |
| Angular speed ω | −1.5 to 1.5 rad/s |
| Linear acceleration | ±1.0 m/s² (from 1.2 m/s to a stop in 1.2 s, about 0.7 m) |
| Angular acceleration | ±3.2 rad/s² |
| Limits applied | commanded (v, ω) clamped to the speed limits, then to the acceleration limits relative to the previous step |
| Body radius | 0.2 m (collision check: centre distance < 0.2 + 0.2 m to a person) |
| Planning radius | 0.3 m robot + 0.3 m person (0.1 m safety margin each) |
| Goal | reached within 0.3 m of the goal position (heading not checked) |
| Sensing | people's recorded positions at the latest 0.4 s annotation frame (no sensor noise); predictions from Trajectron++ |

There is no force or mass model: dynamics enter only through the acceleration limits.

### The test: put the robot where a real person walked

ETH/UCY are recordings of real pedestrians. For each test scenario, one pedestrian who walked at
least 3 m through other people (and was not walking in a group) is **removed**, and the robot
starts at their start point with their destination as its goal. Everyone else replays exactly what
they did. The robot gets 1.6 × the person's own travel time (12 s) to arrive. This gives realistic
crowd motion and a human baseline for every scenario. Its limit is that the replayed people **do not
react** to the robot ([below](#limitations-and-what-the-numbers-hide)).

### Each control step (every 0.2 s)

1. **Observe and predict** ([sim.py](/workspace/scenarios/crowd_nav/utils/sim.py),
   [predict_tpp.py](/workspace/scenarios/crowd_nav/utils/predict_tpp.py)). Trajectron++ (the pretrained `univ` checkpoint released with
   [adaptive-prediction](https://github.com/NVlabs/adaptive-prediction), used as is; it was trained on the first
   part of the recordings, and all test scenarios come from the held-back rest) predicts every visible person for the next 4 s as μ<sub>t</sub>, Σ<sub>t</sub>.
   The removed pedestrian is also removed from everyone's neighbour set, so the forecasts do not
   "know" about them. People seen only once get a standing-still prediction with growing uncertainty.
2. **Select** ([mppi_bridge.py](/workspace/scenarios/crowd_nav/utils/mppi_bridge.py)). The 48 nearest people
   within 8 m are packed into fixed-size GPU arrays.
3. **Plan.** MPPI samples 600 control sequences for a differential-drive robot
   (v ∈ [−0.3, 1.2] m/s, so it can back off; |ω| ≤ 1.5 rad/s; acceleration limits), rolls them out,
   scores them, and averages them weighted by exp(−cost/λ). The two planners differ only in how
   they score people:

   | | Vanilla MPPI | DRA-MPPI |
   |---|---|---|
   | Uses | predicted means μ<sub>t</sub> | means μ<sub>t</sub> **and** covariances Σ<sub>t</sub> |
   | Per rollout step | distance d to each mean: 10⁴ if d < 0.6 m, steep cost to 0.7 m, repulsion 3.5·e^−(d−0.7), summed over people | P<sub>o</sub> = P(person o within 0.6 m), from 1000 samples of 𝒩(μ<sub>t</sub>, Σ<sub>t</sub>); P = 1 − ∏<sub>o</sub>(1 − P<sub>o</sub>) = P(hitting anyone) |
   | Cost | sum of distance costs | γ<sup>t</sup> (100·P + 50·1[P > 0.2]), γ = 0.8 |
   | Sampling | std (0.8, 1.0), λ = 5 (original settings, baseline) | std (0.2, 0.5), λ = 1 (tuned) |

   Shared: goal, heading-to-goal, speed-limit and prefer-forward costs, Savitzky–Golay smoothing.
   Configs: [vanilla_mppi_config.yaml](/workspace/scenarios/crowd_nav/config/vanilla_mppi_config.yaml),
   [mppi_config.yaml](/workspace/scenarios/crowd_nav/config/mppi_config.yaml).
4. **Act.** The first command is applied through the same limits. Collisions are counted with body
   radii (0.2 m + 0.2 m); the planners keep a margin (0.3 m + 0.3 m).

## Results in detail

First 80 *univ* scenarios, seed 0; both planners get the same per-scenario random seeds, so every
difference is paired.

| Planner | Reached goal | Episodes with a collision | Collision steps / episode | Time vs. human |
|---|---|---|---|---|
| DRA-MPPI | 96.3% | 33.8% | 1.36 | 0.67 |
| Vanilla MPPI | 88.7% | 32.5% | 1.48 | 0.79 |

- **Collision steps:** 0.2 s steps with the robot overlapping a person (centre distance < 0.4 m).
- **Time vs. human:** robot travel time ÷ the replaced person's 12 s, over scenarios that planner finished.

- **Robot-driven:** when contact started, the robot was moving toward the person and closing
  faster than they were ([fault_split.py](/workspace/results/crowd_nav/tuning/2026-12-07_fault_split/fault_split.py)).

Tuning runs and per-step logs: [/workspace/results/crowd_nav/tuning/](/workspace/results/crowd_nav/tuning/).

## Limitations and what the numbers hide

- **The crowd does not react.** Replayed people walk at up to 1.3 m/s and never give way, so many
  contacts cannot be avoided by a robot that brakes or reverses at 0.3 m/s: 34 of vanilla's 36 and
  26 of DRA's 34 collision events are the person walking into the robot.
- **The replay leaves a gap where the removed person walked**, because the others had been avoiding
  them. DRA's path is on average 0.22 m closer to that person's route than vanilla's, so part of its
  advantage may come from finding this gap. A reactive crowd model is the next test.

## Reproduce

```bash
# closed-loop runs (first 80 scenarios, seed 0) -> results/crowd_nav/runs/...
python -m scenarios.crowd_nav.utils.close_loop --planner dra     --episodes 0:80
python -m scenarios.crowd_nav.utils.close_loop --planner vanilla --episodes 0:80

# side-by-side video of one scenario (mp4)
python -m scenarios.crowd_nav.utils.render_compare --episode 13
```

`close_loop` writes `run.json` (both configs), `summary.csv` (one row per scenario) and a per-step
log per scenario; `--set key=value` overrides any setting (`robot.*` also changes the simulated
robot). The config files hold the settings used above.
