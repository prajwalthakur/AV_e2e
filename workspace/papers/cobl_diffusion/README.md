# CoBL-Diffusion

Mizuta & Leung, *CoBL-Diffusion: Diffusion-Based Conditional Robot Planning in Dynamic
Environments Using Control Barrier and Lyapunov Functions*, arXiv 2406.05309
([PDF](../../project_docs/papers/2406.05309v2.pdf)).

## Status

| Step | State |
|---|---|
| Data through `core` (ETH/UCY, agent frame, neighbours + futures) | ✅ `check_data.py` passes on train/val/test |
| Model, training, guided sampling, safety metrics | not started |

```sh
python -m papers.cobl_diffusion.check_data          # sanity checks + PNGs in results/cobl_diffusion/data_check/
```

## Data setup (config.yaml)

- `eth_ucy`, leave-one-out with **univ held out**: train 8,823 / val 2,501 / test 22,903 samples.
- 0.4 s history (start state + velocity), **8 s plan = 20 steps** at dt = 0.4 s.
- Neighbours within 10 m, with their 8 s futures (needed by the CBF).

## Open questions before reproducing

1. **Dataset size doesn't match the paper.** The paper trains on "276,874 8-second
   trajectories" from ETH. No trajdata split comes close: the largest leave-one-out train
   split here is 28,060 (`holdout=eth`). Possible reasons are overlapping windows,
   augmentation or a different history length; the paper doesn't say.
2. **Which scenes for train/eval.** The paper trains on ETH and evaluates on one hand-picked
   UCY scene with 8 pedestrians and 8 goals × 25 runs. `holdout=univ` is an approximation:
   its train split also contains the UCY zara scenes.
3. **Stationary samples.** Many samples barely move (see the plots). The paper's
   human reference uses 3–8 m movements, so add a minimum-displacement filter for
   training and evaluation.
4. **Goal definition.** For training, goal = ground-truth endpoint of the 8 s future.
