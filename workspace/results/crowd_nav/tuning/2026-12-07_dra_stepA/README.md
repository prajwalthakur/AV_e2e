# DRA option A: hard weight 500 / 2000 / 10000 at threshold 0.2 (2026-12-07)

First 80 univ episodes, noise (0.2, 0.5), compared with Step 1's dra_thr0.2 (hard 50) and vanilla_base.
Re-run: ./run_all.sh; compare: PYTHONPATH=. python compare.py (summary.txt); categories: classification.txt.

Result: the three weights give identical runs (softmax at temperature 0.2 already gives weight 0 at a
cost gap of 500). Against hard 50: reached 80% vs 92% (significant), collided 55% vs 48% (n.s.).
Option A does not work. Details and the side finding (MPPI weights collapse to one rollout, eta ~ 1):
project_docs/cost_formulation_change.md, section 3.
