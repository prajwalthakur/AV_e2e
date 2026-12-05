"""Backbone check for CoBL-Diffusion: load ETH/UCY through core, sanity-check, plot.

Run from the project root:
    python -m papers.cobl_diffusion.check_data
    python -m papers.cobl_diffusion.check_data --config papers/cobl_diffusion/config.yaml

Writes PNG grids to results/cobl_diffusion/data_check/<split>.png and prints a summary.
Exits non-zero if a sanity check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

from core import PROJECT_ROOT
from core.data import SPLITS, make_dataset, make_loader
from core.viz import plot_grid

HERE = Path(__file__).resolve().parent
OUT_DIR = PROJECT_ROOT / "results" / "cobl_diffusion" / "data_check"


def check_split(cfg: dict, split: str) -> list[str]:
    d, c = cfg["data"], cfg["check"]
    ds = make_dataset(
        d["dataset"], split,
        history_sec=d["history_sec"], future_sec=d["future_sec"],
        neighbor_radius=d["neighbor_radius"], dataset_options=d.get("dataset_options"),
    )
    g = torch.Generator().manual_seed(c["seed"])
    loader = make_loader(ds, batch_size=max(d["batch_size"], c["n_plot"]), shuffle=True, generator=g)
    b = next(iter(loader))

    expect_th = round(d["history_sec"] / 0.4) + 1
    expect_tf = round(d["future_sec"] / 0.4)
    speed = b.ego_fut[..., 2:4].norm(dim=-1)[b.ego_fut_mask]
    with_neigh = b.neigh_mask.any(dim=1).float().mean().item()
    neigh_fut_cov = (b.neigh_fut_mask.sum() / b.neigh_mask.sum().clamp(min=1) / expect_tf).item()

    print(f"\n[{split}] samples={len(ds)} scenes={ds.num_scenes()}")
    print(f"  ego_hist {tuple(b.ego_hist.shape)}  ego_fut {tuple(b.ego_fut.shape)}  neigh_fut {tuple(b.neigh_fut.shape)}")
    print(f"  dt={b.dt.unique().tolist()}  mean speed={speed.mean():.2f} m/s  max={speed.max():.2f} m/s")
    print(f"  samples with ≥1 neighbour: {with_neigh:.0%}   neighbour-future coverage: {neigh_fut_cov:.0%}")

    errors = []
    if not torch.allclose(b.dt, torch.full_like(b.dt, 0.4), atol=1e-4):
        errors.append(f"{split}: dt is not 0.4 s")
    if b.ego_hist.shape[1] != expect_th or b.ego_fut.shape[1] != expect_tf:
        errors.append(f"{split}: expected Th={expect_th}, Tf={expect_tf}")
    if not b.ego_fut_mask.all():
        errors.append(f"{split}: some ego futures are incomplete")
    if b.ego_curr[:, :2].abs().max() > 1e-4:
        errors.append(f"{split}: current ego position is not at the agent-frame origin")
    if (b.ego_curr[:, 7] - 1).abs().max() > 1e-4:  # cos(heading) == 1 in agent frame
        errors.append(f"{split}: agent frame is not heading-aligned")

    fig = plot_grid(b, range(c["n_plot"]))
    fig.suptitle(f"CoBL data check — eth_ucy holdout={d['dataset_options']['holdout']} — {split}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{split}.png"
    fig.savefig(out, dpi=110)
    print(f"  plot -> {out.relative_to(PROJECT_ROOT)}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=HERE / "config.yaml")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    errors = [e for s in args.splits for e in check_split(cfg, s)]
    print("\n" + ("ALL CHECKS PASSED" if not errors else "FAILED:\n  " + "\n  ".join(errors)))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
