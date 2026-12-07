"""Open-loop scores of saved Trajectron++ predictions on the episode sets (no torch needed).

Used by predict_tpp.py after predicting, and standalone to re-score saved files when the
episode selection changes:

    python -m scenarios.crowd_nav.utils.tpp_metrics         # re-scores every file in tpp.out_dir

Scored rows: frames f0..f1 of an episode in the current selection, full 2.8 s history,
full 12-step recorded future, episode in the seen / heldout set, and the row's history
and future on that set's side of the training boundary. Counted once per episode.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
from pathlib import Path

import numpy as np

from .config import SIM_CONFIG, load_config
from .episodes import all_scene_episodes, split_by_training_rows

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HIST_ROWS, FUT_ROWS = 7, 12
FULL_HIST_LEN = HIST_ROWS + 1
FIELDS = ("ade", "fde", "nll", "in95", "cv_ade", "cv_fde")


def score(res, episodes: list, cfg: dict, scene: str, checkpoint: str) -> list[dict]:
    """res: mapping with the per-row arrays saved by predict_tpp.py."""
    sets = split_by_training_rows(episodes, cfg["data"]["train_rows_end"], HIST_ROWS)
    set_of = {e.key: name for name, eps in sets.items() for e in eps}
    f1_of = {e.key: e.f1 for e in episodes}
    keys = list(zip(res["ep_recording"].tolist(), res["ep_ped"].tolist(), res["ep_f0"].tolist()))
    ep_set = np.array([set_of.get(k, "not_selected") for k in keys])
    ep_f1 = np.array([f1_of.get(k, -1) for k in keys])
    ts, f0 = res["ts"], res["ep_f0"]
    end = np.array([cfg["data"]["train_rows_end"][r] for r in res["ep_recording"]])
    scored = (ts >= f0) & (ts <= ep_f1) & res["has_gt"] & (res["hist_len"] == FULL_HIST_LEN)
    out = []
    for which in ("seen", "heldout"):
        m = scored & (ep_set == which)
        m &= (ts + FUT_ROWS < end) if which == "seen" else (ts - HIST_ROWS >= end)
        r = {"scene": scene, "checkpoint": checkpoint, "set": which, "episodes": len(sets[which]),
             "samples": int(m.sum()), "changed_samples": int((m & res["changed"]).sum())}
        for f in FIELDS:
            r[f] = float(res[f][m].mean())
        out.append(r)
    return out


def fmt(r: dict) -> str:
    return (f"  {r['set']:8s} {r['episodes']:4d} episodes {r['samples']:6d} samples "
            f"({r['changed_samples']} changed) | ADE {r['ade']:.3f}  FDE {r['fde']:.3f}  "
            f"NLL {r['nll']:+.2f}  in 95% ellipse {100 * r['in95']:.0f}% | "
            f"CV ADE {r['cv_ade']:.3f}  FDE {r['cv_fde']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SIM_CONFIG)
    args = ap.parse_args()
    cfg = load_config(args.config)
    scene = cfg["data"]["scene"]
    out_dir = PROJECT_ROOT / cfg["tpp"]["out_dir"]
    episodes = all_scene_episodes(cfg, PROJECT_ROOT)
    files = sorted(glob.glob(str(out_dir / f"{scene}__*.npz")))
    if not files:
        raise SystemExit(f"no prediction files for {scene} in {out_dir}")
    lines = [f"re-scored {datetime.datetime.now():%Y-%m-%d %H:%M} on {len(episodes)} episodes "
             f"(episode.timeout_factor {cfg['episode']['timeout_factor']})"]
    for f in files:
        path = Path(f)
        ckpt = path.stem.split("__", 1)[1]
        z = np.load(path)
        missing = {e.key for e in episodes} - set(zip(z["ep_recording"].tolist(), z["ep_ped"].tolist(),
                                                      z["ep_f0"].tolist()))
        if missing:
            raise SystemExit(f"{path.name} lacks {len(missing)} selected episodes; re-run predict_tpp.py")
        rows = score(z, episodes, cfg, scene, ckpt)
        mpath = path.with_name(f"{path.stem}_metrics.json")
        meta = json.loads(mpath.read_text()) if mpath.exists() else {}
        meta["metrics"] = rows
        meta["scored_episodes"] = len(episodes)
        mpath.write_text(json.dumps(meta, indent=2))
        lines.append(f"{ckpt}  ({z['checkpoint']})")
        lines += [fmt(r) for r in rows]
    print("\n".join(lines))
    with open(out_dir / "run.log", "a") as fh:
        fh.write("\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
