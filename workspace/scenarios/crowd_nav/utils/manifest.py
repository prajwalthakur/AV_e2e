"""Write the episode manifest: every qualifying episode of the configured scene with its
set, lengths, distances and speeds, plus a summary (min / median / max).

    python -m scenarios.crowd_nav.utils.manifest            # -> <episode.manifest_dir>/<scene>_episodes.json
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from .config import SIM_CONFIG, load_config
from .episodes import all_scene_episodes, load_recording, split_by_training_rows

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HIST_ROWS = 7


def _stats(x) -> dict:
    x = np.asarray(x, float)
    return {"min": round(float(x.min()), 3), "median": round(float(np.median(x)), 3), "max": round(float(x.max()), 3)}


def build(cfg: dict) -> dict:
    ep_cfg = cfg["episode"]
    stats: dict = {}
    episodes = all_scene_episodes(cfg, PROJECT_ROOT, stats)
    sets = split_by_training_rows(episodes, cfg["data"]["train_rows_end"], HIST_ROWS)
    set_of = {e.key: name for name, eps in sets.items() for e in eps}

    # Episodes that only fail the recording-length rule (for the record).
    loose = copy.deepcopy(cfg)
    loose["episode"]["timeout_factor"] = 1.0
    kept = {e.key for e in episodes}
    dropped = [e for e in all_scene_episodes(loose, PROJECT_ROOT) if e.key not in kept]
    loose_sets = split_by_training_rows(dropped, cfg["data"]["train_rows_end"], HIST_ROWS)
    loose_set_of = {e.key: name for name, eps in loose_sets.items() for e in eps}
    d = cfg["data"]
    last_row = {n: len(load_recording(PROJECT_ROOT / d["raw_dir"] / f"{n}.txt", d["dt"], d["frame_step"]).frame_ids) - 1
                for n in d["scene_files"][d["scene"]]}

    rows = []
    for e in episodes:
        path_len = float(np.linalg.norm(np.diff(e.human_path, axis=0), axis=1).sum())
        rows.append({
            "recording": e.recording, "ped_id": e.ped_id, "f0": int(e.f0), "f1": int(e.f1),
            "f_end": int(e.f_end), "set": set_of[e.key],
            "window_s": round(e.human_time, 3),
            "time_limit_s": round(ep_cfg["timeout_factor"] * e.human_time, 3),
            "recording_after_start_s": round((e.f_end - e.f0) * e.dt, 3),
            "human_path_m": round(path_len, 3),
            "start_goal_m": round(float(np.linalg.norm(e.goal - e.start)), 3),
            "human_speed_mps": round(path_len / e.human_time, 3),
            "start": [round(float(v), 3) for v in e.start], "goal": [round(float(v), 3) for v in e.goal],
        })
    summary = {
        "episodes": len(rows),
        "per_set": {k: len(v) for k, v in sets.items()},
        "window_s": _stats([r["window_s"] for r in rows]),
        "time_limit_s": _stats([r["time_limit_s"] for r in rows]),
        "recording_after_start_s": _stats([r["recording_after_start_s"] for r in rows]),
        "human_path_m": _stats([r["human_path_m"] for r in rows]),
        "start_goal_m": _stats([r["start_goal_m"] for r in rows]),
        "human_speed_mps": _stats([r["human_speed_mps"] for r in rows]),
        "excluded": {
            "group_walker_windows": stats.get("rejected_group", 0),
            "too_little_recording": [
                {"recording": e.recording, "ped_id": e.ped_id, "f0": int(e.f0), "set": loose_set_of[e.key],
                 "recording_after_start_s": round((last_row[e.recording] - e.f0) * e.dt, 3)}
                for e in dropped],
        },
    }
    return {
        "scene": cfg["data"]["scene"],
        "rules": {k: ep_cfg[k] for k in ("window_sec", "timeout_factor", "history_sec", "min_displacement",
                                         "neighbor_radius", "min_neighbors", "exclude_groups",
                                         "companion_min_frames", "companion_dist", "companion_frac")},
        "summary": summary,
        "episodes": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SIM_CONFIG)
    args = ap.parse_args()
    cfg = load_config(args.config)
    m = build(cfg)
    out = PROJECT_ROOT / cfg["episode"]["manifest_dir"] / f"{m['scene']}_episodes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1))
    s = m["summary"]
    print(f"{m['summary']['episodes']} episodes {s['per_set']}; time limit {s['time_limit_s']} s; "
          f"recording after start {s['recording_after_start_s']} s; "
          f"{len(s['excluded']['too_little_recording'])} dropped for too little recording")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
