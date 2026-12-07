"""Per-episode Trajectron++ predictions (adaptive-prediction checkpoints) for the crowd-nav
scenario, with each episode's replaced pedestrian removed from everyone's neighbours.

Run through the launcher, which puts the old trajdata/trajectron code on the path:

    scenarios/crowd_nav/utils/run_tpp.sh --ckpt-scene univ zara2 --variant base

What is predicted
    For every episode of the configured scene (all qualifying ones, not just the sampled
    subset), every person visible at a row in [f0, f_end] (window plus the extra time for a
    slow robot) is predicted at that row, except the replaced pedestrian. Rows are on the
    0.4 s grid; each prediction is 12 steps (4.8 s) of mean and covariance in world metres.

Decoding
    gmm_mode=True: deterministic (see predict_batch).

How the replaced pedestrian is removed
    trajdata picks neighbours at the prediction row only (everyone within 10 m). Each
    trajdata item is built once for the full scene, with the neighbours' names recorded;
    for an episode whose replaced pedestrian is among an item's neighbours, a copy of the
    item without that neighbour is predicted ("changed" rows). Other rows reuse the
    full-scene prediction, which is identical by construction.

Which people get a prediction
    history: 0.1-2.8 s (at least 2 observations, as in training: train_unified.py)
    future:  none required (the model does not use it); scoring needs the full 12 steps
    People seen only once so far get no row; the sim falls back for them.

Scoring (same definition as the earlier full-scene table)
    rows with f0 <= row <= f1, full 2.8 s history, full 12-step recorded future,
    in the seen / heldout episode sets, respecting the training-row boundary.

Output (tpp.out_dir), one file per checkpoint: <scene>__<ckpt>_<variant>.npz,
_metrics.json, and run.log for the whole run.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

np.string_ = np.bytes_  # old trajdata uses the pre-NumPy-2 name
_wb = types.ModuleType("wandb")  # training-only logging dependency
_wb.log = lambda *a, **k: None
_wb.Image = object
sys.modules.setdefault("wandb", _wb)

import torch  # noqa: E402
from torch.utils import data  # noqa: E402
from trajdata import AgentType, UnifiedDataset  # noqa: E402  (old trajdata, via run_tpp.sh)
from trajdata.data_structures.batch_element import AgentBatchElement  # noqa: E402
from trajectron.model.model_registrar import ModelRegistrar  # noqa: E402
from trajectron.model.model_utils import UpdateMode  # noqa: E402
from trajectron.model.trajectron import Trajectron  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from scenarios.crowd_nav.utils.config import SIM_CONFIG, load_config  # noqa: E402
from scenarios.crowd_nav.utils.episodes import all_scene_episodes  # noqa: E402
from scenarios.crowd_nav.utils.tpp_metrics import fmt, score  # noqa: E402

HIST_ROWS, FUT_ROWS, DT = 7, 12, 0.4
CHI2_2D_95 = 5.991  # 95% quantile of chi-square with 2 dof
FULL_HIST_LEN = HIST_ROWS + 1


# ---------------------------------------------------------------- trajdata hooks
_orig_nearby = AgentBatchElement.get_nearby_agents
_orig_fut = AgentBatchElement.get_neighbor_future


def _nearby_with_names(self, scene_time, agent_info, distance_limit):
    """Same neighbours as trajdata, but remember their names so one can be removed later."""
    agents, types_np = _orig_nearby(self, scene_time, agent_info, distance_limit)
    self.neighbor_names = [int(float(a.name)) for a in agents]
    return agents, types_np


def _no_neighbor_future(self, future_sec, nearby_agents):
    """Trajectron++ prediction never reads neighbour futures; skip loading them (half the cost)."""
    n = len(nearby_agents)
    d = self.neighbor_histories[0].shape[-1] if n else 8
    e = self.neighbor_history_extents[0].shape[-1] if n else 2
    return [np.zeros((0, d))] * n, [np.zeros((0, e))] * n, np.zeros(n, dtype=int)


AgentBatchElement.get_nearby_agents = _nearby_with_names
AgentBatchElement.get_neighbor_future = _no_neighbor_future


def _strip(elems: list) -> list:
    """Replace the scene cache (a whole DataFrame) before items leave the worker process;
    collation only reads cache.obs_type."""
    for el in elems:
        el.cache = types.SimpleNamespace(obs_type=el.cache.obs_type)
    return elems


def without_neighbor(el, j: int):
    """Copy of a trajdata item with its j-th neighbour removed."""
    keep = [i for i in range(el.num_neighbors) if i != j]
    e = copy.copy(el)
    e.num_neighbors = el.num_neighbors - 1
    e.neighbor_names = [el.neighbor_names[i] for i in keep]
    e.neighbor_types_np = el.neighbor_types_np[keep]
    e.neighbor_meta_dicts = [el.neighbor_meta_dicts[i] for i in keep]
    for lst in ("neighbor_histories", "neighbor_history_extents", "neighbor_futures", "neighbor_future_extents"):
        setattr(e, lst, [getattr(el, lst)[i] for i in keep])
    e.neighbor_history_lens_np = el.neighbor_history_lens_np[keep]
    e.neighbor_future_lens_np = el.neighbor_future_lens_np[keep]
    return e


# ---------------------------------------------------------------- model and data
def load_trajectron(ckpt_dir: Path, scene: str, variant: str, epoch: int, device: str) -> tuple[Trajectron, Path]:
    matches = glob.glob(str(ckpt_dir / f"{scene}_1mode_{variant}_tpp-*"))
    if len(matches) != 1:
        raise SystemExit(f"expected one checkpoint for {scene}/{variant}, found {matches}")
    d = Path(matches[0])
    hp = json.load(open(d / "config.json"))
    hp["single_mode_multi_sample"] = False
    model = Trajectron(ModelRegistrar(str(d), device), hp, None, device)
    model.set_environment()
    model.set_annealing_params()
    state = torch.load(d / f"model_registrar-{epoch}.pt", map_location=device, weights_only=False)
    res = model.load_state_dict(state["model_state_dict"], strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit(f"checkpoint mismatch: missing {res.missing_keys[:5]}, unexpected {res.unexpected_keys[:5]}")
    model.eval()
    return model, d


def make_dataset(scene: str, raw_dir: Path, cache: Path) -> UnifiedDataset:
    radius = defaultdict(lambda: 20.0)
    radius[(AgentType.PEDESTRIAN, AgentType.PEDESTRIAN)] = 10.0  # as in the paper's notebook
    return UnifiedDataset(
        desired_data=[f"eupeds_{scene}-test_loo"],          # the whole scene
        history_sec=(0.1, 2.8),                              # >= 2 observations, as in training
        future_sec=(None, 4.8),                              # no future needed to predict
        agent_interaction_distances=radius,
        incl_robot_future=False,
        incl_raster_map=False,
        only_predict=[AgentType.PEDESTRIAN],
        no_types=[AgentType.UNKNOWN],
        num_workers=0,
        cache_location=str(cache),
        data_dirs={f"eupeds_{scene}": str(raw_dir)},
        verbose=False,
    )


def load_elements(ds: UnifiedDataset, workers: int) -> list:
    loader = data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers, collate_fn=_strip)
    return [el for chunk in loader for el in chunk]


def gaussian_from_dists(y_dists) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean [B, T, 2] and covariance [B, T, 2, 2] of the single-component GMM output."""
    mu = y_dists.mus[0, :, :, 0]
    sig = torch.exp(y_dists.log_sigmas[0, :, :, 0])
    rho = y_dists.corrs[0, :, :, 0]
    cov = torch.zeros(*mu.shape[:2], 2, 2, device=mu.device)
    cov[..., 0, 0] = sig[..., 0] ** 2
    cov[..., 1, 1] = sig[..., 1] ** 2
    cov[..., 0, 1] = cov[..., 1, 0] = rho * sig[..., 0] * sig[..., 1]
    return mu, cov


@torch.no_grad()
def predict_batch(models: dict, b, device: str) -> dict[str, dict[str, np.ndarray]]:
    b.to(device)
    B = b.agent_hist.shape[0]
    hist_len = b.agent_hist_len.long().to(device)
    fut_len = b.agent_fut_len.long().to(device)
    gt = torch.full((B, FUT_ROWS, 2), float("nan"), device=device)   # agent frame, NaN-padded
    T = min(b.agent_fut.shape[1], FUT_ROWS)
    gt[:, :T] = b.agent_fut[:, :T, :2].float()
    has_gt = fut_len >= FUT_ROWS
    # Constant-velocity baseline from the last observed velocity (histories are padded after).
    v_last = b.agent_hist[torch.arange(B, device=device), hist_len - 1, 2:4].float()
    cv = v_last[:, None] * (DT * torch.arange(1, FUT_ROWS + 1, device=device))[None, :, None]
    inv_tf = torch.linalg.inv(b.agents_from_world_tf.float())          # world <- agent
    R, t = inv_tf[:, None, :2, :2], inv_tf[:, None, :2, 2]

    out = {}
    for name, model in models.items():
        node_model = model.node_models_dict[AgentType.PEDESTRIAN.name]
        # gmm_mode=True: the autoregressive decoder feeds the most likely step back in, so the
        # output is deterministic. With gmm_mode=False it feeds a random draw (rsample), and each
        # mean/covariance is conditioned on that draw: same averages, but up to ~0.7 m of
        # run-to-run jitter per prediction (checked: 20-draw moment matching gives the same scores).
        y_dists, _ = node_model.predict(b, prediction_horizon=FUT_ROWS, num_samples=1, z_mode=False,
                                        gmm_mode=True, full_dist=True, output_dists=True,
                                        update_mode=UpdateMode.NO_UPDATE)
        mu, cov = gaussian_from_dists(y_dists)
        err = gt - mu
        e0 = torch.nan_to_num(err)
        maha = (e0[..., None, :] @ torch.linalg.inv(cov) @ e0[..., None])[..., 0, 0]
        nll = 0.5 * maha + 0.5 * torch.logdet(cov) + np.log(2 * np.pi)
        nan = torch.tensor(float("nan"), device=device)
        r = {
            "mean_world": (R @ mu[..., None])[..., 0] + t,
            "cov_world": R @ cov @ R.transpose(-1, -2),
            "ade": err.norm(dim=-1).mean(-1),
            "fde": err[:, -1].norm(dim=-1),
            "nll": torch.where(has_gt, nll.mean(-1), nan),
            "in95": torch.where(has_gt, (maha <= CHI2_2D_95).float().mean(-1), nan),
            "cv_ade": (gt - cv).norm(dim=-1).mean(-1),
            "cv_fde": (gt[:, -1] - cv[:, -1]).norm(dim=-1),
        }
        out[name] = {k: v.cpu().numpy().astype(np.float32) for k, v in r.items()}
    shared = {"hist_len": hist_len.cpu().numpy().astype(np.int8), "has_gt": has_gt.cpu().numpy(),
              "n_neigh": b.num_neigh.cpu().numpy().astype(np.int16)}
    for name in out:
        out[name].update(shared)
    return out


def run_models(models: dict, elems, n: int, collate, bs: int, device: str, label: str) -> dict:
    """Predict a sequence of items in batches; returns {ckpt: {field: array[n]}}."""
    acc = {name: defaultdict(list) for name in models}
    batch, done, t0 = [], 0, time.time()

    def flush():
        nonlocal batch, done
        res = predict_batch(models, collate(batch), device)
        for name, r in res.items():
            for k, v in r.items():
                acc[name][k].append(v)
        done += len(batch)
        batch = []
        if done % (bs * 100) < bs or done == n:
            log(f"  {label}: {done}/{n} ({time.time() - t0:.0f} s)")

    for el in elems:
        batch.append(el)
        if len(batch) == bs:
            flush()
    if batch:
        flush()
    return {name: {k: np.concatenate(v) for k, v in a.items()} for name, a in acc.items()}


# ---------------------------------------------------------------- logging
_log_lines: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    _log_lines.append(msg)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=SIM_CONFIG)
    ap.add_argument("--ckpt-scene", nargs="+", required=True, help="scenes the checkpoints were trained on")
    ap.add_argument("--variant", default="base", choices=["base", "k0"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg, scene = cfg["tpp"], cfg["data"]["scene"]
    out_dir = PROJECT_ROOT / tcfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    models, ckpt_names = {}, {}
    for cs in args.ckpt_scene:
        name = f"{cs}_{args.variant}"
        models[name], d = load_trajectron(PROJECT_ROOT / tcfg["checkpoint_dir"], cs, args.variant,
                                          tcfg["epoch"], args.device)
        ckpt_names[name] = f"{d.name} epoch {tcfg['epoch']}"
        log(f"checkpoint {name}: {ckpt_names[name]}")

    # 1. Full-scene trajdata items, built once and shared by all checkpoints and episodes.
    ds = make_dataset(scene, PROJECT_ROOT / cfg["data"]["raw_dir"], PROJECT_ROOT / "cache" / "trajdata_old")
    collate = ds.get_collate_fn(pad_format="right")
    log(f"scene {scene}: {len(ds)} trajdata items; building them with {tcfg['num_workers']} workers")
    elems = load_elements(ds, tcfg["num_workers"])
    rec = np.array([el.scene_id for el in elems])
    ts = np.array([el.scene_ts for el in elems])
    agent = np.array([int(float(el.agent_name)) for el in elems])
    by_row = defaultdict(list)
    for i, key in enumerate(zip(rec, ts.tolist())):
        by_row[key].append(i)
    log(f"  built in {time.time() - t_start:.0f} s")

    # 2. Episode rows: (episode, item, index of the replaced pedestrian among its neighbours or -1).
    episodes = all_scene_episodes(cfg, PROJECT_ROOT)
    rows_ep, rows_el, rows_j = [], [], []
    visible = 0
    for k, e in enumerate(episodes):
        for f in range(e.f0, e.f_end + 1):
            for i in by_row.get((e.recording, f), []):
                if agent[i] == e.ped_id:
                    continue
                names = elems[i].neighbor_names
                rows_ep.append(k)
                rows_el.append(i)
                rows_j.append(names.index(e.ped_id) if e.ped_id in names else -1)
        # people visible in the episode rows (minus the replaced one), for coverage
        visible += int((~np.isnan(e.people_pos[e.hist_frames:, :, 0])).sum())
    rows_ep, rows_el, rows_j = map(np.array, (rows_ep, rows_el, rows_j))
    changed = rows_j >= 0
    log(f"{len(episodes)} episodes: {len(rows_ep)} (episode, row, person) predictions; "
        f"{changed.sum()} ({changed.mean():.0%}) had the replaced pedestrian as a neighbour; "
        f"{visible - len(rows_ep)} of {visible} visible people ({1 - len(rows_ep) / visible:.1%}) have no "
        f"prediction (seen only once so far)")

    # 3. Predict: every full-scene item once, then the items with the neighbour removed.
    bs = tcfg["batch_size"]
    base = run_models(models, elems, len(elems), collate, bs, args.device, "full-scene items")
    ovr_idx = np.flatnonzero(changed)
    ovr_elems = (without_neighbor(elems[rows_el[r]], rows_j[r]) for r in ovr_idx)
    ovr = run_models(models, ovr_elems, len(ovr_idx), collate, bs, args.device, "items without replaced ped")
    # Batch-independence check: re-predict a random subset in a different batch composition.
    rng = np.random.default_rng(0)
    sub = rng.choice(len(elems), size=min(2048, len(elems)), replace=False)
    again = run_models(models, (elems[i] for i in sub), len(sub), collate, bs, args.device, "check subset")
    batch_check = {}
    for name in models:
        d = float(np.abs(again[name]["mean_world"] - base[name]["mean_world"][sub]).max())
        batch_check[name] = {"batch_independence_max_abs_diff_m": d, "batch_independence_items": int(len(sub))}
        log(f"  check {name}: same items in a different batch order, max |mean diff| {d:.1e} m")
    ovr_pos = np.full(len(rows_ep), -1)
    ovr_pos[ovr_idx] = np.arange(len(ovr_idx))

    ep_rec = np.array([episodes[k].recording for k in rows_ep])
    ep_ped = np.array([episodes[k].ped_id for k in rows_ep])
    ep_f0 = np.array([episodes[k].f0 for k in rows_ep])
    row_ts = ts[rows_el]

    for name in models:
        b, o = base[name], ovr[name]
        res = {}
        for f in b:
            v = b[f][rows_el].copy()
            v[changed] = o[f][ovr_pos[changed]]
            res[f] = v
        tag = f"{scene}__{name}"
        np.savez_compressed(
            out_dir / f"{tag}.npz", checkpoint=ckpt_names[name], scene=scene, dt=DT, horizon=FUT_ROWS,
            ep_recording=ep_rec, ep_ped=ep_ped, ep_f0=ep_f0, ts=row_ts, agent=agent[rows_el],
            changed=changed, **res)

        # Scores (shared with the standalone re-scorer, tpp_metrics.py).
        log(f"{name}  ({ckpt_names[name]})")
        metrics = score({**res, "ep_recording": ep_rec, "ep_ped": ep_ped, "ep_f0": ep_f0, "ts": row_ts,
                         "changed": changed}, episodes, cfg, scene, name)
        for r in metrics:
            log(fmt(r))

        check = dict(batch_check[name])
        n_drop = int((b["n_neigh"][rows_el[changed]] - res["n_neigh"][changed] != 1).sum())
        check["changed_rows_not_one_fewer_neighbour"] = n_drop
        log(f"  check: changed rows with neighbour count not reduced by exactly 1: {n_drop}")

        with open(out_dir / f"{tag}_metrics.json", "w") as fh:
            json.dump({"metrics": metrics, "checks": check, "rows": int(len(rows_ep)),
                       "changed_rows": int(changed.sum()), "visible": visible}, fh, indent=2)
        log(f"  saved {out_dir / tag}.npz and _metrics.json")

    log(f"total {time.time() - t_start:.0f} s")
    (out_dir / "run.log").write_text("\n".join(_log_lines) + "\n")


if __name__ == "__main__":
    main()
