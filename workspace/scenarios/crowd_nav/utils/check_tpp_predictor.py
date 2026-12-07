"""Checks of the sim's Trajectron++ predictor (precomputed store) against the saved file.

    python -m scenarios.crowd_nav.utils.check_tpp_predictor

1. knots: on an annotated frame, the sim's prediction at 0.4, 0.8, ... 4.0 s equals the
   file's mean/cov exactly; at a half step (t = frame + 0.2 s) the same row is used.
2. interpolation: values between knots are the average of the neighbouring knots, and the
   first step (0.2 s) is halfway from the observed position with half the first covariance.
3. causality: changing recorded positions after the current frame changes nothing.
4. sweep: every step of all episodes runs; cv and tpp predict the same people; every
   covariance is symmetric positive semi-definite; fallback = people seen once.
5. no extrapolation: a horizon past 4.8 s raises.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from .config import SIM_CONFIG, load_config
from .episodes import all_scene_episodes
from .main import PROJECT_ROOT, load_tpp
from .sim import EpisodeSim


def _row(store, key, ts, agent):
    return store._rows[key][ts][int(agent)]


def main() -> None:
    cfg = load_config(SIM_CONFIG)
    from ..config.jax_setup import configure_jax
    configure_jax(cfg["jax"])                     # the sim's robot model uses JAX
    cfg["predictor"]["type"] = "tpp"
    store = load_tpp(cfg)
    episodes = all_scene_episodes(cfg, PROJECT_ROOT)
    cfg_cv = copy.deepcopy(cfg)
    cfg_cv["predictor"]["type"] = "cv"
    rng = np.random.default_rng(0)

    # 1 + 2: knots and interpolation on a sample of episodes and times
    n_cmp = 0
    for ep in [episodes[i] for i in rng.choice(len(episodes), 20, replace=False)]:
        sim = EpisodeSim(ep, cfg, store)
        for t in (0.0, 0.2, 2.0, 2.2, 7.6, 7.8):
            sim.t = t
            pred = sim.predict()
            f_now = ep.hist_frames + int(np.floor(t / ep.dt + 1e-9))
            ts = ep.f0 + f_now - ep.hist_frames
            half = abs(t / ep.dt - round(t / ep.dt)) > 1e-6        # t is 0.2 s after a frame
            for j, col in enumerate(pred.idx):
                if pred.fallback[j]:
                    continue
                r = _row(store, ep.key, ts, ep.people_ids[col])
                m, c = store._mean[r], store._cov[r]                # knots at 0.4 k, k = 1..12
                # planner step h (0-based) is at tau = lead + 0.2 (h + 1)
                if not half:   # knots at odd h: tau = 0.4 (h+1)/2
                    assert np.allclose(pred.mean[j, 1::2], m[:10], atol=1e-12)
                    assert np.allclose(pred.cov[j, 1::2], c[:10], atol=1e-12)
                    assert np.allclose(pred.mean[j, 2::2], 0.5 * (m[:9] + m[1:10]), atol=1e-12)
                    assert np.allclose(pred.cov[j, 2::2], 0.5 * (c[:9] + c[1:10]), atol=1e-12)
                    obs = ep.people_pos[f_now, col]
                    assert np.allclose(pred.mean[j, 0], 0.5 * (obs + m[0]), atol=1e-12)
                    assert np.allclose(pred.cov[j, 0], 0.5 * c[0], atol=1e-12)
                else:          # tau = 0.4, 0.6, ..., 4.2: knots at even h
                    assert np.allclose(pred.mean[j, 0::2], m[:10], atol=1e-12)
                    assert np.allclose(pred.cov[j, 0::2], c[:10], atol=1e-12)
                    assert np.allclose(pred.mean[j, 1::2], 0.5 * (m[:10] + m[1:11]), atol=1e-12)
                n_cmp += 1
    print(f"1-2 knots and interpolation match the file: {n_cmp} person predictions checked")

    # 3: causality
    for ep in episodes[:10]:
        for t in (1.2, 1.4, 6.0):
            a = EpisodeSim(ep, cfg, store)
            a.t = t
            pa = a.predict()
            ep2 = copy.copy(ep)
            ep2.people_pos = ep.people_pos.copy()
            f_now = ep.hist_frames + int(np.floor(t / ep.dt + 1e-9))
            ep2.people_pos[f_now + 1:] += 5.0
            b = EpisodeSim(ep2, cfg, store)
            b.t = t
            pb = b.predict()
            assert np.array_equal(pa.idx, pb.idx) and np.allclose(pa.mean, pb.mean) and np.allclose(pa.cov, pb.cov)
    print("3   causality: moving people after the current frame does not change the prediction")

    # 4: sweep over every step of every episode
    n_steps = n_pred = n_fb = 0
    min_eig = np.inf
    max_asym = 0.0
    for ep in episodes:
        s_tpp, s_cv = EpisodeSim(ep, cfg, store), EpisodeSim(ep, cfg_cv)
        while s_tpp.t <= s_tpp.timeout + 1e-9:
            p, q = s_tpp.predict(), s_cv.predict()
            assert np.array_equal(p.idx, q.idx) and np.array_equal(p.fallback, q.fallback)
            f_now = ep.hist_frames + int(np.floor(s_tpp.t / ep.dt + 1e-9))
            seen_once = np.isnan(ep.people_pos[f_now - 1, p.idx, 0])
            assert np.array_equal(p.fallback, seen_once)
            if len(p.idx):
                min_eig = min(min_eig, np.linalg.eigvalsh(p.cov).min())
                max_asym = max(max_asym, np.abs(p.cov - p.cov.swapaxes(-1, -2)).max())
            n_steps += 1
            n_pred += len(p.idx)
            n_fb += int(p.fallback.sum())
            if s_tpp.t + s_tpp.dt_plan > s_tpp.timeout + 1e-9:
                break
            s_tpp.t = s_cv.t = round(s_tpp.t + s_tpp.dt_plan, 9)
    assert min_eig >= -1e-12 and max_asym < 1e-12
    print(f"4   sweep: {len(episodes)} episodes, {n_steps} steps, {n_pred} person predictions, "
          f"{n_fb} fallback ({100 * n_fb / n_pred:.1f}%); cv and tpp predict the same people; "
          f"min eigenvalue {min_eig:.2e}, max asymmetry {max_asym:.1e}")

    # 5: no extrapolation
    cfg_long = copy.deepcopy(cfg)
    cfg_long["common"]["horizon"] = 23        # 4.6 s; at a half step tau reaches 4.8 -> ok
    s = EpisodeSim(episodes[0], cfg_long, store)
    s.t = 0.2
    s.predict()
    cfg_long["common"]["horizon"] = 24        # 4.8 s; at a half step tau reaches 5.0 -> error
    s = EpisodeSim(episodes[0], cfg_long, store)
    s.t = 0.2
    try:
        s.predict()
        raise AssertionError("expected an error past 4.8 s")
    except ValueError as e:
        print(f"5   no extrapolation: {e}")
    print("all checks passed")


if __name__ == "__main__":
    main()
