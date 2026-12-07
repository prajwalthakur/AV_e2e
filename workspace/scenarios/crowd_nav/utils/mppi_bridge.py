#!/usr/bin/env python3
"""Bridge between the sim and the MPPI planners (vanilla | dra).

The sim predicts a varying number of people; the planners take a fixed [num_obs, H] block
with a mask (fixed shapes -> compiled once). pack() chooses who goes in; plan() calls the
planner and returns the sim's Plan plus a log record.
"""
from __future__ import annotations

import importlib
import time
from dataclasses import dataclass

import numpy as np

from .config import CONFIG_DIR, MPPI_CONFIG, load_config
from .sim import EpisodeSim, Plan, Prediction

# name -> (config file, planner module). The modules are imported inside MppiBridge, not
# here: they import JAX, and JAX must be configured (configure_jax) before its first use.
PLANNERS = {
    "dra": (MPPI_CONFIG, "..mppi_planner.mppi_planner.dyn_risk_mppi.dyn_risk_mppi_class"),
    "vanilla": (CONFIG_DIR / "vanilla_mppi_config.yaml", "..mppi_planner.mppi_planner.vanilla_mppi.mppi_class"),
}

@dataclass
class PlannerInput:
    """People in the planner's format: fixed slots (each slot holds one person of the scenario);
       mask True = a real person at that step."""
    mean: np.ndarray       # [n_max, H, 2]     unused slots: 0
    cov: np.ndarray        # [n_max, H, 2, 2]  unused slots: identity
    mask: np.ndarray       # [n_max, H] bool
    idx: np.ndarray        # [n] Episode.people_pos columns in slots 0..n-1
    n_dropped: int         # people within max_dist left out because the slots were full


class MppiBridge:
    def __init__(self, planner: str, seed: int, max_dist: float = 8.0, cfg: dict | None = None):
        """cfg: planner config (e.g. with overrides); default: the planner's config file."""
        if planner not in PLANNERS:
            raise ValueError(f"planner must be one of {list(PLANNERS)}, got {planner!r}")
        import jax
        cfg_path, module = PLANNERS[planner]
        MPPI = importlib.import_module(module, __package__).MPPI
        self.name, self.seed, self.max_dist = planner, seed, max_dist
        self.cfg = load_config(cfg_path) if cfg is None else cfg
        self._jax = jax
        self.mppi = MPPI(self.cfg, jax.random.PRNGKey(seed))
        self.n_max = self.mppi.num_obs
        self.H, self.dt = self.mppi.horizon_length, self.mppi.dt
        self.temperature0 = float(self.cfg["sampling"]["temperature"])

    def reset(self, episode_seed: int) -> None:
        """New episode: no warm start, empty command history, own random key (reproducible)."""
        self.mppi.key = self._jax.random.PRNGKey(self.seed + episode_seed)
        self.mppi.temperature = self.temperature0     # only changes if update_temperature is on
        self.mppi._init_mppi()
    
    def pack(self,sim:EpisodeSim,pred:Prediction| None)-> PlannerInput:
        """Nearest n_max people within max_dist of the robot (by their first predicted step)."""
        n_max,H = self.n_max,self.H
        mean = np.zeros((n_max,H,2)) # x, y
        cov = np.tile(np.eye(2),(n_max,H,1,1))
        mask = np.zeros((n_max,H),bool)
        if pred is None or len(pred.idx) == 0:
            return PlannerInput(mean,cov,mask,np.zeros(0,int),0)
        if pred.mean.shape[1] != H:
            raise ValueError(f"prediction has {pred.mean.shape[1]} steps, planner horizon is {H}") 
        valid = pred.valid
        if valid is None:
            valid = np.ones(pred.mean.shape[:2], bool)       
        d = np.linalg.norm(pred.mean[:,0]-sim.robot,axis=1)
        #d = np.linalg.norm(pred.mean - sim.robot, axis=2).min(axis=1)
        near = np.flatnonzero(d <= self.max_dist)
        order = near[np.argsort(d[near], kind="stable")]
        keep = order[:n_max]
        n = len(keep)
        mean[:n], cov[:n], mask[:n] = pred.mean[keep], pred.cov[keep], valid[keep]
        return PlannerInput(mean, cov, mask, pred.idx[keep], len(order) - n)
    
    def plan(self, sim: EpisodeSim, pred: Prediction | None) -> tuple[Plan, dict]:
        """One solve. Returns the sim's Plan (controls[0] is the command) and a log record."""
        inp = self.pack(sim, pred)
        goal = np.array([*sim.ep.goal, 0.0])                  # yaw unused (GoalAngleCritic off)
        t0 = time.perf_counter()
        _, states, rollouts = self.mppi.compute_control(sim.state.copy(), sim.u.copy(), goal,
                                                        inp.mean, inp.cov, inp.mask)
        solve_s = time.perf_counter() - t0
        start = sim.robot[None]                               # paths start at the robot
        plan = Plan(optimal=np.vstack([start, states[:, :2]]),
                    controls=np.asarray(self.mppi.u_seqs),
                    rollouts=np.concatenate([np.broadcast_to(start, (len(rollouts), 1, 2)),
                                             rollouts[:, :, :2]], axis=1))
        info = {**self.mppi.info, "solve_s": solve_s, "n_in": len(inp.idx),
                "n_dropped": inp.n_dropped, "idx": inp.idx}
        return plan, info