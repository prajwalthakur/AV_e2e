"""SceneBatch: the project's own batch format.

Model and paper code consume ``SceneBatch`` and never import trajdata. If trajdata's API
changes, only ``SceneBatch.from_agent_batch`` (and ``datasets.py``) need fixing.

Conventions
-----------
* Everything is in the **agent frame** of the predicted agent: origin at its current
  position, x-axis along its current heading (trajdata ``centric="agent"``).
* State channels follow ``OBS_FORMAT``: x, y, vx, vy, ax, ay, sin(h), cos(h).
* trajdata pads missing steps/agents with NaN. Here NaNs are replaced by 0 and validity
  is carried in explicit boolean masks, so tensors are always safe to feed to a model.
* History is padded at the front (oldest steps missing); the last history index is
  always the current timestep. Futures are padded at the end.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor

OBS_FORMAT = "x,y,xd,yd,xdd,ydd,s,c"
STATE_DIM = 8
POS = slice(0, 2)
VEL = slice(2, 4)


def _clean(x: Tensor) -> tuple[Tensor, Tensor]:
    """Return (x with NaN -> 0, validity mask over the last dim)."""
    x = torch.as_tensor(x).float()
    valid = ~torch.isnan(x).any(dim=-1)
    return torch.nan_to_num(x, nan=0.0), valid


@dataclass
class SceneBatch:
    # Predicted ("ego") agent
    ego_hist: Tensor  # [B, Th, 8]
    ego_hist_mask: Tensor  # [B, Th] bool
    ego_fut: Tensor  # [B, Tf, 8]
    ego_fut_mask: Tensor  # [B, Tf] bool
    agent_type: Tensor  # [B] (trajdata AgentType ints)

    # Neighbours (padded to the max neighbour count M in the batch)
    neigh_hist: Tensor  # [B, M, Th, 8]
    neigh_hist_mask: Tensor  # [B, M, Th] bool
    neigh_fut: Tensor  # [B, M, Tf, 8]
    neigh_fut_mask: Tensor  # [B, M, Tf] bool
    neigh_mask: Tensor  # [B, M] bool, True for real neighbours
    neigh_types: Tensor  # [B, M]

    # Scene info
    dt: Tensor  # [B] seconds
    world_from_agent: Tensor  # [B, 3, 3] homogeneous 2D transform
    scene_ids: List[str]
    agent_names: List[str]
    scene_ts: Tensor  # [B] timestep index of "now" within the scene

    # Map (None for map-less datasets such as ETH/UCY)
    lanes: Optional[Tensor] = None  # [B, K, P, 2] lane centerlines, agent frame
    lane_mask: Optional[Tensor] = None  # [B, K] bool

    # ------------------------------------------------------------------ helpers
    @property
    def batch_size(self) -> int:
        return self.ego_hist.shape[0]

    @property
    def ego_hist_pos(self) -> Tensor:
        return self.ego_hist[..., POS]

    @property
    def ego_fut_pos(self) -> Tensor:
        return self.ego_fut[..., POS]

    @property
    def ego_curr(self) -> Tensor:
        """Current ego state [B, 8] (≈ zeros position / unit heading in the agent frame)."""
        return self.ego_hist[:, -1]

    def to(self, device) -> "SceneBatch":
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, Tensor):
                setattr(self, f.name, v.to(device))
        return self

    # --------------------------------------------------------------- conversion
    @classmethod
    def from_agent_batch(
        cls,
        batch,
        *,
        lane_radius: float = 50.0,
        max_lanes: int = 16,
        points_per_lane: int = 20,
    ) -> "SceneBatch":
        """Convert a trajdata ``AgentBatch`` (built with ``obs_format=OBS_FORMAT``)."""
        ego_hist, ego_hist_mask = _clean(batch.agent_hist)
        ego_fut, ego_fut_mask = _clean(batch.agent_fut)
        neigh_hist, neigh_hist_mask = _clean(batch.neigh_hist)
        neigh_fut, neigh_fut_mask = _clean(batch.neigh_fut)

        B = ego_hist.shape[0]
        M = neigh_hist.shape[1]
        neigh_mask = torch.arange(M)[None, :] < batch.num_neigh[:, None]

        agent_from_world = torch.as_tensor(batch.agents_from_world_tf).double()
        world_from_agent = torch.linalg.inv(agent_from_world).float()

        lanes = lane_mask = None
        if batch.vector_maps is not None:
            from core.data.lanes import lanes_in_agent_frame

            lane_arrs, mask_arrs = [], []
            for b in range(B):
                arr, m = lanes_in_agent_frame(
                    batch.vector_maps[b],
                    agent_from_world[b].numpy(),
                    radius=lane_radius,
                    max_lanes=max_lanes,
                    points_per_lane=points_per_lane,
                )
                lane_arrs.append(arr)
                mask_arrs.append(m)
            lanes = torch.from_numpy(np.stack(lane_arrs)).float()
            lane_mask = torch.from_numpy(np.stack(mask_arrs))

        scene_ids = list(batch.scene_ids) if batch.scene_ids is not None else [""] * B

        return cls(
            ego_hist=ego_hist,
            ego_hist_mask=ego_hist_mask,
            ego_fut=ego_fut,
            ego_fut_mask=ego_fut_mask,
            agent_type=torch.as_tensor(batch.agent_type),
            neigh_hist=neigh_hist,
            neigh_hist_mask=neigh_hist_mask & neigh_mask[..., None],
            neigh_fut=neigh_fut,
            neigh_fut_mask=neigh_fut_mask & neigh_mask[..., None],
            neigh_mask=neigh_mask,
            neigh_types=torch.as_tensor(batch.neigh_types),
            dt=torch.as_tensor(batch.dt).float(),
            world_from_agent=world_from_agent,
            scene_ids=scene_ids,
            agent_names=list(batch.agent_name),
            scene_ts=torch.as_tensor(batch.scene_ts),
            lanes=lanes,
            lane_mask=lane_mask,
        )
