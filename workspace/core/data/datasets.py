"""One entry point for every dataset: ``make_dataset(name, split, ...)``.

Split names are always the standard ``train`` / ``val`` / ``test``
(train = learn weights, val = development checks, test = final evaluation, once).
Each dataset maps them onto whatever trajdata needs.

Registered datasets
-------------------
``eth_ucy``       ETH/UCY pedestrians, leave-one-out. ``holdout`` picks the held-out
                  location (eth | hotel | univ | zara1 | zara2):
                  train -> <holdout>-train_loo, val -> -val_loo, test -> -test_loo.
``av2_filtered``  Our curated vehicle-only AV2 subset (filtered_data/). Needs the
                  symlinked roots from ``python -m core.data.splits`` first.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from torch.utils.data import DataLoader
from trajdata import AgentType, UnifiedDataset

from core import PROJECT_ROOT
from core.data.batch import OBS_FORMAT, SceneBatch
from core.data.splits import AV2_ROOTS

SPLITS = ("train", "val", "test")
DEFAULT_CACHE = PROJECT_ROOT / "cache" / "trajdata"
ETH_UCY_RAW = PROJECT_ROOT / "adaptive-prediction" / "experiments" / "pedestrians" / "raw"
ETH_UCY_HOLDOUTS = ("eth", "hotel", "univ", "zara1", "zara2")


class _ConstRadius:
    """Picklable default factory (a lambda would break DataLoader worker processes)."""

    def __init__(self, radius: float):
        self.radius = radius

    def __call__(self) -> float:
        return self.radius


@dataclass
class _Resolved:
    desired_data: List[str]
    data_dirs: Dict[str, str]
    cache_location: Path
    defaults: Dict[str, Any] = field(default_factory=dict)


def _eth_ucy(split: str, cache_dir: Path, holdout: str = "univ", raw_dir: Path = ETH_UCY_RAW) -> _Resolved:
    if holdout not in ETH_UCY_HOLDOUTS:
        raise ValueError(f"holdout must be one of {ETH_UCY_HOLDOUTS}, got {holdout!r}")
    env = f"eupeds_{holdout}"
    part = {"train": "train_loo", "val": "val_loo", "test": "test_loo"}[split]
    return _Resolved(
        desired_data=[f"{env}-{part}"],
        data_dirs={env: str(raw_dir)},
        cache_location=cache_dir,
        defaults=dict(only_predict=[AgentType.PEDESTRIAN], neighbor_radius=10.0, include_lanes=False),
    )


def _av2_filtered(split: str, cache_dir: Path, roots_dir: Path = AV2_ROOTS) -> _Resolved:
    root, tag, cache_name = {
        "train": ("dev", "train", "av2_dev"),
        "val": ("dev", "val", "av2_dev"),
        "test": ("eval", "val", "av2_eval"),  # our test is served to trajdata as "val"
    }[split]
    root_path = Path(roots_dir) / root
    if not (root_path / tag).is_dir() or not any((root_path / tag).iterdir()):
        raise FileNotFoundError(
            f"{root_path / tag} is missing or empty. Build the roots first: python -m core.data.splits"
        )
    return _Resolved(
        desired_data=[f"av2_motion_forecasting-{tag}"],
        data_dirs={"av2_motion_forecasting": str(root_path)},
        # Separate caches: both roots share trajdata's env name.
        cache_location=cache_dir / cache_name,
        defaults=dict(only_predict=[AgentType.VEHICLE], neighbor_radius=30.0, include_lanes=True),
    )


DATASETS: Dict[str, Callable[..., _Resolved]] = {
    "eth_ucy": _eth_ucy,
    "av2_filtered": _av2_filtered,
}


def make_dataset(
    name: str,
    split: str,
    *,
    history_sec: float,
    future_sec: float,
    cache_dir: Path = DEFAULT_CACHE,
    neighbor_radius: Optional[float] = None,
    only_predict: Optional[List[AgentType]] = None,
    include_lanes: Optional[bool] = None,
    num_workers: int = 0,
    verbose: bool = False,
    dataset_options: Optional[Dict[str, Any]] = None,
    **trajdata_kwargs: Any,
) -> UnifiedDataset:
    """Build a trajdata ``UnifiedDataset`` for ``name``/``split``.

    History and future lengths are exact (min = max). ``dataset_options`` go to the
    dataset resolver (e.g. ``{"holdout": "zara1"}`` for eth_ucy). Extra keyword
    arguments are passed straight to ``UnifiedDataset``.
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}. Registered: {sorted(DATASETS)}")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    r = DATASETS[name](split, Path(cache_dir), **(dataset_options or {}))
    radius = neighbor_radius if neighbor_radius is not None else r.defaults["neighbor_radius"]
    lanes = include_lanes if include_lanes is not None else r.defaults["include_lanes"]

    kwargs: Dict[str, Any] = dict(
        desired_data=r.desired_data,
        data_dirs=r.data_dirs,
        cache_location=str(r.cache_location),
        centric="agent",
        history_sec=(history_sec, history_sec),
        future_sec=(future_sec, future_sec),
        obs_format=OBS_FORMAT,
        only_predict=only_predict if only_predict is not None else r.defaults["only_predict"],
        agent_interaction_distances=defaultdict(_ConstRadius(radius)),
        incl_vector_map=lanes,
        num_workers=num_workers,
        verbose=verbose,
    )
    if lanes:
        # "collate": True is required, otherwise trajdata strips vec_map from every sample.
        kwargs["vector_map_params"] = {
            "incl_road_lanes": True,
            "incl_road_areas": False,
            "incl_ped_crosswalks": False,
            "incl_ped_walkways": False,
            "collate": True,
            "keep_in_memory": True,
        }
    kwargs.update(trajdata_kwargs)
    return UnifiedDataset(**kwargs)


class _SceneBatchCollate:
    """Picklable collate: trajdata collate -> SceneBatch (works with worker processes)."""

    def __init__(self, dataset: UnifiedDataset, lane_kwargs: Dict[str, Any]):
        self.base = dataset.get_collate_fn()
        self.lane_kwargs = lane_kwargs

    def __call__(self, elements) -> SceneBatch:
        return SceneBatch.from_agent_batch(self.base(elements), **self.lane_kwargs)


def make_loader(
    dataset: UnifiedDataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    lane_kwargs: Optional[Dict[str, Any]] = None,
    **loader_kwargs: Any,
) -> DataLoader:
    """DataLoader that yields ``SceneBatch`` objects."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_SceneBatchCollate(dataset, lane_kwargs or {}),
        **loader_kwargs,
    )
