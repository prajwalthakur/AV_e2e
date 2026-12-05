"""Filter raw AV2 motion-forecasting scenarios down to a small, "interesting",
strictly vehicle-to-vehicle subset.

Scope is vehicle-only: the focal (ego) track must itself be of object_type
"vehicle", and any scenario containing a pedestrian, cyclist, or
motorcyclist ANYWHERE (not just near the ego) is dropped entirely. Only
vehicle/bus agents count toward the interaction signal. This is a strict
filter (not just "ignore them for scoring") so filtered_data never contains
pedestrian/cyclist/motorcyclist dynamics at all.

Ranks each surviving scenario by two signals and combines them:
  - curvature_score:   total heading change (turning angle, radians) of the
                        focal track. High = the ego takes a real turn/lane
                        change rather than driving straight.
  - interaction_score: average number of other vehicles/buses within
                        --interaction-radius meters of the focal track per
                        timestep. High = the ego's future is plausibly
                        influenced by nearby traffic (following, yielding,
                        merging, crossing), not driving in isolation.
Both are percentile-ranked within the pool and combined with
--curvature-weight / --interaction-weight (default 0.5/0.5).

Split provenance:
  - filtered_data/train (--n-train) and filtered_data/val (--n-val) are both
    carved from the raw AV2 `train` split (disjoint, score-interleaved), since
    that pool is large enough to hold both after the strict vehicle-only filter.
  - filtered_data/test (--n-test) is carved from the raw AV2 `val` split (which
    has full labeled futures, unlike AV2's official masked test split). Pass
    --n-test -1 (the default) to keep every scenario that survives the filter
    there, since that pool is small.

Deduplication / leakage control:
  AV2 contains (a) the same scenario stored twice under different IDs (sometimes
  with positions differing by a few mm, so exact hashing misses them) and (b)
  overlapping 11 s windows of the same drive. Both are detected from the recording
  vehicle's own track ("AV"), which every scenario contains: two scenarios overlap
  iff their AV positions coincide after aligning start times. Overlapping scenarios
  form a `drive_group`. Then:
    - one scenario is kept per (drive_group, focal vehicle) inside each split;
    - train/val drop every drive_group that appears in the raw AV2 val pool (test);
    - train/val are interleaved so no drive_group spans both.
  The script asserts no drive_group is shared between splits before exporting.
  Manifests include drive_group. Raw pools are cached in <output-root>/pools/.

AV2's official `test` split is skipped by default (--n-official-test 0) since
its future is masked and only scorable via Argoverse's hidden leaderboard;
pass a positive value only if prepping a real leaderboard submission (output
goes to filtered_data/official_test to avoid confusion with the local test
set above).

Usage:
    python filtering.py
    python filtering.py --n-train 12000 --n-val 8000 --n-test -1 --overwrite
    python filtering.py --overwrite --reuse-pools   # re-split without rescanning raw AV2
"""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_DATA_ROOT = Path("/workspace/workspace/data/av2")
DEFAULT_OUTPUT_ROOT = Path("/workspace/workspace/filtered_data")
VEHICLE_LIKE_TYPES = {"vehicle", "bus"}
VRU_TYPES = {"pedestrian", "cyclist", "motorcyclist"}

# Overlap / duplicate detection (see find_drive_groups)
AV2_TOTAL_STEPS = 110
AV2_STEPS_PER_S = 10
OVERLAP_WINDOW_S = 11.0  # scenarios further apart in time can't share timesteps
# Same drive => AV paths coincide (~2,660 candidate pairs < 0.1 m, a tail up to ~1 m from
# timing jitter). Two different vehicles can't be < 1 m apart at the same moment, so 1 m
# errs toward "same drive", which costs a few scenarios but never leaks.
AV_MATCH_TOL_M = 1.0
MIN_SHARED_STEPS = 3


def scenario_features(scenario_dir: Path, min_timesteps: int, interaction_radius: float):
    """Return a dict of per-scenario features, or None if the scenario is unusable
    or contains a pedestrian/cyclist/motorcyclist anywhere in the scene."""
    scenario_id = scenario_dir.name
    parquet_path = scenario_dir / f"scenario_{scenario_id}.parquet"
    if not parquet_path.exists():
        return None

    df = pd.read_parquet(
        parquet_path,
        columns=[
            "track_id",
            "object_type",
            "focal_track_id",
            "timestep",
            "position_x",
            "position_y",
            "heading",
            "start_timestamp",
            "city",
        ],
    )
    focal_id = df["focal_track_id"].iloc[0]
    focal = df[df["track_id"] == focal_id].sort_values("timestep")
    if len(focal) < min_timesteps:
        return None
    if focal["object_type"].iloc[0] != "vehicle":
        return None
    if df["object_type"].isin(VRU_TYPES).any():
        return None

    heading = focal["heading"].to_numpy()
    diffs = np.diff(heading)
    diffs = (diffs + np.pi) % (2 * np.pi) - np.pi  # wrap to [-pi, pi]
    curvature_score = float(np.abs(diffs).sum())

    others = df[(df["track_id"] != focal_id) & (df["object_type"].isin(VEHICLE_LIKE_TYPES))]
    merged = others.merge(
        focal[["timestep", "position_x", "position_y"]],
        on="timestep",
        suffixes=("", "_focal"),
    )
    if merged.empty:
        interaction_score = 0.0
        min_agent_distance = float("nan")
        num_nearby_agents = 0
    else:
        dx = merged["position_x"] - merged["position_x_focal"]
        dy = merged["position_y"] - merged["position_y_focal"]
        dist = np.hypot(dx.to_numpy(), dy.to_numpy())
        near = dist < interaction_radius
        interaction_score = float(near.sum()) / len(focal)
        min_agent_distance = float(dist.min())
        num_nearby_agents = int(merged.loc[near, "track_id"].nunique())

    av = df[df["track_id"] == "AV"].sort_values("timestep")
    av_xy = np.full((AV2_TOTAL_STEPS, 2), np.nan, dtype=np.float32)
    av = av[av["timestep"] < AV2_TOTAL_STEPS]
    av_xy[av["timestep"].to_numpy()] = av[["position_x", "position_y"]].to_numpy(dtype=np.float32)

    return {
        "scenario_id": scenario_id,
        "curvature_score": curvature_score,
        "interaction_score": interaction_score,
        "min_agent_distance": min_agent_distance,
        "num_nearby_agents": num_nearby_agents,
        "num_points": len(focal),
        "focal_track_id": str(focal_id),
        "city": str(df["city"].iloc[0]),
        "start_timestamp": float(df["start_timestamp"].iloc[0]),
        "_av_xy": av_xy,  # popped by scan_split; used for overlap detection
    }


def scan_split(split_dir: Path, min_timesteps: int, interaction_radius: float, workers: int):
    """Features for every scenario in split_dir that survives the filter, plus the
    recording vehicle's (AV) track per scenario: (df, {scenario_id: [110, 2] array})."""
    scenario_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
    results, av_tracks = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(scenario_features, d, min_timesteps, interaction_radius)
            for d in scenario_dirs
        ]
        for f in tqdm(futures, desc=f"scanning {split_dir.name}", unit="scenario"):
            r = f.result()
            if r is not None:
                av_tracks[r["scenario_id"]] = r.pop("_av_xy")
                results.append(r)
    return pd.DataFrame(results), av_tracks


def load_or_scan_pool(
    split_dir: Path, pool_csv: Path, reuse: bool, min_timesteps: int, interaction_radius: float, workers: int
):
    """Scanning ~200k raw scenarios takes a few minutes, so the surviving pool's
    features (pool_csv) and AV tracks (same name, .npz) are saved and can be reused
    with --reuse-pools (only valid if --min-timesteps / --interaction-radius are unchanged)."""
    av_npz = pool_csv.with_suffix(".av_tracks.npz")
    if reuse and pool_csv.exists() and av_npz.exists():
        print(f"reusing scanned pool {pool_csv}")
        with np.load(av_npz) as z:
            return pd.read_csv(pool_csv, dtype={"focal_track_id": str}), {k: z[k] for k in z.files}
    df, av_tracks = scan_split(split_dir, min_timesteps, interaction_radius, workers)
    pool_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(pool_csv, index=False)
    np.savez_compressed(av_npz, **av_tracks)
    return df, av_tracks


def find_drive_groups(df: pd.DataFrame, av_tracks: dict) -> np.ndarray:
    """Group scenarios that come from the same drive at overlapping times.

    AV2 contains (a) the same scenario stored twice under different IDs, sometimes
    with positions differing by a few mm, and (b) overlapping 11 s windows of one
    drive, where one scenario's future is another's history. Both leak information
    if split across train/val/test. Every scenario contains the recording vehicle's
    track ("AV"); two scenarios overlap iff, after shifting by their start-time
    difference, their AV positions coincide (median < AV_MATCH_TOL_M over at least
    MIN_SHARED_STEPS shared timesteps). Overlapping scenarios are joined
    transitively (union-find); returns a group id per row of df.
    """
    parent = np.arange(len(df))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = df["scenario_id"].to_numpy()
    for _, g in df.groupby("city"):
        g = g.sort_values("start_timestamp")
        rows = g.index.to_numpy()
        ts = g["start_timestamp"].to_numpy() / 1e9  # ns -> s
        for a in range(len(g)):
            av_a = av_tracks[ids[rows[a]]]
            b = a + 1
            while b < len(g) and ts[b] - ts[a] < OVERLAP_WINDOW_S:
                # Start times aren't on the 0.1 s grid, so compare at the exact offset:
                # B's step j happens at A's (fractional) step j + shift; interpolate A there.
                shift = (ts[b] - ts[a]) * AV2_STEPS_PER_S
                j = np.arange(AV2_TOTAL_STEPS)
                pos = j + shift
                ok = pos <= AV2_TOTAL_STEPS - 1
                if ok.sum() >= MIN_SHARED_STEPS:
                    av_b = av_tracks[ids[rows[b]]]
                    a_x = np.interp(pos[ok], j, av_a[:, 0], left=np.nan, right=np.nan)
                    a_y = np.interp(pos[ok], j, av_a[:, 1], left=np.nan, right=np.nan)
                    d = np.hypot(a_x - av_b[ok, 0], a_y - av_b[ok, 1])
                    d = d[~np.isnan(d)]
                    if len(d) >= MIN_SHARED_STEPS and np.median(d) < AV_MATCH_TOL_M:
                        parent[find(rows[a])] = find(rows[b])
                b += 1
    return np.array([find(i) for i in range(len(df))])


def add_ranks(df: pd.DataFrame):
    """Percentile ranks within the (already deduplicated) pool."""
    df = df.copy()
    df["curvature_rank"] = df["curvature_score"].rank(pct=True)
    df["interaction_rank"] = df["interaction_score"].rank(pct=True)
    return df


def collapse_duplicates(df: pd.DataFrame, name: str, exclude_groups: set = frozenset()):
    """Drop rows whose drive_group is in exclude_groups (overlaps the test set), then keep
    one scenario per (drive_group, focal vehicle): the same vehicle in the same drive at
    overlapping times is the same sample. Different focal vehicles of one drive are kept,
    since they're in the same split anyway."""
    n0 = len(df)
    cross = df["drive_group"].isin(exclude_groups)
    df = df[~cross]
    n1 = len(df)
    df = df.drop_duplicates(["drive_group", "focal_track_id"], keep="first")
    print(
        f"{name}: {n0} survivors -> dropped {int(cross.sum())} overlapping the test set, "
        f"{n1 - len(df)} duplicates/overlapping windows of the same vehicle -> {len(df)} kept"
    )
    return df


def group_aware_interleave(df_sorted: pd.DataFrame, n_a: int, n_b: int):
    """interleave_split, then move whole drive groups so no group spans both subsets.

    A conflicting group goes entirely to the subset holding its best-ranked member.
    Sizes are then restored by moving the lowest-ranked single-member groups across.
    """
    a, b = interleave_split(df_sorted, n_a, n_b)
    pool = pd.concat([a.assign(_side="a"), b.assign(_side="b")]).sort_values("combined_score", ascending=False)
    first_side = pool.groupby("drive_group")["_side"].first()
    pool["_side"] = pool["drive_group"].map(first_side)

    sizes = pool.groupby("drive_group")["drive_group"].transform("size")
    for _ in range(len(pool)):
        n_side_a = int((pool["_side"] == "a").sum())
        if n_side_a == n_a:
            break
        src, dst = ("a", "b") if n_side_a > n_a else ("b", "a")
        movable = pool[(pool["_side"] == src) & (sizes == 1)]
        pool.loc[movable.index[-1], "_side"] = dst  # lowest-ranked singleton
    a = pool[pool["_side"] == "a"].drop(columns="_side")
    b = pool[pool["_side"] == "b"].drop(columns="_side")
    return a, b


def add_combined_score(df: pd.DataFrame, curvature_weight: float, interaction_weight: float):
    df = df.copy()
    df["combined_score"] = (
        curvature_weight * df["curvature_rank"] + interaction_weight * df["interaction_rank"]
    )
    return df.sort_values("combined_score", ascending=False).reset_index(drop=True)


def interleave_split(df_sorted: pd.DataFrame, n_a: int, n_b: int):
    """Split the top (n_a + n_b) rows of a score-sorted df into two score-interleaved,
    disjoint subsets of exactly n_a and n_b rows (so both have a similar score spread
    instead of one getting only the top scores and the other only the tail)."""
    total = n_a + n_b
    pool = df_sorted.head(total).reset_index(drop=True)
    if n_a <= 0:
        return pool.iloc[0:0], pool
    if n_b <= 0:
        return pool, pool.iloc[0:0]

    a_positions = np.unique(np.linspace(0, len(pool) - 1, n_a).astype(int))
    while len(a_positions) < n_a:
        remaining = np.setdiff1d(np.arange(len(pool)), a_positions)
        a_positions = np.union1d(a_positions, remaining[: n_a - len(a_positions)])
    a_mask = np.zeros(len(pool), dtype=bool)
    a_mask[a_positions] = True
    return pool[a_mask], pool[~a_mask]


def export_scenarios(
    selected: pd.DataFrame,
    src_split_dir: Path,
    out_dir: Path,
    manifest_name: str,
    link: bool,
    overwrite: bool,
):
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for scenario_id in tqdm(
        selected["scenario_id"], desc=f"exporting {out_dir.name}", unit="scenario"
    ):
        src = src_split_dir / scenario_id
        dst = out_dir / scenario_id
        if dst.exists() or dst.is_symlink():
            continue
        if link:
            dst.symlink_to(src, target_is_directory=True)
        else:
            shutil.copytree(src, dst)

    selected.to_csv(out_dir.parent / manifest_name, index=False)
    print(
        f"{out_dir.name}: {len(selected)} scenarios "
        f"(curvature {selected['curvature_score'].min():.2f}-{selected['curvature_score'].max():.2f} rad, "
        f"interaction {selected['interaction_score'].min():.2f}-{selected['interaction_score'].max():.2f} agents/step)"
    )


def run_main_splits(
    n_train: int,
    n_val: int,
    n_test: int,
    data_root: Path,
    output_root: Path,
    min_timesteps: int,
    interaction_radius: float,
    curvature_weight: float,
    interaction_weight: float,
    workers: int,
    link: bool,
    overwrite: bool,
    reuse_pools: bool,
    dry_run: bool = False,
):
    """Build train/val/test with no duplicate scenarios inside or across splits.

    - test comes from the raw AV2 `val` split (full labeled futures). Duplicates
      inside it are collapsed to one copy. n_test <= 0 keeps every unique survivor.
    - train and val are carved (disjoint, score-interleaved) from the raw AV2 `train`
      split, after removing (a) every scenario that duplicates one in the test pool
      and (b) internal duplicates. Deduplicating *before* interleaving matters:
      duplicates have identical scores, sit next to each other in the ranking, and
      interleaving would otherwise put one copy in train and the other in val.
    """
    test_dir, trainval_dir = data_root / "val", data_root / "train"
    pools_dir = output_root / "pools"

    # --- scan both raw pools and group overlapping scenarios across them ----------
    test_pool, test_av = load_or_scan_pool(
        test_dir, pools_dir / "raw_val_pool.csv", reuse_pools, min_timesteps, interaction_radius, workers
    )
    tv_pool, tv_av = load_or_scan_pool(
        trainval_dir, pools_dir / "raw_train_pool.csv", reuse_pools, min_timesteps, interaction_radius, workers
    )
    both = pd.concat([test_pool.assign(_pool="test"), tv_pool.assign(_pool="trainval")], ignore_index=True)
    both["drive_group"] = find_drive_groups(both, {**test_av, **tv_av})
    test_pool = both[both["_pool"] == "test"].drop(columns="_pool")
    tv_pool = both[both["_pool"] == "trainval"].drop(columns="_pool")

    # --- test (raw AV2 val): all unique survivors --------------------------------
    test_ranked = add_combined_score(add_ranks(test_pool), curvature_weight, interaction_weight)
    test_ranked = collapse_duplicates(test_ranked, "test pool (raw AV2 val)")
    test_sel = test_ranked if n_test < 0 else test_ranked.head(n_test)

    # --- train/val (raw AV2 train), minus anything overlapping the test pool ------
    # Exclude groups of the whole test *pool*, not only the selected test rows, so
    # train/val never share a drive with raw AV2 val.
    tv_ranked = add_combined_score(add_ranks(tv_pool), curvature_weight, interaction_weight)
    tv_ranked = collapse_duplicates(
        tv_ranked, "train/val pool (raw AV2 train)", exclude_groups=set(test_pool["drive_group"])
    )
    tv_ranked = add_combined_score(add_ranks(tv_ranked), curvature_weight, interaction_weight)
    if len(tv_ranked) < n_train + n_val:
        print(
            f"warning: only {len(tv_ranked)} unique scenarios available, "
            f"fewer than requested n_train+n_val={n_train + n_val}"
        )
    train_sel, val_sel = group_aware_interleave(tv_ranked, n_train, n_val)

    # --- verify, then export -------------------------------------------------------
    splits = {"train": train_sel, "val": val_sel, "test": test_sel}
    for name, sel in splits.items():
        assert sel["scenario_id"].is_unique, f"duplicate scenario_id inside {name}"
        assert not sel.duplicated(["drive_group", "focal_track_id"]).any(), f"duplicate sample inside {name}"
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = set(splits[a]["drive_group"]) & set(splits[b]["drive_group"])
            assert not shared, f"{len(shared)} drives shared between {a} and {b}"
    assert len(train_sel) == n_train and len(val_sel) == n_val, "train/val sizes changed"
    print(
        f"verified: no duplicate or overlapping scenarios across splits "
        f"(train {len(train_sel)}, val {len(val_sel)}, test {len(test_sel)})"
    )
    if dry_run:
        print("dry run: nothing exported")
        return splits

    if n_train > 0:
        export_scenarios(train_sel, trainval_dir, output_root / "train", "train_manifest.csv", link, overwrite)
    if n_val > 0:
        export_scenarios(val_sel, trainval_dir, output_root / "val", "val_manifest.csv", link, overwrite)
    if n_test != 0:
        export_scenarios(test_sel, test_dir, output_root / "test", "test_manifest.csv", link, overwrite)


def run_official_test(
    n_select: int,
    data_root: Path,
    output_root: Path,
    min_timesteps: int,
    interaction_radius: float,
    curvature_weight: float,
    interaction_weight: float,
    workers: int,
    link: bool,
    overwrite: bool,
):
    if n_select <= 0:
        print("skip official_test: n_official_test=0")
        return

    split_dir = data_root / "test"
    if not split_dir.exists():
        print(f"skip official_test: {split_dir} does not exist")
        return

    pool, av_tracks = scan_split(split_dir, min_timesteps, interaction_radius, workers)
    if pool.empty:
        print("skip official_test: no usable scenarios found")
        return

    pool["drive_group"] = find_drive_groups(pool, av_tracks)
    ranked = add_combined_score(add_ranks(pool), curvature_weight, interaction_weight)
    ranked = collapse_duplicates(ranked, "official_test")
    selected = ranked.head(n_select)
    export_scenarios(selected, split_dir, output_root / "official_test", "official_test_manifest.csv", link, overwrite)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--n-train", type=int, default=12000)
    parser.add_argument("--n-val", type=int, default=8000)
    parser.add_argument(
        "--n-test",
        type=int,
        default=-1,
        help="scenarios to keep from the raw AV2 val split; -1 = keep all that survive the filter",
    )
    parser.add_argument(
        "--n-official-test",
        type=int,
        default=0,
        help="scenarios to prep from AV2's raw (label-masked) test split, for leaderboard submission only",
    )
    parser.add_argument("--interaction-radius", type=float, default=20.0, help="meters")
    parser.add_argument("--curvature-weight", type=float, default=0.5)
    parser.add_argument("--interaction-weight", type=float, default=0.5)
    parser.add_argument("--min-timesteps", type=int, default=50)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--link",
        action="store_true",
        help="symlink scenario dirs instead of copying (faster, saves disk)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="wipe existing output dir before exporting",
    )
    parser.add_argument(
        "--reuse-pools",
        action="store_true",
        help="reuse <output-root>/pools/*.csv from a previous scan instead of rescanning raw AV2 "
        "(only valid if --min-timesteps / --interaction-radius are unchanged)",
    )
    parser.add_argument("--dry-run", action="store_true", help="build and verify the splits, but export nothing")
    args = parser.parse_args()

    run_main_splits(
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        data_root=args.data_root,
        output_root=args.output_root,
        min_timesteps=args.min_timesteps,
        interaction_radius=args.interaction_radius,
        curvature_weight=args.curvature_weight,
        interaction_weight=args.interaction_weight,
        workers=args.workers,
        link=args.link,
        overwrite=args.overwrite,
        reuse_pools=args.reuse_pools,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        return

    run_official_test(
        n_select=args.n_official_test,
        data_root=args.data_root,
        output_root=args.output_root,
        min_timesteps=args.min_timesteps,
        interaction_radius=args.interaction_radius,
        curvature_weight=args.curvature_weight,
        interaction_weight=args.interaction_weight,
        workers=args.workers,
        link=args.link,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
