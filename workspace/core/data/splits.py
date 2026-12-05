"""Split handling that trajdata can't express directly.

AV2: our ``filtered_data/test`` comes from raw AV2 **val** and has ground-truth futures,
but trajdata loads only the 50 observed steps for any folder named ``test/`` (it assumes
AV2's official, future-less test split). So we build two symlinked roots:

    trajdata_roots/av2/dev/   train/<id> -> filtered_data/train/<id>
                              val/<id>   -> filtered_data/val/<id>
                              test/      (empty, required by the loader)
    trajdata_roots/av2/eval/  train/     (empty)
                              val/<id>   -> filtered_data/test/<id>   # our test, served as "val"
                              test/      (empty)

Only scenario *directories* are linked, so stray files (e.g. .mp4 renders) in
filtered_data can't be mistaken for scenarios.

ETH/UCY needs nothing here: trajdata's leave-one-out splits are used directly.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from core import PROJECT_ROOT

FILTERED_ROOT = PROJECT_ROOT / "filtered_data"
AV2_ROOTS = PROJECT_ROOT / "trajdata_roots" / "av2"

# (root name, trajdata split folder) <- filtered_data split
_LAYOUT = {
    "train": ("dev", "train"),
    "val": ("dev", "val"),
    "test": ("eval", "val"),
}


def build_av2_roots(
    filtered_root: Path = FILTERED_ROOT,
    roots_dir: Path = AV2_ROOTS,
    limit: Optional[int] = None,
) -> dict[str, int]:
    """Create/refresh the symlinked AV2 roots. ``limit`` links only N scenarios per split
    (for smoke tests; use a separate ``roots_dir`` so the real roots aren't truncated)."""
    for root in ("dev", "eval"):
        for sub in ("train", "val", "test"):
            (roots_dir / root / sub).mkdir(parents=True, exist_ok=True)

    counts = {}
    for split, (root, sub) in _LAYOUT.items():
        src_dir = filtered_root / split
        dst_dir = roots_dir / root / sub
        for old in dst_dir.iterdir():  # drop stale links so removed scenarios disappear
            if old.is_symlink():
                old.unlink()
        ids = sorted(p.name for p in src_dir.iterdir() if p.is_dir())
        if limit is not None:
            ids = ids[:limit]
        for sid in ids:
            os.symlink((src_dir / sid).resolve(), dst_dir / sid, target_is_directory=True)
        counts[split] = len(ids)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build symlinked trajdata roots for filtered AV2.")
    ap.add_argument("--filtered-root", type=Path, default=FILTERED_ROOT)
    ap.add_argument("--roots-dir", type=Path, default=AV2_ROOTS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    print(build_av2_roots(args.filtered_root, args.roots_dir, args.limit))
