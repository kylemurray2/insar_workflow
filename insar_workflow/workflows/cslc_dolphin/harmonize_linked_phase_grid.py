"""
Harmonize linked_phase georeferencing across dates for each Dolphin burst.

Why:
- Some runs can end up with per-date `.slc.tif` files in one burst that have
  slightly different geotransform origins. Interferograms formed from those
  misaligned rasters can show line/seam artifacts.

What this script does:
- Scans `results/dolphin_T*/<burst>/linked_phase/*.slc.tif`
- Chooses a reference transform per burst (most common transform tuple)
- Rewrites only outlier files in-place to use that reference transform

This edits metadata only (transform), not pixel values.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import rasterio
from affine import Affine


from insar_workflow.utils.project_config import get_dolphin_linked_phase_results_parent, load_project_config

TRACK_GLOB = "dolphin_T*"
DRY_RUN = True


def _transform_key(transform: Affine) -> tuple[float, float, float, float, float, float]:
    """Round to reduce floating noise before counting unique transforms."""
    return tuple(round(v, 9) for v in (transform.a, transform.b, transform.c, transform.d, transform.e, transform.f))


def _pick_reference_transform(tif_paths: list[Path]) -> Affine | None:
    keys: list[tuple[float, float, float, float, float, float]] = []
    for tif in tif_paths:
        with rasterio.open(tif) as src:
            keys.append(_transform_key(src.transform))

    if not keys:
        return None
    ref_key, _ = Counter(keys).most_common(1)[0]
    return Affine(*ref_key)


def _harmonize_burst_dir(linked_phase_dir: Path, dry_run: bool) -> tuple[int, int]:
    tif_paths = sorted(linked_phase_dir.glob("*.slc.tif"))
    if not tif_paths:
        return 0, 0

    ref_transform = _pick_reference_transform(tif_paths)
    if ref_transform is None:
        return 0, 0

    scanned = 0
    fixed = 0
    for tif in tif_paths:
        scanned += 1
        with rasterio.open(tif, "r+") as src:
            if _transform_key(src.transform) != _transform_key(ref_transform):
                if not dry_run:
                    src.transform = ref_transform
                fixed += 1
    return scanned, fixed


def main() -> None:
    cfg = load_project_config()
    results_parent = get_dolphin_linked_phase_results_parent(cfg)
    track_dirs = sorted(results_parent.glob(TRACK_GLOB))
    if not track_dirs:
        print(f"No track directories matching {results_parent / TRACK_GLOB}")
        return

    total_scanned = 0
    total_fixed = 0
    for track_dir in track_dirs:
        burst_dirs = sorted(track_dir.glob("*/linked_phase"))
        if not burst_dirs:
            continue
        track_scanned = 0
        track_fixed = 0
        for linked_phase_dir in burst_dirs:
            scanned, fixed = _harmonize_burst_dir(linked_phase_dir, dry_run=DRY_RUN)
            track_scanned += scanned
            track_fixed += fixed
        total_scanned += track_scanned
        total_fixed += track_fixed
        mode = "DRY-RUN" if DRY_RUN else "APPLIED"
        print(f"{mode} {track_dir.name}: scanned={track_scanned}, mismatched={track_fixed}")

    print(
        f"Done. scanned={total_scanned}, mismatched={total_fixed}, "
        f"mode={'DRY-RUN' if DRY_RUN else 'APPLIED'}"
    )


if __name__ == "__main__":
    main()
