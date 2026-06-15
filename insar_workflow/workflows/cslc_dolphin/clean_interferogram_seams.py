"""
Remove persistent seam/fill artifacts from Dolphin interferograms.

Method:
1) Count IFGs where each pixel looks like a processor fill (near 1+0j).
2) Keep pixels that pass a persistence threshold AND lie in *narrow vertical*
   column runs (typical burst/seam lines). Wide areas are rejected because
   ``1+0j`` also matches valid wrapped phase ~0 with unit amplitude — the old
   ``(count>=5) | (frac>=5%)`` rule falsely included ~percent-level stable phase.
3) Set masked `.int.tif` to 0+0j and `.int.cor.tif` coherence to 0.

Tune PERSIST_MIN_FRACTION / MAX_VERTICAL_COLUMN_RUN if needed for your stack.

Dry-run vs apply: set ``dolphin.seam_clean_dry_run`` in config.yaml (no CLI; see AGENTS.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio


from insar_workflow.utils.project_config import (
    get_dolphin_seam_clean_dry_run,
    get_dolphin_seam_interferogram_dirs,
    get_dolphin_seam_mask_max_ifgs,
    load_project_config,
)

# Fill-value detector for complex IFG pixels (processor seam fill; often ~unit real).
FILL_REAL = 1.0
FILL_IMAG = 0.0
FILL_ATOL = 1e-6

# Coarse persistence: pixel must be fill-like in at least this fraction of IFGs
# AND at least this many IFGs (both required — avoids OR-logic false positives).
PERSIST_MIN_FRACTION = 0.12
PERSIST_MIN_COUNT = 80

# After coarse mask, keep only columns that belong to a contiguous x-run of
# active columns with width <= this value (vertical seams are narrow; broad
# “always phase ~0” regions span many columns and are dropped).
MAX_VERTICAL_COLUMN_RUN = 48


def _fill_like_mask(cpx: np.ndarray) -> np.ndarray:
    return np.isclose(cpx.real, FILL_REAL, atol=FILL_ATOL) & np.isclose(cpx.imag, FILL_IMAG, atol=FILL_ATOL)


def _keep_narrow_vertical_column_runs(mask: np.ndarray, max_run_width: int) -> np.ndarray:
    """
    Keep mask pixels only where columns group into contiguous x-runs of width
    <= max_run_width and the run has at least one masked pixel per column.
    Drops wide masked regions (stable phase blobs).
    """
    _, w = mask.shape
    if w == 0:
        return mask

    has_any = mask.any(axis=0)
    refined = np.zeros_like(mask, dtype=bool)
    x = 0
    while x < w:
        if not has_any[x]:
            x += 1
            continue
        x0 = x
        while x < w and has_any[x]:
            x += 1
        run_w = x - x0
        if run_w <= max_run_width:
            refined[:, x0:x] = mask[:, x0:x]
    return refined


def _discover_pairs(ifg_dir: Path) -> list[tuple[Path, Path]]:
    int_files = sorted(ifg_dir.glob("*.int.tif"))
    pairs: list[tuple[Path, Path]] = []
    for int_path in int_files:
        cor_path = int_path.with_name(int_path.name.replace(".int.tif", ".int.cor.tif"))
        if cor_path.exists():
            pairs.append((int_path, cor_path))
    return pairs


def _persist_count_threshold(n_ifgs: int) -> int:
    """Minimum fill-like count; relax when n_ifgs is a small subset (quick tests)."""
    if n_ifgs >= PERSIST_MIN_COUNT:
        return PERSIST_MIN_COUNT
    return max(1, int(np.ceil(PERSIST_MIN_FRACTION * n_ifgs)))


def _build_persistent_mask(
    pairs: list[tuple[Path, Path]],
    ifg_dir: Path,
    mask_max_ifgs: int | None,
) -> tuple[np.ndarray, int, int]:
    if not pairs:
        raise FileNotFoundError(f"No interferogram pairs found in {ifg_dir}")

    n_available = len(pairs)
    n_use = n_available if mask_max_ifgs is None else min(mask_max_ifgs, n_available)
    pairs_for_mask = pairs[:n_use]

    counts: np.ndarray | None = None
    for idx, (int_path, _) in enumerate(pairs_for_mask, start=1):
        with rasterio.open(int_path) as ds:
            cpx = ds.read(1)
        m = _fill_like_mask(cpx)
        if counts is None:
            counts = np.zeros(m.shape, dtype=np.uint16)
        counts += m.astype(np.uint16)
        step = max(1, n_use // 10)
        if idx == 1 or idx == n_use or idx % step == 0:
            print(f"Mask build progress: {idx}/{n_use}")

    assert counts is not None
    n_ifgs = n_use
    frac = counts.astype(np.float32) / float(n_ifgs)
    min_c = _persist_count_threshold(n_ifgs)
    coarse = (counts >= min_c) & (frac >= PERSIST_MIN_FRACTION)
    persistent = _keep_narrow_vertical_column_runs(coarse, MAX_VERTICAL_COLUMN_RUN)
    return persistent, n_ifgs, n_available


def _apply_mask(pairs: list[tuple[Path, Path]], mask: np.ndarray) -> None:
    n_ifgs = len(pairs)
    for idx, (int_path, cor_path) in enumerate(pairs, start=1):
        with rasterio.open(int_path, "r+") as ds_int:
            cpx = ds_int.read(1)
            cpx[mask] = np.complex64(0.0 + 0.0j)
            ds_int.write(cpx, 1)

        with rasterio.open(cor_path, "r+") as ds_cor:
            coh = ds_cor.read(1)
            coh[mask] = 0.0
            ds_cor.write(coh, 1)

        if idx % 100 == 0 or idx == n_ifgs:
            print(f"Apply progress: {idx}/{n_ifgs}")


def _process_one_interferogram_dir(
    interferogram_dir: Path,
    mask_max_ifgs: int | None,
    dry_run: bool,
) -> None:
    pairs = _discover_pairs(interferogram_dir)
    print(f"Found {len(pairs)} IFG/coherence pairs in {interferogram_dir}")
    if mask_max_ifgs is not None:
        print(f"  Mask build uses first {min(mask_max_ifgs, len(pairs))} of {len(pairs)} IFGs (seam_clean_mask_max_ifgs).")

    mask, n_ifgs_used, n_pairs_total = _build_persistent_mask(pairs, interferogram_dir, mask_max_ifgs)
    n_mask = int(mask.sum())
    n_pix = int(mask.size)
    print(
        f"Seam mask pixels (after narrow-column refine): {n_mask}/{n_pix} "
        f"({100.0 * n_mask / max(1, n_pix):.3f}%) from {n_ifgs_used} IFGs counted "
        f"(stack has {n_pairs_total} pairs)"
    )

    if dry_run:
        print("seam_clean_dry_run=true in config.yaml — no files modified.")
        return

    _apply_mask(pairs, mask)
    print("Done. Artifact mask applied to .int.tif and .int.cor.tif files.")


def main() -> None:
    if len(sys.argv) > 1:
        print(
            "Note: extra command-line arguments are ignored. "
            "Set dolphin.seam_clean_dry_run and other options in config.yaml.",
            file=sys.stderr,
        )
    cfg = load_project_config()
    mask_max_ifgs = get_dolphin_seam_mask_max_ifgs(cfg)
    dry_run = get_dolphin_seam_clean_dry_run(cfg)
    for interferogram_dir in get_dolphin_seam_interferogram_dirs(cfg):
        if not interferogram_dir.is_dir():
            print(f"Skip (not a directory): {interferogram_dir}")
            continue
        _process_one_interferogram_dir(interferogram_dir, mask_max_ifgs, dry_run)


if __name__ == "__main__":
    main()
