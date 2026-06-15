#!/usr/bin/env python3
"""
Offline PD-CNF unwrap for Dolphin outputs when unwrapping.method is pdcnf (or icu).

Writes MintPy-compatible files under results/dolphin_{track}/unwrapped/:
  {pair}.unw.tif
  {pair}.unw.conncomp.tif  (placeholder: all valid component — MintPy connectComponent mask)

Run after ``dolphin run`` and before ``prep_for_mintpy.py``.

If unwrapping.method is snaphu, Dolphin already created unwrapped/*.unw.tif — this script exits 0 without doing work.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio


from insar_workflow.unwrapping.io_dolphin import discover_pairs, load_coherence, load_wrapped_phase
from insar_workflow.unwrapping.pd_cnf import unwrap
from insar_workflow.utils.project_config import (
    get_dolphin_pdcnf_unwrap_tracks,
    get_unwrapping_method,
    load_project_config,
    require_unwrapping_method,
)

# PD-CNF parameters (match src/unwrapping/analyze_track_stack.py production settings).
N_LEVELS = 4
MU = 10.0
COST_POWER = 0.05
ALPHA = 1.5
ITER_PER_LEVEL = (500, 300, 200, 3000)
FFT_PAD = True
CONV_TOL = 0.005
EDGE_COST_MODE = "power"
N_LOOKS = 27
STAT_BETA = 0.3
STAT_EPS = 1e-4
TRUNCATION_THRESHOLD = None

# Skip pairs that already have outputs (set False to force recompute).
SKIP_IF_UNW_EXISTS = True


def _save_unw_like_int_src(int_path: Path, unw: np.ndarray, out_path: Path) -> None:
    with rasterio.open(int_path) as src:
        profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        compress="lzw",
        tiled=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(unw.astype(np.float32), 1)


def _write_conncomp_placeholder(unw_path: Path, out_path: Path) -> None:
    with rasterio.open(unw_path) as src:
        profile = src.profile.copy()
        h, w = src.height, src.width
    profile.update(dtype="uint8", count=1, compress="lzw", nodata=None)
    data = np.ones((h, w), dtype=np.uint8)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(data, 1)


def run_one_track(track_label: str) -> tuple[int, int]:
    dolphin_dir = _PROJECT_ROOT / "results" / f"dolphin_{track_label}"
    unw_dir = dolphin_dir / "unwrapped"
    unw_dir.mkdir(parents=True, exist_ok=True)

    pairs = discover_pairs(str(dolphin_dir), snaphu_dir=None)
    pairs.sort(key=lambda p: p.name)
    n_done = 0
    n_skip = 0
    for i, pair in enumerate(pairs, start=1):
        out_unw = unw_dir / f"{pair.name}.unw.tif"
        out_cc = unw_dir / f"{pair.name}.unw.conncomp.tif"
        if SKIP_IF_UNW_EXISTS and out_unw.is_file() and out_cc.is_file():
            n_skip += 1
            print(f"  [{i}/{len(pairs)}] skip (exists): {pair.name}")
            continue

        print(f"  [{i}/{len(pairs)}] PD-CNF: {pair.name}")
        wrapped = load_wrapped_phase(pair.int_path)
        coherence = load_coherence(pair.cor_path)
        unwrapped, _info = unwrap(
            wrapped,
            coherence,
            n_levels=N_LEVELS,
            mu=MU,
            cost_power=COST_POWER,
            iter_per_level=ITER_PER_LEVEL,
            alpha=ALPHA,
            fft_pad=FFT_PAD,
            conv_tol=CONV_TOL,
            edge_cost_mode=EDGE_COST_MODE,
            n_looks=N_LOOKS,
            stat_beta=STAT_BETA,
            stat_eps=STAT_EPS,
            truncation_threshold=TRUNCATION_THRESHOLD,
        )
        int_p = Path(pair.int_path)
        _save_unw_like_int_src(int_p, unwrapped, out_unw)
        _write_conncomp_placeholder(out_unw, out_cc)
        n_done += 1

    return n_done, n_skip


def main() -> None:
    cfg = load_project_config()
    method = get_unwrapping_method(cfg).lower()

    if method == "snaphu":
        print(
            "unwrapping.method is snaphu: Dolphin already ran SNAPHU — "
            "skipping PD-CNF batch (unwrapped/*.unw.tif expected from Dolphin)."
        )
        return

    if method == "none":
        print(
            "unwrapping.method is none: enable pdcnf or snaphu in config.yaml to produce unwrapped phase.",
            file=sys.stderr,
        )
        sys.exit(1)

    require_unwrapping_method(
        frozenset({"pdcnf", "icu"}),
        config_dict=cfg,
        purpose="PD-CNF batch unwrap (use snaphu in Dolphin if you do not want this step)",
    )

    tracks = get_dolphin_pdcnf_unwrap_tracks(cfg)
    print(f"PD-CNF unwrap for tracks: {', '.join(tracks)}")

    for track in tracks:
        d = _PROJECT_ROOT / "results" / f"dolphin_{track}"
        if not d.is_dir():
            print(f"Skip (missing): {d}")
            continue
        print(f"--- dolphin_{track} ---")
        done, skipped = run_one_track(track)
        print(f"Done: {done} computed, {skipped} skipped (already present).")

    print("PD-CNF batch complete. Next: prep_for_mintpy.py <dolphin_dir>")


if __name__ == "__main__":
    main()
