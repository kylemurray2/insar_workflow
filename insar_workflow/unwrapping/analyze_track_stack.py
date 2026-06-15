"""
Full-track T071 unwrapping analysis: PD-CNF vs SNAPHU.

This script:
1. Discovers all T071 interferogram pairs.
2. Generates/cache PD-CNF unwrapped outputs for every pair if missing.
3. Computes per-IFG metrics for SNAPHU and PD-CNF.
4. Computes triangle phase-closure metrics over the full IFG network.
5. Saves CSV outputs and summary plots.

Outputs (suffix _n{N} when MAX_PAIRS is set, else full stack paths):
  - results/outputs/unwrapping_stack_analysis[_n{N}]/pair_metrics.csv
  - results/outputs/unwrapping_stack_analysis[_n{N}]/triangle_metrics.csv
  - results/outputs/unwrapping_stack_analysis[_n{N}]/summary.json
  - results/figures/unwrapping_stack_analysis[_n{N}]/*.png

Expensive intermediate cache:
  - data/temp/unwrapping_stack_analysis_t071/pd_cnf_cache/*.unw.tif
  - data/temp/unwrapping_stack_analysis_t071/pd_cnf_cache/*.json
"""

import csv
import json
import math
import os
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

from insar_workflow.unwrapping.io_dolphin import (
    discover_pairs,
    load_coherence,
    load_snaphu_unwrapped,
    load_wrapped_phase,
)
from insar_workflow.unwrapping.pd_cnf import unwrap
from insar_workflow.utils.project_config import require_unwrapping_method


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DOLPHIN_DIR = PROJECT_ROOT / "results" / "dolphin_T071"
SNAPHU_DIR = DOLPHIN_DIR / "unwrapped_snaphu_original"
# None = all IFGs (slow). Set to a small int for faster iteration; outputs go under unwrapping_stack_analysis_n{N}.
MAX_PAIRS = 40
_STACK_SUFFIX = f"_n{MAX_PAIRS}" if MAX_PAIRS is not None else ""
OUTPUT_DIR = PROJECT_ROOT / "results" / "outputs" / f"unwrapping_stack_analysis{_STACK_SUFFIX}"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures" / f"unwrapping_stack_analysis{_STACK_SUFFIX}"
CACHE_DIR = PROJECT_ROOT / "data" / "temp" / "unwrapping_stack_analysis_t071" / "pd_cnf_cache"

# Production PD-CNF settings used for stack analysis.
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

# Plot/reporting controls
TOP_N_WORST = 20
TOP_N_DIFF_MAPS = 6
COH_VALID_THRESHOLD = 0.05


def _wrap_np(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _pair_dates(pair_name):
    a, b = pair_name.split("_")
    da = datetime.strptime(a, "%Y%m%d")
    db = datetime.strptime(b, "%Y%m%d")
    return a, b, abs((db - da).days)


def _mid_date_num(pair_name):
    a, b, _ = _pair_dates(pair_name)
    da = datetime.strptime(a, "%Y%m%d")
    db = datetime.strptime(b, "%Y%m%d")
    return matplotlib.dates.date2num(da + (db - da) / 2)


def _discover_pairs():
    pairs = discover_pairs(str(DOLPHIN_DIR), snaphu_dir=str(SNAPHU_DIR))
    pairs = [p for p in pairs if p.snaphu_path is not None]
    pairs.sort(key=lambda p: p.name)
    return pairs


def _ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_paths(pair_name):
    return (
        CACHE_DIR / f"{pair_name}.unw.tif",
        CACHE_DIR / f"{pair_name}.json",
    )


def _save_cached_unwrapped(src_path, out_path, unwrapped):
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        compress="lzw",
        tiled=True,
    )
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(unwrapped.astype(np.float32), 1)


def _load_cached_pdcnf(pair):
    unw_path, info_path = _cache_paths(pair.name)
    unw_path.parent.mkdir(parents=True, exist_ok=True)
    if unw_path.exists() and info_path.exists():
        with rasterio.open(unw_path) as src:
            unwrapped = src.read(1).astype(np.float32)
        with open(info_path) as f:
            info = json.load(f)
        return unwrapped, info, True

    require_unwrapping_method(
        frozenset({"pdcnf", "snaphu", "icu"}),
        purpose="PD-CNF unwrap in analyze_track_stack (blocked when unwrapping.method is none)",
    )
    wrapped = load_wrapped_phase(pair.int_path)
    coherence = load_coherence(pair.cor_path)
    unwrapped, info = unwrap(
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

    _save_cached_unwrapped(pair.int_path, unw_path, unwrapped)
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    return unwrapped, info, False


def _load_pdcnf_from_cache(pair_name):
    unw_path, info_path = _cache_paths(pair_name)
    with rasterio.open(unw_path) as src:
        unwrapped = src.read(1).astype(np.float32)
    with open(info_path) as f:
        info = json.load(f)
    return unwrapped, info


@lru_cache(maxsize=24)
def _load_pdcnf_array(pair_name):
    arr, _ = _load_pdcnf_from_cache(pair_name)
    return arr


@lru_cache(maxsize=24)
def _load_snaphu_array(path):
    return load_snaphu_unwrapped(path)


@lru_cache(maxsize=24)
def _load_coherence_array(path):
    return load_coherence(path)


def _valid_mask_from_coh(coherence, *arrays):
    mask = np.isfinite(coherence) & (coherence >= COH_VALID_THRESHOLD)
    for arr in arrays:
        mask &= np.isfinite(arr)
    return mask


def _congruence_rmse(unwrapped, wrapped, coherence):
    mask = _valid_mask_from_coh(coherence, unwrapped, wrapped)
    if not np.any(mask):
        return np.nan
    err = _wrap_np(_wrap_np(unwrapped) - wrapped)
    return float(np.sqrt(np.mean(err[mask] ** 2)))


def _offset_rmse(test, ref, coherence):
    mask = _valid_mask_from_coh(coherence, test, ref)
    if not np.any(mask):
        return np.nan, np.nan, np.nan
    diff = test[mask] - ref[mask]
    offset = float(np.median(diff))
    corr = diff - offset
    rmse = float(np.sqrt(np.mean(corr ** 2)))
    wrapped_rmse = float(np.sqrt(np.mean(_wrap_np(diff) ** 2)))
    return rmse, offset, wrapped_rmse


def _cycle_slip_fraction(test, ref, coherence, offset):
    mask = _valid_mask_from_coh(coherence, test, ref)
    if not np.any(mask):
        return np.nan
    diff = test[mask] - ref[mask] - offset
    return float(np.mean(np.abs(diff) > np.pi))


def _build_triangle_list(pairs):
    pair_lookup = {}
    neighbors = defaultdict(set)
    for pair in pairs:
        a, b, _ = _pair_dates(pair.name)
        key = tuple(sorted((a, b)))
        pair_lookup[key] = pair.name
        neighbors[a].add(b)
        neighbors[b].add(a)

    dates = sorted(neighbors)
    triangles = []
    for i, a in enumerate(dates):
        for b in sorted(d for d in neighbors[a] if d > a):
            common = sorted(d for d in (neighbors[a] & neighbors[b]) if d > b)
            for c in common:
                triangles.append(
                    (
                        pair_lookup[(a, b)],
                        pair_lookup[(a, c)],
                        pair_lookup[(b, c)],
                        a,
                        b,
                        c,
                    )
                )
    return triangles


def _triangle_closure_metrics(u_ab, u_ac, u_bc, coherence):
    mask = np.isfinite(u_ab) & np.isfinite(u_ac) & np.isfinite(u_bc) & (coherence >= COH_VALID_THRESHOLD)
    if not np.any(mask):
        return np.nan, np.nan, np.nan
    closure = _wrap_np(u_ab + u_bc - u_ac)
    vals = np.abs(closure[mask])
    rmse = float(np.sqrt(np.mean(vals ** 2)))
    p95 = float(np.percentile(vals, 95))
    frac_gt1 = float(np.mean(vals > 1.0))
    return rmse, p95, frac_gt1


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_rmse_hist(pair_rows):
    vals = np.array([r["pdcnf_vs_snaphu_rmse"] for r in pair_rows], dtype=float)
    vals = vals[np.isfinite(vals)]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=180)
    ax.hist(vals, bins=40, color="steelblue", alpha=0.85)
    ax.set_xlabel("Per-IFG RMSE vs SNAPHU (rad)")
    ax.set_ylabel("Count")
    ax.set_title("PD-CNF vs SNAPHU: Per-IFG RMSE Distribution")
    ax.axvline(np.median(vals), color="red", linestyle="--", label=f"median={np.median(vals):.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pair_rmse_hist.png", bbox_inches="tight")
    plt.close(fig)


def _plot_closure_scatter(pair_rows):
    x = np.array([r["snaphu_triangle_closure_rmse_mean"] for r in pair_rows], dtype=float)
    y = np.array([r["pdcnf_triangle_closure_rmse_mean"] for r in pair_rows], dtype=float)
    c = np.array([r["coherence_mean"] for r in pair_rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    lim = max(np.nanmax(x[mask]), np.nanmax(y[mask])) if np.any(mask) else 1.0
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=180)
    sc = ax.scatter(x[mask], y[mask], c=c[mask], s=18, cmap="viridis", alpha=0.8)
    ax.plot([0, lim], [0, lim], "k--", linewidth=1)
    ax.set_xlabel("SNAPHU mean triangle closure RMSE (rad)")
    ax.set_ylabel("PD-CNF mean triangle closure RMSE (rad)")
    ax.set_title("Per-IFG Closure Consistency")
    plt.colorbar(sc, ax=ax, label="Mean coherence")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "pair_closure_scatter.png", bbox_inches="tight")
    plt.close(fig)


def _plot_triangle_cdf(triangle_rows):
    sn = np.array([r["snaphu_closure_rmse"] for r in triangle_rows], dtype=float)
    pd = np.array([r["pdcnf_closure_rmse"] for r in triangle_rows], dtype=float)
    sn = np.sort(sn[np.isfinite(sn)])
    pd = np.sort(pd[np.isfinite(pd)])
    fig, ax = plt.subplots(figsize=(7, 5), dpi=180)
    if len(sn):
        ax.plot(sn, np.linspace(0, 1, len(sn)), label="SNAPHU", linewidth=2)
    if len(pd):
        ax.plot(pd, np.linspace(0, 1, len(pd)), label="PD-CNF", linewidth=2)
    ax.set_xlabel("Triangle closure RMSE (rad)")
    ax.set_ylabel("CDF")
    ax.set_title("Triangle Closure CDF Across T071")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "triangle_closure_cdf.png", bbox_inches="tight")
    plt.close(fig)


def _plot_triangle_p95_scatter(triangle_rows):
    x = np.array([r["snaphu_closure_p95"] for r in triangle_rows], dtype=float)
    y = np.array([r["pdcnf_closure_p95"] for r in triangle_rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        return
    lim = max(np.nanmax(x[mask]), np.nanmax(y[mask]))
    if not np.isfinite(lim) or lim <= 0:
        lim = 1.0
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=180)
    ax.scatter(x[mask], y[mask], s=22, c="steelblue", alpha=0.85, edgecolors="none")
    ax.plot([0, lim], [0, lim], "k--", linewidth=1)
    ax.set_xlabel("SNAPHU triangle closure |phase| p95 (rad)")
    ax.set_ylabel("PD-CNF triangle closure |phase| p95 (rad)")
    ax.set_title("Per-Triangle 95th Percentile Closure Magnitude")
    ax.set_xlim(0, lim * 1.02)
    ax.set_ylim(0, lim * 1.02)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "triangle_closure_p95_scatter.png", bbox_inches="tight")
    plt.close(fig)


def _plot_triangle_p95_cdf(triangle_rows):
    sn = np.array([r["snaphu_closure_p95"] for r in triangle_rows], dtype=float)
    pd = np.array([r["pdcnf_closure_p95"] for r in triangle_rows], dtype=float)
    sn = np.sort(sn[np.isfinite(sn)])
    pd = np.sort(pd[np.isfinite(pd)])
    fig, ax = plt.subplots(figsize=(7, 5), dpi=180)
    if len(sn):
        ax.plot(sn, np.linspace(0, 1, len(sn)), label="SNAPHU", linewidth=2)
    if len(pd):
        ax.plot(pd, np.linspace(0, 1, len(pd)), label="PD-CNF", linewidth=2)
    ax.set_xlabel("Triangle closure |phase| p95 (rad)")
    ax.set_ylabel("CDF")
    ax.set_title("Per-Triangle 95th Percentile Closure (CDF)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "triangle_closure_p95_cdf.png", bbox_inches="tight")
    plt.close(fig)


def _plot_rmse_vs_coherence(pair_rows):
    x = np.array([r["coherence_mean"] for r in pair_rows], dtype=float)
    y = np.array([r["pdcnf_vs_snaphu_rmse"] for r in pair_rows], dtype=float)
    c = np.array([r["baseline_days"] for r in pair_rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=180)
    sc = ax.scatter(x[mask], y[mask], c=c[mask], cmap="plasma", s=22, alpha=0.8)
    ax.set_xlabel("Mean coherence")
    ax.set_ylabel("PD-CNF vs SNAPHU RMSE (rad)")
    ax.set_title("Per-IFG RMSE vs Coherence")
    plt.colorbar(sc, ax=ax, label="Temporal baseline (days)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "rmse_vs_coherence.png", bbox_inches="tight")
    plt.close(fig)


def _plot_network_scatter(pair_rows):
    x = np.array([_mid_date_num(r["pair_name"]) for r in pair_rows], dtype=float)
    y = np.array([r["baseline_days"] for r in pair_rows], dtype=float)
    c = np.array([r["pdcnf_vs_snaphu_rmse"] for r in pair_rows], dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    fig, ax = plt.subplots(figsize=(12, 5), dpi=180)
    sc = ax.scatter(x[mask], y[mask], c=c[mask], cmap="magma", s=26, alpha=0.85)
    ax.set_xlabel("Mid-date")
    ax.set_ylabel("Temporal baseline (days)")
    ax.set_title("T071 IFG Network Colored by PD-CNF vs SNAPHU RMSE")
    ax.xaxis_date()
    fig.autofmt_xdate()
    plt.colorbar(sc, ax=ax, label="RMSE (rad)")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "network_rmse_scatter.png", bbox_inches="tight")
    plt.close(fig)


def _plot_top_pairs(pair_rows):
    rows = sorted(
        [r for r in pair_rows if np.isfinite(r["pdcnf_vs_snaphu_rmse"])],
        key=lambda r: r["pdcnf_vs_snaphu_rmse"],
        reverse=True,
    )[:TOP_N_WORST]
    labels = [r["pair_name"] for r in rows][::-1]
    vals = [r["pdcnf_vs_snaphu_rmse"] for r in rows][::-1]
    fig_h = max(5, 0.28 * len(rows))
    fig, ax = plt.subplots(figsize=(10, fig_h), dpi=180)
    ax.barh(labels, vals, color="indianred")
    ax.set_xlabel("RMSE vs SNAPHU (rad)")
    ax.set_title(f"Top {len(rows)} Worst PD-CNF Pairs")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "top_worst_pairs.png", bbox_inches="tight")
    plt.close(fig)


def _plot_worst_difference_maps(pair_rows):
    rows = sorted(
        [r for r in pair_rows if np.isfinite(r["pdcnf_vs_snaphu_rmse"])],
        key=lambda r: r["pdcnf_vs_snaphu_rmse"],
        reverse=True,
    )[:TOP_N_DIFF_MAPS]
    if not rows:
        return

    n = len(rows)
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.5 * n), dpi=160)
    if n == 1:
        axes = np.array([axes])

    for ax_row, row in zip(axes, rows):
        pair_name = row["pair_name"]
        pair = row["_pair_obj"]
        pdcnf, _ = _load_pdcnf_from_cache(pair_name)
        snaphu = load_snaphu_unwrapped(pair.snaphu_path)
        coherence = load_coherence(pair.cor_path)
        mask = _valid_mask_from_coh(coherence, pdcnf, snaphu)
        diff = np.full_like(pdcnf, np.nan, dtype=np.float32)
        offset = row["global_offset"]
        diff[mask] = pdcnf[mask] - snaphu[mask] - offset

        v = np.nanpercentile(np.abs(diff[mask]), 99) if np.any(mask) else np.pi
        v = max(v, np.pi)
        im0 = ax_row[0].imshow(coherence, cmap="viridis", vmin=0, vmax=1)
        ax_row[0].set_title(f"{pair_name}\ncoherence={row['coherence_mean']:.2f}")
        plt.colorbar(im0, ax=ax_row[0], fraction=0.046, pad=0.04)

        im1 = ax_row[1].imshow(diff, cmap="RdBu_r", vmin=-v, vmax=v)
        ax_row[1].set_title(
            f"PD-CNF - SNAPHU - offset\nRMSE={row['pdcnf_vs_snaphu_rmse']:.2f} rad"
        )
        plt.colorbar(im1, ax=ax_row[1], fraction=0.046, pad=0.04)

        for ax in ax_row:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "worst_difference_maps.png", bbox_inches="tight")
    plt.close(fig)


def _overall_summary(pair_rows, triangle_rows):
    rmse = np.array([r["pdcnf_vs_snaphu_rmse"] for r in pair_rows], dtype=float)
    slip = np.array([r["cycle_slip_fraction"] for r in pair_rows], dtype=float)
    pd_close = np.array([r["pdcnf_triangle_closure_rmse_mean"] for r in pair_rows], dtype=float)
    sn_close = np.array([r["snaphu_triangle_closure_rmse_mean"] for r in pair_rows], dtype=float)
    tri_pd = np.array([r["pdcnf_closure_rmse"] for r in triangle_rows], dtype=float)
    tri_sn = np.array([r["snaphu_closure_rmse"] for r in triangle_rows], dtype=float)
    tri_pd_p95 = np.array([r["pdcnf_closure_p95"] for r in triangle_rows], dtype=float)
    tri_sn_p95 = np.array([r["snaphu_closure_p95"] for r in triangle_rows], dtype=float)
    rec = np.array([bool(r.get("pdcnf_admm_recovery", False)) for r in pair_rows])
    good = rmse < 100.0
    m95 = np.isfinite(tri_pd_p95) & np.isfinite(tri_sn_p95)
    return {
        "n_pairs": int(len(pair_rows)),
        "n_triangles": int(len(triangle_rows)),
        "n_admm_recovery": int(np.sum(rec)),
        "rmse_median": float(np.nanmedian(rmse)),
        "rmse_p95": float(np.nanpercentile(rmse, 95)),
        "rmse_median_sane_lt100": float(np.nanmedian(rmse[good])) if np.any(good) else float("nan"),
        "rmse_p95_sane_lt100": float(np.nanpercentile(rmse[good], 95)) if np.any(good) else float("nan"),
        "n_pairs_rmse_ge_100": int(np.sum(~good)),
        "cycle_slip_fraction_median": float(np.nanmedian(slip)),
        "pair_closure_rmse_median_pdcnf": float(np.nanmedian(pd_close)),
        "pair_closure_rmse_median_snaphu": float(np.nanmedian(sn_close)),
        "triangle_closure_rmse_median_pdcnf": float(np.nanmedian(tri_pd)),
        "triangle_closure_rmse_median_snaphu": float(np.nanmedian(tri_sn)),
        "triangle_closure_p95_median_pdcnf": float(np.nanmedian(tri_pd_p95)),
        "triangle_closure_p95_median_snaphu": float(np.nanmedian(tri_sn_p95)),
        "triangles_pdcnf_lower_p95_than_snaphu": int(np.sum((tri_pd_p95 < tri_sn_p95) & m95)),
        "triangles_snaphu_lower_p95_than_pdcnf": int(np.sum((tri_sn_p95 < tri_pd_p95) & m95)),
        "triangles_p95_tie": int(np.sum((tri_pd_p95 == tri_sn_p95) & m95)),
        "pairs_pdcnf_better_closure": int(np.sum(pd_close < sn_close)),
        "pairs_snaphu_better_closure": int(np.sum(sn_close < pd_close)),
    }


def main():
    _ensure_dirs()
    pairs = _discover_pairs()
    if MAX_PAIRS is not None:
        pairs = pairs[:MAX_PAIRS]
    triangles = _build_triangle_list(pairs)

    print("=" * 80)
    print("T071 Full-Stack Unwrapping Analysis: PD-CNF vs SNAPHU")
    print("=" * 80)
    if MAX_PAIRS is not None:
        print(f"(subset: first {MAX_PAIRS} IFGs by sorted pair name)")
    print(f"Pairs: {len(pairs)}")
    print(f"Triangles: {len(triangles)}")
    print(f"PD-CNF cache: {CACHE_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print(f"Outputs: {OUTPUT_DIR}")
    print()

    pair_lookup = {p.name: p for p in pairs}
    pair_rows = []

    print(f"PD-CNF cache progress: 0/{len(pairs)} complete")
    for idx, pair in enumerate(pairs, start=1):
        pdcnf, info, was_cached = _load_cached_pdcnf(pair)
        snaphu = load_snaphu_unwrapped(pair.snaphu_path)
        wrapped = load_wrapped_phase(pair.int_path)
        coherence = load_coherence(pair.cor_path)

        baseline_days = _pair_dates(pair.name)[2]
        coh_mask = np.isfinite(coherence) & (coherence >= COH_VALID_THRESHOLD)
        coherence_mean = float(np.nanmean(coherence[coh_mask])) if np.any(coh_mask) else np.nan
        coherence_p25 = float(np.nanpercentile(coherence[coh_mask], 25)) if np.any(coh_mask) else np.nan

        snaphu_cong = _congruence_rmse(snaphu, wrapped, coherence)
        pdcnf_cong = float(info.get("congruence_rmse", np.nan))
        rmse, offset, wrapped_rmse = _offset_rmse(pdcnf, snaphu, coherence)
        cycle_slip_fraction = _cycle_slip_fraction(pdcnf, snaphu, coherence, offset)

        pair_rows.append(
            {
                "pair_name": pair.name,
                "baseline_days": baseline_days,
                "coherence_mean": coherence_mean,
                "coherence_p25": coherence_p25,
                "snaphu_congruence_rmse": snaphu_cong,
                "pdcnf_congruence_rmse": pdcnf_cong,
                "pdcnf_vs_snaphu_rmse": rmse,
                "pdcnf_vs_snaphu_wrapped_rmse": wrapped_rmse,
                "global_offset": offset,
                "cycle_slip_fraction": cycle_slip_fraction,
                "pdcnf_elapsed_seconds": float(info.get("elapsed_seconds", np.nan)),
                "pdcnf_admm_seconds": float(info.get("admm_seconds", np.nan)),
                "pdcnf_fix_seconds": float(info.get("fix_seconds", np.nan)),
                "pdcnf_residues_input": int(info.get("residues_input", -1)),
                "pdcnf_residues_before_fix": int(info.get("residues_before_fix", -1)),
                "pdcnf_residues_after_fix": int(info.get("residues_after_fix", -1)),
                "pdcnf_admm_recovery": bool(info.get("admm_recovery", False)),
                "_pair_obj": pair,
                "_cache_status": "cached" if was_cached else "computed",
            }
        )
        status = "cached" if was_cached else f"computed {info['elapsed_seconds']:.1f}s"
        print(f"  [{idx}/{len(pairs)}] {pair.name}  {status}")

    tri_acc = {
        name: {
            "count": 0,
            "pd_sum": 0.0,
            "sn_sum": 0.0,
            "pd_p95_sum": 0.0,
            "sn_p95_sum": 0.0,
            "pd_bad_sum": 0.0,
            "sn_bad_sum": 0.0,
        }
        for name in pair_lookup
    }
    triangle_rows = []

    print()
    print(f"Triangle closure progress: 0/{len(triangles)} complete")
    for idx, (ab, ac, bc, da, db, dc) in enumerate(triangles, start=1):
        pair_ab = pair_lookup[ab]
        pair_ac = pair_lookup[ac]
        pair_bc = pair_lookup[bc]

        pd_ab = _load_pdcnf_array(ab)
        pd_ac = _load_pdcnf_array(ac)
        pd_bc = _load_pdcnf_array(bc)
        sn_ab = _load_snaphu_array(pair_ab.snaphu_path)
        sn_ac = _load_snaphu_array(pair_ac.snaphu_path)
        sn_bc = _load_snaphu_array(pair_bc.snaphu_path)

        coh_ab = _load_coherence_array(pair_ab.cor_path)
        coh_ac = _load_coherence_array(pair_ac.cor_path)
        coh_bc = _load_coherence_array(pair_bc.cor_path)
        tri_coh = np.minimum(np.minimum(coh_ab, coh_ac), coh_bc)

        pd_rmse, pd_p95, pd_frac = _triangle_closure_metrics(pd_ab, pd_ac, pd_bc, tri_coh)
        sn_rmse, sn_p95, sn_frac = _triangle_closure_metrics(sn_ab, sn_ac, sn_bc, tri_coh)
        triangle_name = f"{da}_{db}_{dc}"

        triangle_rows.append(
            {
                "triangle_name": triangle_name,
                "pair_ab": ab,
                "pair_ac": ac,
                "pair_bc": bc,
                "pdcnf_closure_rmse": pd_rmse,
                "snaphu_closure_rmse": sn_rmse,
                "pdcnf_closure_p95": pd_p95,
                "snaphu_closure_p95": sn_p95,
                "pdcnf_frac_abs_gt_1rad": pd_frac,
                "snaphu_frac_abs_gt_1rad": sn_frac,
            }
        )

        for pair_name, pd_v, sn_v, pd_p, sn_p, pd_b, sn_b in (
            (ab, pd_rmse, sn_rmse, pd_p95, sn_p95, pd_frac, sn_frac),
            (ac, pd_rmse, sn_rmse, pd_p95, sn_p95, pd_frac, sn_frac),
            (bc, pd_rmse, sn_rmse, pd_p95, sn_p95, pd_frac, sn_frac),
        ):
            tri_acc[pair_name]["count"] += 1
            tri_acc[pair_name]["pd_sum"] += pd_v
            tri_acc[pair_name]["sn_sum"] += sn_v
            tri_acc[pair_name]["pd_p95_sum"] += pd_p
            tri_acc[pair_name]["sn_p95_sum"] += sn_p
            tri_acc[pair_name]["pd_bad_sum"] += pd_b
            tri_acc[pair_name]["sn_bad_sum"] += sn_b

        if idx % 50 == 0 or idx == len(triangles):
            print(f"  [{idx}/{len(triangles)}] last={triangle_name}")

    for row in pair_rows:
        acc = tri_acc[row["pair_name"]]
        n = acc["count"]
        if n > 0:
            row["triangle_count"] = n
            row["pdcnf_triangle_closure_rmse_mean"] = acc["pd_sum"] / n
            row["snaphu_triangle_closure_rmse_mean"] = acc["sn_sum"] / n
            row["pdcnf_triangle_closure_p95_mean"] = acc["pd_p95_sum"] / n
            row["snaphu_triangle_closure_p95_mean"] = acc["sn_p95_sum"] / n
            row["pdcnf_triangle_frac_abs_gt_1rad_mean"] = acc["pd_bad_sum"] / n
            row["snaphu_triangle_frac_abs_gt_1rad_mean"] = acc["sn_bad_sum"] / n
            row["triangle_closure_rmse_delta"] = (
                row["pdcnf_triangle_closure_rmse_mean"]
                - row["snaphu_triangle_closure_rmse_mean"]
            )
        else:
            row["triangle_count"] = 0
            row["pdcnf_triangle_closure_rmse_mean"] = np.nan
            row["snaphu_triangle_closure_rmse_mean"] = np.nan
            row["pdcnf_triangle_closure_p95_mean"] = np.nan
            row["snaphu_triangle_closure_p95_mean"] = np.nan
            row["pdcnf_triangle_frac_abs_gt_1rad_mean"] = np.nan
            row["snaphu_triangle_frac_abs_gt_1rad_mean"] = np.nan
            row["triangle_closure_rmse_delta"] = np.nan

    pair_fieldnames = [
        "pair_name",
        "baseline_days",
        "coherence_mean",
        "coherence_p25",
        "snaphu_congruence_rmse",
        "pdcnf_congruence_rmse",
        "pdcnf_vs_snaphu_rmse",
        "pdcnf_vs_snaphu_wrapped_rmse",
        "global_offset",
        "cycle_slip_fraction",
        "triangle_count",
        "snaphu_triangle_closure_rmse_mean",
        "pdcnf_triangle_closure_rmse_mean",
        "triangle_closure_rmse_delta",
        "snaphu_triangle_closure_p95_mean",
        "pdcnf_triangle_closure_p95_mean",
        "snaphu_triangle_frac_abs_gt_1rad_mean",
        "pdcnf_triangle_frac_abs_gt_1rad_mean",
        "pdcnf_elapsed_seconds",
        "pdcnf_admm_seconds",
        "pdcnf_fix_seconds",
        "pdcnf_residues_input",
        "pdcnf_residues_before_fix",
        "pdcnf_residues_after_fix",
        "pdcnf_admm_recovery",
    ]
    triangle_fieldnames = [
        "triangle_name",
        "pair_ab",
        "pair_ac",
        "pair_bc",
        "snaphu_closure_rmse",
        "pdcnf_closure_rmse",
        "snaphu_closure_p95",
        "pdcnf_closure_p95",
        "snaphu_frac_abs_gt_1rad",
        "pdcnf_frac_abs_gt_1rad",
    ]

    _write_csv(
        OUTPUT_DIR / "pair_metrics.csv",
        [{k: row[k] for k in pair_fieldnames} for row in pair_rows],
        pair_fieldnames,
    )
    _write_csv(OUTPUT_DIR / "triangle_metrics.csv", triangle_rows, triangle_fieldnames)

    summary = _overall_summary(pair_rows, triangle_rows)
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Defensive: plotting must not assume FIGURE_DIR was created at process start (e.g. stale
    # checkout missing mkdir, or path overridden in a fork).
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    _plot_rmse_hist(pair_rows)
    _plot_closure_scatter(pair_rows)
    _plot_triangle_cdf(triangle_rows)
    _plot_triangle_p95_scatter(triangle_rows)
    _plot_triangle_p95_cdf(triangle_rows)
    _plot_rmse_vs_coherence(pair_rows)
    _plot_network_scatter(pair_rows)
    _plot_top_pairs(pair_rows)
    _plot_worst_difference_maps(pair_rows)

    print()
    print("Summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print()
    print(f"Wrote: {OUTPUT_DIR / 'pair_metrics.csv'}")
    print(f"Wrote: {OUTPUT_DIR / 'triangle_metrics.csv'}")
    print(f"Wrote: {OUTPUT_DIR / 'summary.json'}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
