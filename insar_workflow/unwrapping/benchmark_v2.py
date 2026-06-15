"""
Benchmark: PD-CNF v4 (legacy) vs v5 (statistical + truncated L1) vs SNAPHU.

Runs three configurations on the Ridgecrest hard pair and a gentle control pair,
producing RMSE tables and comparison figures.

Configurations:
  A – Legacy PD-CNF (power weighting cp=0.05, standard L1)
  B – Statistical edge costs only
  C – Statistical edge costs + Truncated L1 (tau = 0.8 * 2pi)
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure project root is importable

from insar_workflow.unwrapping.pd_cnf import unwrap, compute_residues, _wrap_np
from insar_workflow.utils.project_config import require_unwrapping_method
from insar_workflow.unwrapping.io_dolphin import (
    load_wrapped_phase,
    load_coherence,
    load_snaphu_unwrapped,
)

# ============================================================================
# Constants
# ============================================================================

DOLPHIN_DIR = os.path.join(PROJECT_ROOT, "results", "dolphin_T071")
SNAPHU_DIR = os.path.join(DOLPHIN_DIR, "unwrapped_snaphu_original")
IFG_DIR = os.path.join(DOLPHIN_DIR, "interferograms")
FIG_DIR = os.path.join(PROJECT_ROOT, "results", "figures", "unwrapping_benchmark")

# Test pairs
HARD_PAIR = "20190610_20190716"   # Ridgecrest M7.1 co-seismic
GENTLE_PAIR = "20190222_20190306"  # Pre-earthquake control

# Solver parameters (shared)
N_LEVELS = 4
MU = 1.0
ALPHA = 1.5
ITER_PER_LEVEL = (500, 300, 200, 3000)
N_LOOKS = 27  # 9 range * 3 azimuth

# Truncation threshold for config C
TRUNCATION_TAU = 0.8 * 2 * np.pi  # ~5.03 radians


# ============================================================================
# Benchmark configurations
# ============================================================================

CONFIGS = {
    "A_legacy": {
        "label": "A: Legacy (cp=0.05, L1)",
        "edge_cost_mode": "power",
        "cost_power": 0.05,
        "truncation_threshold": None,
    },
    "B_statistical": {
        "label": "B: Statistical costs",
        "edge_cost_mode": "statistical",
        "cost_power": 0.05,  # unused but kept for API
        "truncation_threshold": None,
    },
    "C_stat_trunc": {
        "label": "C: Statistical + Truncated L1",
        "edge_cost_mode": "statistical",
        "cost_power": 0.05,
        "truncation_threshold": TRUNCATION_TAU,
    },
}


# ============================================================================
# Metrics
# ============================================================================

def compute_rmse(test, reference, valid_mask=None):
    """
    Offset-corrected RMSE between test and reference unwrapped phase.

    Subtracts the median difference (accounts for arbitrary 2pi offset)
    before computing RMSE over valid pixels.
    """
    if valid_mask is None:
        valid_mask = np.isfinite(test) & np.isfinite(reference)
    diff = test[valid_mask] - reference[valid_mask]
    offset = np.median(diff)
    corrected = diff - offset
    return float(np.sqrt(np.mean(corrected**2))), offset


# ============================================================================
# Plotting
# ============================================================================

def plot_comparison(
    pair_name, wrapped, coherence, results, snaphu,
    save_path=None,
):
    """
    6-panel comparison figure:
    Row 1: wrapped phase, coherence, SNAPHU reference
    Row 2: Config A, Config B, Config C results
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 13), dpi=150)
    fig.suptitle(f"PD-CNF v5 Benchmark — {pair_name}", fontsize=16, fontweight="bold")

    # Row 1
    vmin_unw = np.nanpercentile(snaphu, 1)
    vmax_unw = np.nanpercentile(snaphu, 99)

    ax = axes[0, 0]
    im = ax.imshow(wrapped, cmap="twilight_shifted", vmin=-np.pi, vmax=np.pi)
    ax.set_title("Wrapped Phase")
    plt.colorbar(im, ax=ax, label="rad", shrink=0.7)

    ax = axes[0, 1]
    im = ax.imshow(coherence, cmap="inferno", vmin=0, vmax=1)
    ax.set_title("Coherence")
    plt.colorbar(im, ax=ax, shrink=0.7)

    ax = axes[0, 2]
    im = ax.imshow(snaphu, cmap="RdBu_r", vmin=vmin_unw, vmax=vmax_unw)
    ax.set_title("SNAPHU Reference")
    plt.colorbar(im, ax=ax, label="rad", shrink=0.7)

    # Row 2: each config
    for i, (config_key, result) in enumerate(results.items()):
        ax = axes[1, i]
        cfg = CONFIGS[config_key]
        unw = result["unwrapped"]
        rmse = result["rmse"]
        runtime = result["info"]["elapsed_seconds"]

        im = ax.imshow(unw, cmap="RdBu_r", vmin=vmin_unw, vmax=vmax_unw)
        ax.set_title(f"{cfg['label']}\nRMSE={rmse:.3f} rad, {runtime:.1f}s")
        plt.colorbar(im, ax=ax, label="rad", shrink=0.7)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_difference_maps(
    pair_name, results, snaphu, save_path=None,
):
    """
    3-panel difference maps (each config vs SNAPHU) with histograms.
    """
    fig, axes = plt.subplots(2, 3, figsize=(20, 10), dpi=150)
    fig.suptitle(f"Difference vs SNAPHU — {pair_name}", fontsize=16, fontweight="bold")

    valid = np.isfinite(snaphu)

    for i, (config_key, result) in enumerate(results.items()):
        cfg = CONFIGS[config_key]
        unw = result["unwrapped"]
        diff = unw - snaphu
        offset = result["offset"]
        diff_corr = diff - offset

        # Difference map
        ax = axes[0, i]
        im = ax.imshow(
            np.where(valid, diff_corr, np.nan),
            cmap="RdBu_r", vmin=-3*np.pi, vmax=3*np.pi,
        )
        ax.set_title(f"{cfg['label']}\nRMSE={result['rmse']:.3f} rad")
        plt.colorbar(im, ax=ax, label="rad", shrink=0.7)
        ax.set_xticks([])
        ax.set_yticks([])

        # Histogram
        ax = axes[1, i]
        d = diff_corr[valid & np.isfinite(unw)]
        ax.hist(d, bins=200, range=(-4*np.pi, 4*np.pi), color="steelblue", alpha=0.8)
        ax.axvline(0, color="red", linestyle="--", alpha=0.7)
        ax.set_xlabel("Phase Difference (rad)")
        ax.set_ylabel("Pixel Count")
        ax.set_title(f"σ={np.std(d):.3f}, |>2π|={np.mean(np.abs(d)>2*np.pi)*100:.1f}%")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close(fig)


def plot_summary_table(all_results, save_path=None):
    """Bar chart summary of RMSE and runtime across all pairs and configs."""
    pairs = list(all_results.keys())
    configs = list(CONFIGS.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5), dpi=150)
    fig.suptitle("PD-CNF v5 Benchmark Summary", fontsize=14, fontweight="bold")

    x = np.arange(len(pairs))
    width = 0.25

    for i, cfg_key in enumerate(configs):
        rmses = [all_results[p][cfg_key]["rmse"] for p in pairs]
        times = [all_results[p][cfg_key]["info"]["elapsed_seconds"] for p in pairs]
        label = CONFIGS[cfg_key]["label"]

        ax1.bar(x + i * width, rmses, width, label=label)
        ax2.bar(x + i * width, times, width, label=label)

    ax1.set_ylabel("RMSE vs SNAPHU (rad)")
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(pairs, rotation=15)
    ax1.legend(fontsize=9)
    ax1.set_title("Accuracy")

    ax2.set_ylabel("Runtime (s)")
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(pairs, rotation=15)
    ax2.legend(fontsize=9)
    ax2.set_title("Speed")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close(fig)


# ============================================================================
# Main benchmark runner
# ============================================================================

def run_benchmark_pair(pair_name):
    """Run all configurations on a single pair, return results dict."""
    print(f"\n{'='*60}")
    print(f"Benchmarking: {pair_name}")
    print(f"{'='*60}")

    # Load data
    int_path = os.path.join(IFG_DIR, f"{pair_name}.int.tif")
    cor_path = os.path.join(IFG_DIR, f"{pair_name}.int.cor.tif")
    snap_path = os.path.join(SNAPHU_DIR, f"{pair_name}.unw.tif")

    wrapped = load_wrapped_phase(int_path)
    coherence = load_coherence(cor_path)
    snaphu = load_snaphu_unwrapped(snap_path)
    print(f"  Shape: {wrapped.shape}, Coherence range: [{coherence.min():.3f}, {coherence.max():.3f}]")

    results = {}

    for config_key, cfg in CONFIGS.items():
        print(f"\n  Running {cfg['label']}...")

        require_unwrapping_method(
            frozenset({"pdcnf", "snaphu", "icu"}),
            purpose="PD-CNF benchmark unwrap (blocked when unwrapping.method is none)",
        )
        unwrapped, info = unwrap(
            wrapped, coherence,
            n_levels=N_LEVELS,
            mu=MU,
            cost_power=cfg["cost_power"],
            iter_per_level=ITER_PER_LEVEL,
            alpha=ALPHA,
            fft_pad=True,
            warmstart_zu=True,
            edge_cost_mode=cfg["edge_cost_mode"],
            n_looks=N_LOOKS,
            stat_beta=0.3,
            stat_eps=1e-4,
            truncation_threshold=cfg["truncation_threshold"],
        )

        rmse, offset = compute_rmse(unwrapped, snaphu)

        print(f"    RMSE vs SNAPHU: {rmse:.4f} rad")
        print(f"    Offset: {offset:.4f} rad")
        print(f"    Runtime: {info['elapsed_seconds']:.2f}s (ADMM: {info['admm_seconds']:.2f}s, Fix: {info['fix_seconds']:.2f}s)")
        print(f"    Residues: input={info['residues_input']}, before_fix={info['residues_before_fix']}, after_fix={info['residues_after_fix']}")
        print(f"    Congruence RMSE: {info['congruence_rmse']:.6f}")

        results[config_key] = {
            "unwrapped": unwrapped,
            "info": info,
            "rmse": rmse,
            "offset": offset,
        }

    return results, wrapped, coherence, snaphu


def main():
    """Run full benchmark suite."""
    print("=" * 60)
    print("PD-CNF v5 Benchmark: Statistical Edge Costs + Truncated L1")
    print("=" * 60)
    print(f"GPU device: {os.popen('nvidia-smi --query-gpu=name --format=csv,noheader').read().strip()}")
    print(f"Pairs: {HARD_PAIR} (hard), {GENTLE_PAIR} (gentle)")

    os.makedirs(FIG_DIR, exist_ok=True)
    all_results = {}

    # Run both pairs
    for pair_name in [HARD_PAIR, GENTLE_PAIR]:
        results, wrapped, coherence, snaphu = run_benchmark_pair(pair_name)
        all_results[pair_name] = results

        # Generate figures
        plot_comparison(
            pair_name, wrapped, coherence, results, snaphu,
            save_path=os.path.join(FIG_DIR, f"v5_{pair_name}_comparison.png"),
        )
        plot_difference_maps(
            pair_name, results, snaphu,
            save_path=os.path.join(FIG_DIR, f"v5_{pair_name}_differences.png"),
        )

    # Summary figure
    plot_summary_table(
        all_results,
        save_path=os.path.join(FIG_DIR, "v5_benchmark_summary.png"),
    )

    # Print final summary table
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Pair':<25} {'Config':<30} {'RMSE (rad)':>12} {'Time (s)':>10} {'Residues':>10}")
    print("-" * 87)
    for pair_name, results in all_results.items():
        for config_key, result in results.items():
            cfg_label = CONFIGS[config_key]["label"]
            print(f"{pair_name:<25} {cfg_label:<30} {result['rmse']:>12.4f} "
                  f"{result['info']['elapsed_seconds']:>10.2f} "
                  f"{result['info']['residues_after_fix']:>10d}")

    print("\nDone. Figures saved to:", FIG_DIR)


if __name__ == "__main__":
    main()
