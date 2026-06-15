"""
InSAR Feature Extraction — MintPy → Feature Stack
====================================================
Reads the MintPy SBAS output HDF5 files for Searles Lake Track 064
(ascending, pre-event 2016-07-07 to 2019-06-28) and appends three new
bands to the existing feature_stack.tif:

  Band 8:  vel_t064       -- LOS velocity [m/yr]  (pre-event mean rate)
  Band 9:  vel_std_t064   -- LOS velocity std dev [m/yr]
  Band 10: tcoh_t064      -- Temporal coherence [0-1]

Also adds a binary `insar_observed` column to the dataset indicating
whether the pixel had valid InSAR coverage.

T071 status: in radar coordinates, lat.rdr/lon.rdr exist but MintPy
geocode step was not run.  Deferred — run:
    smallbaselineApp.py results/mintpy_T071/smallbaselineApp.cfg --dostep geocode
then re-run this script with T071 enabled.

Usage
-----
    python -m src.processing.add_insar_features

"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import h5py
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
MINTPY_T064     = Path("results/mintpy_T064")
STACK_PATH      = Path("data/processed/feature_stack/feature_stack.tif")
OUT_STACK       = Path("data/processed/feature_stack/feature_stack.tif")   # overwrite
PARQUET_PATH    = Path("data/processed/labeled_pixels.parquet")
FIG_DIR         = Path("results/figures/insar_features")

# Temporal coherence threshold for masking unreliable velocity estimates
TCOH_MIN        = 0.5

# Existing band names (must match what was written to the stack)
EXISTING_BANDS  = ["dpm", "vs30", "zhu2017", "geology", "geology_liq",
                   "label_pts", "label_rupture"]

NEW_BANDS       = ["vel_t064", "vel_std_t064", "tcoh_t064"]

TARGET_CRS      = CRS.from_epsg(32611)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def mintpy_transform(meta: dict) -> Affine:
    """Build a rasterio Affine transform from MintPy HDF5 metadata dict."""
    x0 = float(meta["X_FIRST"])
    y0 = float(meta["Y_FIRST"])
    dx = float(meta["X_STEP"])
    dy = float(meta["Y_STEP"])
    return Affine(dx, 0.0, x0, 0.0, dy, y0)


def load_mintpy_band(h5_path: Path, dataset: str) -> tuple:
    """Load a 2D dataset from a MintPy HDF5 file.

    Returns (array float32, transform, crs, nodata).
    """
    with h5py.File(h5_path, "r") as f:
        meta = dict(f.attrs)
        arr  = f[dataset][:].astype("float32")

    transform = mintpy_transform(meta)
    epsg      = int(meta.get("EPSG", 32611))
    crs       = CRS.from_epsg(epsg)

    # Replace any hard nodata values with NaN
    nodata_val = meta.get("NO_DATA_VALUE", None)
    if nodata_val and str(nodata_val).lower() not in ("none", "nan"):
        arr[arr == float(nodata_val)] = np.nan

    # MintPy stores 0.0 as "no data" for velocity and coherence
    # (reference pixel is 0 by definition, but elsewhere 0 means masked)
    # We do NOT blanket-mask zeros here — the model needs to distinguish
    # true zero velocity from masked pixels.  We rely on temporalCoherence
    # to identify masked pixels downstream.
    return arr, transform, crs


def warp_to_stack(src_arr: np.ndarray,
                  src_transform: Affine,
                  src_crs: CRS,
                  dst_transform: Affine,
                  dst_width: int,
                  dst_height: int,
                  resampling=Resampling.average) -> np.ndarray:
    """Reproject a 2D array to the target feature stack grid."""
    dst_arr = np.full((dst_height, dst_width), np.nan, dtype="float32")
    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=TARGET_CRS,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    return dst_arr


def append_bands_to_stack(stack_path: Path,
                          new_arrays: list,
                          new_names: list) -> None:
    """Append additional bands to an existing multi-band GeoTIFF.

    Writes a new file alongside, then replaces the original.
    """
    tmp = stack_path.with_suffix(".tmp.tif")
    with rasterio.open(stack_path) as src:
        profile = src.profile.copy()
        old_count = src.count
        profile.update(count=old_count + len(new_arrays))

        with rasterio.open(tmp, "w", **profile) as dst:
            # Copy existing bands
            for i in range(1, old_count + 1):
                data = src.read(i)
                dst.write(data, i)
                tags = src.tags(i)
                if tags:
                    dst.update_tags(i, **tags)
            # Write new bands
            for j, (arr, name) in enumerate(zip(new_arrays, new_names),
                                             start=old_count + 1):
                dst.write(arr.astype("float32"), j)
                dst.update_tags(j, name=name)

    shutil.move(str(tmp), str(stack_path))
    print(f"  Stack updated: {old_count} → {old_count + len(new_arrays)} bands")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== InSAR Feature Extraction — T064 ===\n")

    # ── 1. Read target grid from existing stack ───────────────────────────────
    with rasterio.open(STACK_PATH) as src:
        dst_transform = src.transform
        dst_width     = src.width
        dst_height    = src.height
        existing_count = src.count

    print(f"Target grid: {dst_height} × {dst_width} px, "
          f"{existing_count} existing bands\n")

    # ── 2. Load T064 bands ────────────────────────────────────────────────────
    print("Loading T064 velocity...")
    vel_arr, vel_tf, vel_crs = load_mintpy_band(
        MINTPY_T064 / "velocity.h5", "velocity")
    print(f"  Shape: {vel_arr.shape}, res: {vel_tf.a:.1f}×{abs(vel_tf.e):.1f} m")
    valid_vel = vel_arr[np.isfinite(vel_arr)]
    print(f"  LOS velocity range: [{valid_vel.min()*100:.2f}, "
          f"{valid_vel.max()*100:.2f}] cm/yr")

    print("Loading T064 velocity std...")
    vstd_arr, _, _ = load_mintpy_band(
        MINTPY_T064 / "velocity.h5", "velocityStd")

    print("Loading T064 temporal coherence...")
    tcoh_arr, tc_tf, tc_crs = load_mintpy_band(
        MINTPY_T064 / "temporalCoherence.h5", "temporalCoherence")
    print(f"  Temporal coherence range: [{tcoh_arr.min():.3f}, {tcoh_arr.max():.3f}]")

    # Mask velocity where temporal coherence is below threshold
    low_coh_mask = (tcoh_arr < TCOH_MIN) | ~np.isfinite(tcoh_arr)
    vel_arr[low_coh_mask]  = np.nan
    vstd_arr[low_coh_mask] = np.nan
    n_masked = low_coh_mask.sum()
    n_total  = tcoh_arr.size
    print(f"  Masked {n_masked:,} / {n_total:,} pixels (tcoh < {TCOH_MIN})")

    # ── 3. Warp to target grid ────────────────────────────────────────────────
    print("\nWarping to 30 m UTM-11N grid...")
    vel_30m  = warp_to_stack(vel_arr,  vel_tf, vel_crs,
                              dst_transform, dst_width, dst_height,
                              resampling=Resampling.average)
    vstd_30m = warp_to_stack(vstd_arr, vel_tf, vel_crs,
                              dst_transform, dst_width, dst_height,
                              resampling=Resampling.average)
    tcoh_30m = warp_to_stack(tcoh_arr, tc_tf,  tc_crs,
                              dst_transform, dst_width, dst_height,
                              resampling=Resampling.average)

    # Coverage report
    n_valid_vel  = np.isfinite(vel_30m).sum()
    n_valid_tcoh = np.isfinite(tcoh_30m).sum()
    total_px     = dst_height * dst_width
    print(f"  vel_t064  valid: {n_valid_vel:>10,} / {total_px:,} "
          f"({100*n_valid_vel/total_px:.1f}%)")
    print(f"  tcoh_t064 valid: {n_valid_tcoh:>10,} / {total_px:,} "
          f"({100*n_valid_tcoh/total_px:.1f}%)")
    valid_v = vel_30m[np.isfinite(vel_30m)]
    print(f"  vel_t064  range: [{valid_v.min()*100:.2f}, "
          f"{valid_v.max()*100:.2f}] cm/yr")

    # ── 4. Append bands to feature stack ─────────────────────────────────────
    print("\nAppending bands to feature stack...")
    # Check if bands already appended (idempotent)
    with rasterio.open(STACK_PATH) as src:
        existing_names = {src.tags(i).get("name") for i in range(1, src.count+1)}

    if "vel_t064" in existing_names:
        print("  WARNING: vel_t064 already in stack. Skipping append.")
        print("  (Delete feature_stack.tif and re-run feature_stack.py to rebuild.)")
    else:
        append_bands_to_stack(
            STACK_PATH,
            new_arrays=[vel_30m, vstd_30m, tcoh_30m],
            new_names=NEW_BANDS,
        )

    # Verify
    with rasterio.open(STACK_PATH) as src:
        all_names = {i: src.tags(i).get("name", f"band{i}")
                     for i in range(1, src.count+1)}
    print(f"  Final stack bands: {all_names}")

    # ── 5. Update Parquet dataset ─────────────────────────────────────────────
    print("\nUpdating labeled pixel dataset...")
    df = pd.read_parquet(PARQUET_PATH)
    print(f"  Loaded: {len(df):,} rows, columns: {list(df.columns)}")

    # Extract InSAR values at valid pixel locations
    rows_idx = df["row"].values
    cols_idx = df["col"].values

    df["vel_t064"]      = vel_30m[rows_idx, cols_idx].astype("float32")
    df["vel_std_t064"]  = vstd_30m[rows_idx, cols_idx].astype("float32")
    df["tcoh_t064"]     = tcoh_30m[rows_idx, cols_idx].astype("float32")
    df["insar_observed"]= np.isfinite(df["vel_t064"]).astype("int8")

    n_insar = int(df["insar_observed"].sum())
    print(f"  InSAR-covered pixels: {n_insar:,} / {len(df):,} "
          f"({100*n_insar/len(df):.1f}%)")

    # Class balance within InSAR-covered pixels
    df_insar = df[df["insar_observed"] == 1]
    pos = int((df_insar["label_rupture"] == 1).sum())
    neg = int((df_insar["label_rupture"] == 0).sum())
    print(f"  Within InSAR coverage:")
    print(f"    Positive: {pos:,} ({100*pos/len(df_insar):.2f}%)")
    print(f"    Negative: {neg:,} ({100*neg/len(df_insar):.2f}%)")

    df.to_parquet(PARQUET_PATH, index=False, compression="snappy")
    print(f"  Saved: {PARQUET_PATH}  "
          f"({PARQUET_PATH.stat().st_size/1e6:.1f} MB, "
          f"{len(df.columns)} cols)")

    # ── 6. Diagnostic plot ────────────────────────────────────────────────────
    print("\nGenerating InSAR feature plots...")
    _plot_insar_bands(vel_30m, vstd_30m, tcoh_30m, df)

    print("\n=== DONE ===\n")
    print("T071 status: NOT geocoded. To enable:")
    print("  cd /d/searles")
    print("  smallbaselineApp.py results/mintpy_T071/smallbaselineApp.cfg "
          "--dostep geocode")
    print("  Then re-run:  python -m src.processing.add_insar_features\n")


def _plot_insar_bands(vel, vstd, tcoh, df):
    """3-panel InSAR band overview + distribution by label class."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(18, 9))
    fig.patch.set_facecolor("#0d0d1a")
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.35)

    # ── Spatial maps ──────────────────────────────────────────────────────────
    map_specs = [
        (vel*100,  "LOS Velocity [cm/yr]\n(−=away from sat, subsidence)",
         "RdBu", None, None),
        (vstd*100, "Velocity Std Dev [cm/yr]",
         "magma", 0, np.nanpercentile(vstd[np.isfinite(vstd)]*100, 95)),
        (tcoh,    "Temporal Coherence [0-1]",
         "viridis", 0, 1),
    ]
    for col, (arr, title, cmap, vmin, vmax) in enumerate(map_specs):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor("#0d0d1a")
        valid = arr[np.isfinite(arr)]
        if vmin is None:
            vmin = np.nanpercentile(valid, 2)
            vmax = np.nanpercentile(valid, 98)
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation="nearest", aspect="auto")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors="#aaaacc", labelsize=7)
        ax.set_title(title, color="white", fontsize=8, fontweight="bold")
        ax.tick_params(colors="#aaaacc", labelsize=6)
        for sp in ax.spines.values():
            sp.set_edgecolor("#222244")

    # ── Coverage map ─────────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.set_facecolor("#0d0d1a")
    cov = np.isfinite(vel).astype("float32")
    cov[~np.isfinite(vel)] = np.nan
    im4 = ax4.imshow(cov, cmap="RdYlGn", vmin=0, vmax=1,
                     interpolation="nearest", aspect="auto")
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04).ax.tick_params(
        colors="#aaaacc", labelsize=7)
    ax4.set_title("T064 InSAR Coverage", color="white",
                  fontsize=8, fontweight="bold")
    ax4.tick_params(colors="#aaaacc", labelsize=6)

    # ── Distributions by label ────────────────────────────────────────────────
    dist_specs = [
        ("vel_t064",     "LOS Velocity [m/yr]",    "RdBu",   None),
        ("vel_std_t064", "Velocity Std Dev [m/yr]", "magma",  None),
        ("tcoh_t064",    "Temporal Coherence",      "viridis", (0, 1)),
    ]
    rng = np.random.default_rng(42)
    df_insar = df[df["insar_observed"] == 1]
    pos_df = df_insar[df_insar["label_rupture"] == 1]
    neg_df = df_insar[df_insar["label_rupture"] == 0]
    if len(neg_df) > 150_000:
        neg_df = neg_df.sample(150_000, random_state=42)

    for col, (feat, xlabel, _, lims) in enumerate(dist_specs):
        ax = fig.add_subplot(gs[1, col])
        ax.set_facecolor("#111125")
        for sp in ax.spines.values():
            sp.set_edgecolor("#222244")

        neg_v = neg_df[feat].dropna().values
        pos_v = pos_df[feat].dropna().values
        if lims:
            bins = np.linspace(*lims, 50)
        else:
            lo = min(np.nanpercentile(neg_v, 1) if neg_v.size else 0,
                     np.nanpercentile(pos_v, 1) if pos_v.size else 0)
            hi = max(np.nanpercentile(neg_v, 99) if neg_v.size else 1,
                     np.nanpercentile(pos_v, 99) if pos_v.size else 1)
            bins = np.linspace(lo, hi, 50)

        ax.hist(neg_v, bins=bins, density=True, alpha=0.55,
                color="#4361ee", label="Negative")
        if pos_v.size > 0:
            ax.hist(pos_v, bins=bins, density=True, alpha=0.75,
                    color="#ef233c", label="Positive")

        ax.set_title(feat, color="white", fontsize=8, fontweight="bold")
        ax.set_xlabel(xlabel, color="#aaaacc", fontsize=7)
        ax.set_ylabel("Density", color="#aaaacc", fontsize=7)
        ax.tick_params(colors="#aaaacc", labelsize=7)
        ax.legend(labelcolor="white", facecolor="#111125",
                  edgecolor="#333355", fontsize=7)

    # ── Summary text ──────────────────────────────────────────────────────────
    ax_txt = fig.add_subplot(gs[1, 3])
    ax_txt.set_facecolor("#0d0d1a")
    ax_txt.axis("off")
    df_insar_all = df[df["insar_observed"] == 1]
    pos_all = (df_insar_all["label_rupture"] == 1).sum()
    lines = [
        "T064 InSAR Summary",
        "",
        "Track:     064 (ascending)",
        "Epochs:    89",
        "Period:    2016-07-07",
        "           → 2019-06-28",
        "(all pre-event)",
        "",
        f"Coverage:  {df['insar_observed'].mean()*100:.1f}% of AOI",
        f"Pos in cov:{pos_all:,} px",
        f"tcoh mask: >{TCOH_MIN}",
    ]
    for i, line in enumerate(lines):
        bold = i == 0
        ax_txt.text(0.05, 0.95 - i*0.082, line,
                    color="white" if bold else "#aaaacc",
                    fontsize=8 if bold else 7,
                    fontweight="bold" if bold else "normal",
                    transform=ax_txt.transAxes, va="top")

    fig.suptitle("InSAR Features — Searles Lake T064 (Pre-Event)",
                 color="white", fontsize=13, fontweight="bold", y=1.01)

    out = FIG_DIR / "insar_features_t064.png"
    fig.savefig(out, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    os.chdir(project_root)
    sys.path.insert(0, str(project_root))
    main()
