"""
Seasonal InSAR Feature Extraction — T064
=========================================
Fits a linear + annual + semi-annual model to each pixel's displacement
time series, and computes coherence temporal variability from the
interferogram stack.

Physical rationale
------------------
Annual / semi-annual displacement amplitude
    Captures seasonal volume change driven by shallow brine table
    fluctuations in Searles Lake.  High amplitude → active pore-pressure
    cycling → reduced effective stress → higher liquefaction susceptibility.

Coherence temporal std (coh_std)
    Pixels that are episodically incoherent (high std across 280 pairs)
    have seasonally disturbed surfaces — consistent with brine flooding,
    salt crust wetting, or shallow groundwater expression.  These surfaces
    tend to be weaker under dynamic loading.

Time-series model per pixel
    d(t) = c + v·t + A1·cos(2π·t) + B1·sin(2π·t)
                   + A2·cos(4π·t) + B2·sin(4π·t)

    where t is in decimal years (relative to first acquisition).
    annual amplitude     = sqrt(A1² + B1²)   [m]
    semi-annual amplitude = sqrt(A2² + B2²)  [m]
    RMS residual         = std(d_obs − d_fit) [m]

Features added to stack (bands 11-14)
    annual_amp_t064    — annual displacement amplitude [m]
    semiann_amp_t064   — semi-annual displacement amplitude [m]
    ts_rms_t064        — RMS of time-series residual [m]
    coh_std_t064       — temporal std of interferometric coherence [0-1]

Processing
    All operations use chunked HDF5 reads (97-row strips matching the
    native HDF5 chunk layout) to stay within ~600 MB working memory.
    Intermediate results are cached in data/temp/ for re-use.

Usage
-----
    python -m src.processing.extract_seasonal_features
"""

import os, sys, shutil
import numpy as np
import h5py
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject
import pandas as pd
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────────────────────────────────────
# PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────
MINTPY_T064  = Path("results/mintpy_T064")
STACK_PATH   = Path("data/processed/feature_stack/feature_stack.tif")
PARQUET_PATH = Path("data/processed/labeled_pixels.parquet")
TEMP_DIR     = Path("data/temp/seasonal_features")
FIG_DIR      = Path("results/figures/insar_features")

CHUNK_ROWS   = 97          # matches HDF5 native chunk row size
TARGET_CRS   = CRS.from_epsg(32611)

NEW_BANDS = ["annual_amp_t064", "semiann_amp_t064", "ts_rms_t064",
             "coh_std_t064"]


# ─────────────────────────────────────────────────────────────────────────────
# DATE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def dates_to_decimal_years(date_strs):
    """Convert YYYYMMDD strings to decimal years relative to first date."""
    def to_dec(s):
        d = datetime.strptime(s, "%Y%m%d")
        y_start = datetime(d.year, 1, 1)
        y_end   = datetime(d.year + 1, 1, 1)
        return d.year + (d - y_start).days / (y_end - y_start).days
    decs = np.array([to_dec(s) for s in date_strs])
    return decs - decs[0]   # relative to first acquisition


# ─────────────────────────────────────────────────────────────────────────────
# SEASONAL MODEL FIT
# ─────────────────────────────────────────────────────────────────────────────

def build_design_matrix(t: np.ndarray) -> np.ndarray:
    """
    Build [n_epochs × 6] design matrix:
        [1,  t,  cos(2πt), sin(2πt),  cos(4πt), sin(4πt)]
    """
    G = np.column_stack([
        np.ones_like(t),
        t,
        np.cos(2 * np.pi * t),
        np.sin(2 * np.pi * t),
        np.cos(4 * np.pi * t),
        np.sin(4 * np.pi * t),
    ])
    return G


def fit_seasonal_chunk(D: np.ndarray, G: np.ndarray,
                        GtG_inv: np.ndarray) -> dict:
    """
    Vectorised least-squares seasonal fit for a spatial chunk.

    Parameters
    ----------
    D       : [n_epochs, n_pixels]  displacement time series
    G       : [n_epochs, 6]         design matrix (precomputed)
    GtG_inv : [6, 6]                (G^T G)^{-1}  (precomputed)

    Returns
    -------
    dict with arrays of shape [n_pixels]:
        annual_amp, semiann_amp, ts_rms
    """
    # Normal equations: m = (G^T G)^{-1} G^T D
    GtD = G.T @ D                   # [6, n_pixels]
    m   = GtG_inv @ GtD             # [6, n_pixels]

    annual_amp   = np.sqrt(m[2]**2 + m[3]**2)
    semiann_amp  = np.sqrt(m[4]**2 + m[5]**2)

    D_fit = G @ m                   # [n_epochs, n_pixels]
    residual = D - D_fit
    ts_rms  = np.std(residual, axis=0)

    return {
        "annual_amp":  annual_amp.astype("float32"),
        "semiann_amp": semiann_amp.astype("float32"),
        "ts_rms":      ts_rms.astype("float32"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CORE EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def extract_displacement_seasonal(ts_path: Path,
                                   out_dir: Path) -> dict:
    """
    Read timeseries.h5 in row chunks; fit seasonal model; save feature arrays.

    Returns paths to cached .npy files.
    """
    cache = {k: out_dir / f"{k}.npy"
             for k in ["annual_amp", "semiann_amp", "ts_rms"]}
    if all(p.exists() for p in cache.values()):
        print("  [cache] Loading displacement seasonal features...")
        return {k: np.load(v) for k, v in cache.items()}

    print("  Fitting seasonal model to displacement time series...")
    with h5py.File(ts_path, "r") as f:
        dates  = f["date"][:].astype(str)
        n_t, n_rows, n_cols = f["timeseries"].shape
        meta   = dict(f.attrs)

    t   = dates_to_decimal_years(dates)
    G   = build_design_matrix(t)
    GtG_inv = np.linalg.inv(G.T @ G)

    results = {k: np.full((n_rows, n_cols), np.nan, "float32")
               for k in ["annual_amp", "semiann_amp", "ts_rms"]}

    n_chunks = int(np.ceil(n_rows / CHUNK_ROWS))
    with h5py.File(ts_path, "r") as f:
        ts_ds = f["timeseries"]
        for ci in range(n_chunks):
            r0 = ci * CHUNK_ROWS
            r1 = min(r0 + CHUNK_ROWS, n_rows)
            D_chunk = ts_ds[:, r0:r1, :].astype("float64")  # [n_t, rows, cols]
            n_pix   = (r1 - r0) * n_cols
            D_flat  = D_chunk.reshape(n_t, n_pix)

            # Mask all-zero pixels (outside SAR scene)
            valid = np.any(D_flat != 0, axis=0)
            D_valid = D_flat[:, valid]

            if D_valid.shape[1] > 0:
                out = fit_seasonal_chunk(D_valid, G, GtG_inv)
                for k in results:
                    arr = np.full(n_pix, np.nan, "float32")
                    arr[valid] = out[{"annual_amp":"annual_amp",
                                      "semiann_amp":"semiann_amp",
                                      "ts_rms":"ts_rms"}[k]]
                    results[k][r0:r1, :] = arr.reshape(r1 - r0, n_cols)

            if (ci + 1) % 8 == 0 or ci == n_chunks - 1:
                print(f"    chunk {ci+1}/{n_chunks}  rows {r0}-{r1}")

    for k, arr in results.items():
        np.save(cache[k], arr)
    return results


def extract_coherence_std(stack_path: Path, out_dir: Path) -> np.ndarray:
    """
    Compute per-pixel temporal std of interferometric coherence across
    all 280 interferogram pairs.  Processed in row chunks to limit RAM.
    """
    cache = out_dir / "coh_std.npy"
    if cache.exists():
        print("  [cache] Loading coherence std...")
        return np.load(cache)

    print("  Computing coherence temporal std (may take ~5 min)...")
    with h5py.File(stack_path, "r") as f:
        n_ifg, n_rows, n_cols = f["coherence"].shape

    coh_std = np.full((n_rows, n_cols), np.nan, "float32")
    n_chunks = int(np.ceil(n_rows / CHUNK_ROWS))

    with h5py.File(stack_path, "r") as f:
        coh_ds = f["coherence"]
        for ci in range(n_chunks):
            r0 = ci * CHUNK_ROWS
            r1 = min(r0 + CHUNK_ROWS, n_rows)
            coh_chunk = coh_ds[:, r0:r1, :].astype("float32")  # [n_ifg, rows, cols]

            # Zero = masked; NaN-fill for honest std
            coh_chunk[coh_chunk == 0] = np.nan
            with np.errstate(all="ignore"):
                coh_std[r0:r1, :] = np.nanstd(coh_chunk, axis=0)

            if (ci + 1) % 8 == 0 or ci == n_chunks - 1:
                print(f"    chunk {ci+1}/{n_chunks}  rows {r0}-{r1}")

    np.save(cache, coh_std)
    return coh_std


# ─────────────────────────────────────────────────────────────────────────────
# WARP TO FEATURE STACK GRID
# ─────────────────────────────────────────────────────────────────────────────

def mintpy_transform(h5_path: Path) -> tuple:
    """Return (Affine transform, CRS) from MintPy HDF5 metadata."""
    with h5py.File(h5_path, "r") as f:
        meta = dict(f.attrs)
    tf  = Affine(float(meta["X_STEP"]), 0, float(meta["X_FIRST"]),
                 0, float(meta["Y_STEP"]), float(meta["Y_FIRST"]))
    crs = CRS.from_epsg(int(meta.get("EPSG", 32611)))
    return tf, crs


def warp_to_stack(src_arr, src_tf, src_crs,
                   dst_tf, dst_w, dst_h,
                   resampling=Resampling.average) -> np.ndarray:
    dst = np.full((dst_h, dst_w), np.nan, "float32")
    reproject(source=src_arr, destination=dst,
              src_transform=src_tf, src_crs=src_crs,
              dst_transform=dst_tf, dst_crs=TARGET_CRS,
              resampling=resampling,
              src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def append_bands(stack_path: Path, arrays: list, names: list):
    """Append new bands to the feature stack GeoTIFF (idempotent)."""
    with rasterio.open(stack_path) as src:
        existing = {src.tags(i).get("name") for i in range(1, src.count+1)}
        if names[0] in existing:
            print(f"  Bands already present — skipping append.")
            return
        profile = src.profile.copy()
        old_cnt = src.count
        profile.update(count=old_cnt + len(arrays))
        tmp = stack_path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **profile) as dst:
            for i in range(1, old_cnt + 1):
                dst.write(src.read(i), i)
                dst.update_tags(i, **src.tags(i))
            for j, (arr, name) in enumerate(zip(arrays, names),
                                             start=old_cnt + 1):
                dst.write(arr, j)
                dst.update_tags(j, name=name)
    shutil.move(str(tmp), str(stack_path))
    print(f"  Stack: {old_cnt} → {old_cnt + len(arrays)} bands")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Seasonal InSAR Feature Extraction — T064 ===\n")

    # ── 1. Read target grid ───────────────────────────────────────────────────
    with rasterio.open(STACK_PATH) as src:
        dst_tf = src.transform
        dst_w  = src.width
        dst_h  = src.height
        existing = {src.tags(i).get("name") for i in range(1, src.count+1)}
    print(f"Target grid: {dst_h}×{dst_w}  existing bands: {existing}\n")

    # ── 2. Source transform (T064 native grid) ────────────────────────────────
    src_tf, src_crs = mintpy_transform(MINTPY_T064 / "timeseries.h5")

    # ── 3. Displacement seasonal fit ──────────────────────────────────────────
    seas = extract_displacement_seasonal(
        MINTPY_T064 / "timeseries.h5", TEMP_DIR)

    for k, arr in seas.items():
        valid = arr[np.isfinite(arr)]
        print(f"  {k}: range [{valid.min():.4f}, {valid.max():.4f}] m  "
              f"valid={np.isfinite(arr).sum():,}")

    # ── 4. Coherence temporal std ─────────────────────────────────────────────
    coh_std = extract_coherence_std(
        MINTPY_T064 / "inputs/ifgramStack.h5", TEMP_DIR)
    valid_c = coh_std[np.isfinite(coh_std)]
    print(f"  coh_std: range [{valid_c.min():.4f}, {valid_c.max():.4f}]  "
          f"valid={np.isfinite(coh_std).sum():,}")

    # ── 5. Warp to 30 m feature stack grid ───────────────────────────────────
    print("\nWarping to 30 m UTM-11N grid...")
    warped = {}
    for name, arr in {**seas, "coh_std": coh_std}.items():
        warped[name] = warp_to_stack(arr, src_tf, src_crs,
                                      dst_tf, dst_w, dst_h)
        n_valid = np.isfinite(warped[name]).sum()
        print(f"  {name}: {n_valid:,} valid px "
              f"({100*n_valid/(dst_h*dst_w):.1f}%)")

    # ── 6. Append to feature stack ────────────────────────────────────────────
    print("\nUpdating feature stack...")
    append_bands(STACK_PATH,
                 arrays=[warped["annual_amp"], warped["semiann_amp"],
                         warped["ts_rms"],     warped["coh_std"]],
                 names=NEW_BANDS)

    # ── 7. Update parquet ─────────────────────────────────────────────────────
    print("\nUpdating labeled_pixels.parquet...")
    df = pd.read_parquet(PARQUET_PATH)
    rows = df["row"].values
    cols = df["col"].values

    for band_name, arr in zip(NEW_BANDS, [warped["annual_amp"],
                                           warped["semiann_amp"],
                                           warped["ts_rms"],
                                           warped["coh_std"]]):
        if band_name in df.columns:
            print(f"  {band_name} already in parquet — overwriting.")
        df[band_name] = arr[rows, cols].astype("float32")

    df.to_parquet(PARQUET_PATH, index=False, compression="snappy")
    mb = PARQUET_PATH.stat().st_size / 1e6
    print(f"  Saved: {mb:.1f} MB, {len(df.columns)} cols")
    print(f"  New columns: {NEW_BANDS}")

    # ── 8. Quick feature check vs label ──────────────────────────────────────
    print("\nFeature means by class:")
    train = df[df["label_gf"].notna()]
    for feat in NEW_BANDS:
        pos = train.loc[train["label_gf"]==1, feat].dropna()
        neg = train.loc[train["label_gf"]==0, feat].dropna()
        print(f"  {feat:<22} pos={pos.mean():.5f}  neg={neg.mean():.5f}"
              f"  ratio={pos.mean()/neg.mean():.2f}x" if neg.mean() > 0 else "")

    # ── 9. Diagnostic plot ────────────────────────────────────────────────────
    _plot_seasonal_bands(warped, df)
    print("\n=== DONE ===\n")


def _plot_seasonal_bands(warped: dict, df: pd.DataFrame):
    import matplotlib.pyplot as plt

    BG = "#0d0d1a"; FG = "#aaaacc"
    titles = {
        "annual_amp":  "Annual Amplitude [m]",
        "semiann_amp": "Semi-Annual Amplitude [m]",
        "ts_rms":      "Time-Series RMS [m]",
        "coh_std":     "Coherence Temporal Std",
    }
    cmaps = ["plasma", "inferno", "viridis", "magma"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    fig.patch.set_facecolor(BG)

    keys = list(warped.keys())
    for col, (key, cmap) in enumerate(zip(keys, cmaps)):
        arr = warped[key]
        valid = arr[np.isfinite(arr)]
        vmax = np.nanpercentile(valid, 98) if valid.size else 1

        ax_map = axes[0, col]
        ax_map.set_facecolor(BG)
        im = ax_map.imshow(arr, cmap=cmap, vmin=0, vmax=vmax,
                            interpolation="nearest", aspect="auto")
        cb = fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04)
        cb.ax.tick_params(colors=FG, labelsize=6)
        ax_map.set_title(titles[key], color="white", fontsize=8,
                          fontweight="bold")
        ax_map.tick_params(colors=FG, labelsize=6)

        ax_hist = axes[1, col]
        ax_hist.set_facecolor("#111125")
        for sp in ax_hist.spines.values():
            sp.set_edgecolor("#222244")

        train = df[df["label_gf"].notna()]
        feat_col = NEW_BANDS[col]
        pos_v = train.loc[train["label_gf"]==1, feat_col].dropna().values
        neg_v = train.loc[train["label_gf"]==0, feat_col].dropna().values
        if neg_v.size > 100_000:
            neg_v = np.random.default_rng(42).choice(neg_v, 100_000,
                                                       replace=False)
        bins = np.linspace(0, vmax, 50)
        ax_hist.hist(neg_v, bins=bins, density=True, alpha=0.55,
                     color="#4361ee", label="Neg")
        if pos_v.size > 0:
            ax_hist.hist(pos_v, bins=bins, density=True, alpha=0.75,
                         color="#ef233c", label="Pos")
        ax_hist.set_xlabel(titles[key], color=FG, fontsize=7)
        ax_hist.set_ylabel("Density", color=FG, fontsize=7)
        ax_hist.tick_params(colors=FG, labelsize=7)
        ax_hist.legend(labelcolor="white", facecolor="#111125",
                        edgecolor="#333355", fontsize=7)

    fig.suptitle("Seasonal InSAR Features — T064 Pre-Event",
                 color="white", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = FIG_DIR / "seasonal_features_t064.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {out}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    os.chdir(project_root)
    sys.path.insert(0, str(project_root))
    main()
