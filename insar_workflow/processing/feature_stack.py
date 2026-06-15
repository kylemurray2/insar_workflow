"""
Feature Stack Rasterization
============================
Reprojects and resamples all input layers onto a common 30 m UTM-11N grid
clipped to the Ridgecrest AOI.  Outputs one GeoTIFF per band plus a
multi-band stack saved to data/processed/.

Output bands (all EPSG:32611, 30 m, float32 unless noted)
----------------------------------------------------------
  dpm.tif          -- ARIA DPM damage intensity  [0-1]
  vs30.tif         -- Vs30 shear-wave velocity   [m/s]
  zhu2017.tif      -- Zhu 2017 liquefaction P    [0-1]
  geology.tif      -- Geology unit code (int16)
  geology_liq.tif  -- Binary high-liq-susceptibility geology [0/1]
  label_pts.tif    -- Ground failure label from obs points (buffered 90 m) [0/1]
  label_rupture.tif-- Ground failure label from surface rupture (buffered 90 m) [0/1]

  feature_stack.tif -- All bands stacked (bands in above order, except labels
                       appended last)

Usage
-----
    python -m src.processing.feature_stack

"""

import os
import sys
import numpy as np
import geopandas as gpd
import rasterio
import rasterio.transform
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize as rio_rasterize
from rasterio.warp import calculate_default_transform, reproject
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# PARAMETERS
# ──────────────────────────────────────────────────────────────────────────────

TARGET_CRS      = CRS.from_epsg(32611)       # UTM Zone 11N
TARGET_RES_M    = 30                          # metres
BUFFER_M        = 90                          # label buffer (3 pixels)

# Inputs
DPM_PATH        = Path("data/processed/ridgecrest_dpm_subset.tif")
VS30_PATH       = Path("data/processed/vs30_ridgecrest_subset.tif")
ZHU_PATH        = Path("data/raw/ridgecrest_2019/zhu_2017_general_liquefaction_model.tif")
GEOLOGY_SHP     = Path("data/processed/ground_truth/Plate1_SearlesValley_geology_polys_wgs84.shp")
OBS_SHP         = Path("data/processed/ground_truth/Ridgecrest_Observations_Points_wgs84.shp")
RUPTURE_SHP     = Path("data/processed/ground_truth/Surface_Rupture_Ridgecrest_Prov_Rel_1_wgs84.shp")

# Outputs
OUT_DIR         = Path("data/processed/feature_stack")
FIG_DIR         = Path("results/figures/feature_stack")
OUT_CSV         = Path("results/outputs/feature_stack/band_stats.csv")

# ── Geology PTYPE encoding ────────────────────────────────────────────────────
# Searles Valley geology (from Dibblee / CGS) — codes follow USGS scheme.
# Keys = PTYPE string, value = integer code for raster.
# Lacustrine / playa / alluvial fill = high susceptibility.
GEOLOGY_CODES = {
    # Lacustrine / playa evaporite / salt flat (highest susceptibility)
    "ps":  1,   # playa sediment
    "ws":  2,   # wash sediment / playa margin
    "wd":  3,   # wash deposit
    "al":  4,   # alluvium (undifferentiated)
    "oal": 5,   # old alluvium
    "sa":  6,   # salt / alkali flat
    "saa": 6,
    "sab": 7,   # salt/alkali with borax
    "sbc": 8,   # salt-bearing clay
    "sc":  9,   # salt crust
    "scd": 10,  # salt crust with desiccation cracks
    "sds": 11,  # salt and desiccated sediment
    "sdg": 12,  # silty desiccation / gypsum
    "ccg": 13,  # clay-carbonate-gypsum
    "ccs": 14,  # clay, carbonate, salt
    # Alluvial fans / eolian
    "sg":  20,  # sandy gravel / coarse alluvial fan
    "sb":  21,  # sandy barren / sand sheet
    "bu":  22,  # bajada undifferentiated
    "og":  23,  # older gravel / fanglomerate
    "ot":  24,  # older terrace
    "ol":  25,  # older lacustrine
    "st":  30,  # sandy terrace / lag gravel
    "sd":  31,  # sand dune
    # Bedrock / volcanic
    "QTs": 50,  # Quaternary-Tertiary sediment
    "Ts":  51,  # Tertiary sediment
    "Tbs": 52,  # Tertiary basalt
    "Tv":  53,  # Tertiary volcanic
}
# Any PTYPE not listed defaults to 99 (unknown).

# High liquefaction susceptibility PTYPEs (lacustrine, playa, alluvial)
HIGH_LIQ_PTYPES = {"ps", "ws", "wd", "al", "oal", "sa", "saa", "sab",
                   "sbc", "sc", "scd", "sds", "sdg", "ccg", "ccs"}

import pandas as pd


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def get_target_grid(src_path: Path, res_m: int = TARGET_RES_M):
    """Compute the target transform/shape for the common grid.

    Uses the DPM footprint reprojected to UTM as the authoritative extent.
    """
    with rasterio.open(src_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, TARGET_CRS, src.width, src.height, *src.bounds,
            resolution=res_m,
        )
    return transform, width, height


def warp_raster(src_path: Path, dst_path: Path,
                transform, width, height,
                resampling=Resampling.bilinear,
                nodata=np.nan,
                dtype="float32"):
    """Reproject + resample a single-band raster to the target grid."""
    with rasterio.open(src_path) as src:
        data = src.read(1).astype("float32")
        src_nodata = src.nodata
        if src_nodata is not None:
            data[data == src_nodata] = np.nan
        profile = src.profile.copy()

    dst_arr = np.full((height, width), np.nan, dtype="float32")
    reproject(
        source=data,
        destination=dst_arr,
        src_transform=profile["transform"],
        src_crs=profile["crs"],
        dst_transform=transform,
        dst_crs=TARGET_CRS,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )

    profile.update(
        crs=TARGET_CRS,
        transform=transform,
        width=width,
        height=height,
        count=1,
        dtype=dtype,
        nodata=np.nan,
        compress="deflate",
        driver="GTiff",
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(dst_arr, 1)
    return dst_arr


def rasterize_vector(gdf: gpd.GeoDataFrame,
                     transform, width, height,
                     burn_col: str = None,
                     burn_val: float = 1.0,
                     dtype="float32",
                     fill=0.0,
                     all_touched=True):
    """Burn a GeoDataFrame into a raster on the target grid."""
    gdf_utm = gdf.to_crs(TARGET_CRS)
    if burn_col and burn_col in gdf_utm.columns:
        shapes = [(geom, float(val))
                  for geom, val in zip(gdf_utm.geometry, gdf_utm[burn_col])
                  if geom is not None and not geom.is_empty]
    else:
        shapes = [(geom, burn_val)
                  for geom in gdf_utm.geometry
                  if geom is not None and not geom.is_empty]

    out = rio_rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=fill,
        dtype=dtype,
        all_touched=all_touched,
    )
    return out


def save_band(arr: np.ndarray, path: Path, transform, nodata=np.nan,
              dtype="float32"):
    """Write a 2D array to a single-band GeoTIFF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver":    "GTiff",
        "dtype":     dtype,
        "crs":       TARGET_CRS,
        "transform": transform,
        "width":     arr.shape[1],
        "height":    arr.shape[0],
        "count":     1,
        "nodata":    nodata,
        "compress":  "deflate",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr.astype(dtype), 1)


def band_stats(arr: np.ndarray, name: str) -> dict:
    valid = arr[np.isfinite(arr)]
    return {
        "band":     name,
        "n_valid":  int(valid.size),
        "n_nodata": int(arr.size - valid.size),
        "min":      float(np.nanmin(valid)) if valid.size > 0 else np.nan,
        "max":      float(np.nanmax(valid)) if valid.size > 0 else np.nan,
        "mean":     float(np.nanmean(valid)) if valid.size > 0 else np.nan,
        "std":      float(np.nanstd(valid)) if valid.size > 0 else np.nan,
    }


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    print("\n=== Feature Stack Rasterization ===")
    print(f"  Target CRS : {TARGET_CRS}")
    print(f"  Resolution : {TARGET_RES_M} m\n")

    # ── 1. Define common grid from DPM footprint ──────────────────────────────
    print("Computing target grid from DPM footprint...")
    transform, width, height = get_target_grid(DPM_PATH)
    print(f"  Grid: {height} rows x {width} cols")
    print(f"  Transform: {transform}\n")

    bands = {}
    stats = []

    # ── 2. DPM ────────────────────────────────────────────────────────────────
    print("Processing DPM...")
    # DPM is uint8: 0=no change, 128-255=change (higher=more damage)
    # Normalise to [0, 1] where 0=no damage, 1=max damage
    with rasterio.open(DPM_PATH) as src:
        dpm_raw = src.read(1).astype("float32")
        dpm_nodata = src.nodata if src.nodata else 0
    dpm_raw[dpm_raw == dpm_nodata] = np.nan
    # Values 1–127 are water/mask; 128–255 are damage scaled
    dpm_raw[(dpm_raw > 0) & (dpm_raw < 128)] = np.nan
    dpm_norm = (dpm_raw - 128.0) / 127.0          # [0, 1]
    dpm_norm = np.clip(dpm_norm, 0, 1)

    # Warp the normalised DPM (write temp, then warp)
    tmp_dpm = OUT_DIR / "_tmp_dpm.tif"
    with rasterio.open(DPM_PATH) as src:
        profile = src.profile.copy()
        profile.update(dtype="float32", nodata=np.nan)
        with rasterio.open(tmp_dpm, "w", **profile) as dst:
            dst.write(dpm_norm, 1)

    dpm_arr = warp_raster(tmp_dpm, OUT_DIR / "dpm.tif",
                          transform, width, height,
                          resampling=Resampling.average)
    tmp_dpm.unlink()
    bands["dpm"] = dpm_arr
    stats.append(band_stats(dpm_arr, "dpm"))
    print(f"  valid pixels: {np.isfinite(dpm_arr).sum():,}")

    # ── 3. Vs30 ───────────────────────────────────────────────────────────────
    print("Processing Vs30...")
    vs30_arr = warp_raster(VS30_PATH, OUT_DIR / "vs30.tif",
                           transform, width, height,
                           resampling=Resampling.bilinear)
    vs30_arr[vs30_arr < 0] = np.nan   # -1 nodata
    bands["vs30"] = vs30_arr
    stats.append(band_stats(vs30_arr, "vs30"))
    print(f"  valid pixels: {np.isfinite(vs30_arr).sum():,}")

    # ── 4. Zhu 2017 ───────────────────────────────────────────────────────────
    print("Processing Zhu 2017 liquefaction model...")
    zhu_arr = warp_raster(ZHU_PATH, OUT_DIR / "zhu2017.tif",
                          transform, width, height,
                          resampling=Resampling.bilinear)
    zhu_arr[zhu_arr >= 999] = np.nan  # nodata=999
    bands["zhu2017"] = zhu_arr
    stats.append(band_stats(zhu_arr, "zhu2017"))
    print(f"  valid pixels: {np.isfinite(zhu_arr).sum():,}")

    # ── 5. Geology ────────────────────────────────────────────────────────────
    print("Processing geology...")
    geo_gdf = gpd.read_file(GEOLOGY_SHP)

    # Add integer code column
    geo_gdf["geo_code"] = geo_gdf["PTYPE"].map(GEOLOGY_CODES).fillna(99).astype(int)
    geo_arr = rasterize_vector(geo_gdf, transform, width, height,
                               burn_col="geo_code", fill=0,
                               dtype="int16", all_touched=False)
    geo_arr = geo_arr.astype("float32")
    geo_arr[geo_arr == 0] = np.nan    # 0 = outside geology extent
    save_band(geo_arr, OUT_DIR / "geology.tif", transform, nodata=np.nan)
    bands["geology"] = geo_arr
    stats.append(band_stats(geo_arr, "geology"))

    # Binary high-susceptibility mask
    geo_gdf["is_high_liq"] = geo_gdf["PTYPE"].apply(
        lambda x: 1.0 if str(x).strip().lower() in HIGH_LIQ_PTYPES else 0.0)
    geo_liq = rasterize_vector(geo_gdf, transform, width, height,
                               burn_col="is_high_liq", fill=0,
                               dtype="float32", all_touched=False)
    save_band(geo_liq, OUT_DIR / "geology_liq.tif", transform, nodata=np.nan)
    bands["geology_liq"] = geo_liq
    stats.append(band_stats(geo_liq.astype("float32"), "geology_liq"))
    print(f"  high-liq pixels: {(geo_liq == 1).sum():,} / {geo_liq.size:,}")

    # ── 6. Label: observation points (buffered) ───────────────────────────────
    print("Processing ground failure label (observation points)...")
    obs_gdf = gpd.read_file(OBS_SHP).to_crs(TARGET_CRS)
    obs_buf = obs_gdf.copy()
    obs_buf["geometry"] = obs_buf.geometry.buffer(BUFFER_M)
    label_pts = rasterize_vector(obs_buf, transform, width, height,
                                  burn_val=1.0, fill=0.0,
                                  dtype="float32", all_touched=True)
    save_band(label_pts, OUT_DIR / "label_pts.tif", transform, nodata=-1.0)
    bands["label_pts"] = label_pts
    stats.append(band_stats(label_pts, "label_pts"))
    print(f"  labeled pixels (1): {int((label_pts == 1).sum()):,}")

    # ── 7. Label: surface rupture (buffered) ──────────────────────────────────
    print("Processing ground failure label (surface rupture)...")
    rup_gdf = gpd.read_file(RUPTURE_SHP).to_crs(TARGET_CRS)
    rup_buf = rup_gdf.copy()
    rup_buf["geometry"] = rup_buf.geometry.buffer(BUFFER_M)
    label_rup = rasterize_vector(rup_buf, transform, width, height,
                                  burn_val=1.0, fill=0.0,
                                  dtype="float32", all_touched=True)
    save_band(label_rup, OUT_DIR / "label_rupture.tif", transform, nodata=-1.0)
    bands["label_rupture"] = label_rup
    stats.append(band_stats(label_rup, "label_rupture"))
    print(f"  labeled pixels (1): {int((label_rup == 1).sum()):,}")

    # ── 8. Multi-band stack ───────────────────────────────────────────────────
    print("\nWriting multi-band feature stack...")
    band_order = ["dpm", "vs30", "zhu2017", "geology", "geology_liq",
                  "label_pts", "label_rupture"]
    stack_path = OUT_DIR / "feature_stack.tif"
    profile = {
        "driver":    "GTiff",
        "dtype":     "float32",
        "crs":       TARGET_CRS,
        "transform": transform,
        "width":     width,
        "height":    height,
        "count":     len(band_order),
        "nodata":    np.nan,
        "compress":  "deflate",
    }
    with rasterio.open(stack_path, "w", **profile) as dst:
        for i, name in enumerate(band_order, start=1):
            dst.write(bands[name].astype("float32"), i)
            dst.update_tags(i, name=name)
    print(f"  Saved: {stack_path}  ({len(band_order)} bands)")

    # ── 9. Statistics table ───────────────────────────────────────────────────
    df = pd.DataFrame(stats)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n--- Band Statistics ---")
    print(df.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")

    # ── 10. Diagnostic plot ───────────────────────────────────────────────────
    print("\nGenerating diagnostic plot...")
    _make_diagnostic_plot(bands, transform, width, height, band_order)
    print("Done.\n")


def _make_diagnostic_plot(bands: dict, transform, width, height, band_order):
    """6-panel plot of all feature bands."""
    cmaps = {
        "dpm":          ("magma",   "DPM Damage Intensity", "[0–1]"),
        "vs30":         ("RdYlGn",  "Vs30 [m/s]", "m/s"),
        "zhu2017":      ("YlOrRd",  "Zhu 2017 Liq. P", "[0–1]"),
        "geology":      ("tab20",   "Geology Code", "code"),
        "geology_liq":  ("RdBu_r",  "High Liq. Geology", "0/1"),
        "label_pts":    ("Reds",    "Label (Obs Pts buffered)", "0/1"),
        "label_rupture":("Reds",    "Label (Rupture buffered)", "0/1"),
    }

    n = len(band_order)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4))
    fig.patch.set_facecolor("#0d0d1a")
    axes = axes.flatten()

    for i, name in enumerate(band_order):
        ax = axes[i]
        ax.set_facecolor("#0d0d1a")
        arr = bands[name]
        cmap_name, title, units = cmaps.get(name, ("viridis", name, ""))
        vmin = np.nanpercentile(arr[np.isfinite(arr)], 2) if np.isfinite(arr).any() else 0
        vmax = np.nanpercentile(arr[np.isfinite(arr)], 98) if np.isfinite(arr).any() else 1
        if name in ("label_pts", "label_rupture", "geology_liq"):
            vmin, vmax = 0, 1

        im = ax.imshow(arr, cmap=cmap_name, vmin=vmin, vmax=vmax,
                       interpolation="nearest", aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.label.set_color("white")
        cbar.ax.tick_params(colors="#aaaacc", labelsize=7)
        ax.set_title(f"{title}\n{units}", color="white", fontsize=8,
                     fontweight="bold", pad=4)
        ax.tick_params(colors="#aaaacc", labelsize=6)
        ax.set_xlabel("x (pixels)", color="#aaaacc", fontsize=6)
        ax.set_ylabel("y (pixels)", color="#aaaacc", fontsize=6)
        for spine in ax.spines.values():
            spine.set_edgecolor("#222244")

    # Hide unused panels
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Ridgecrest Feature Stack — 30 m UTM-11N",
                 color="white", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_png = FIG_DIR / "feature_stack_overview.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Saved: {out_png}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    os.chdir(project_root)
    sys.path.insert(0, str(project_root))
    main()
