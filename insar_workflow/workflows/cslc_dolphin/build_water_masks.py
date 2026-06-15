"""
Crop NALCMS land cover to the project AOI, build water masks, and attach them
to Dolphin run configs.

Mask conventions
----------------
Dolphin / SNAPHU (layover_shadow_mask_files, mask_file): 0 = water/masked, 1 = land/valid
MintPy waterMask.h5 (via prep_for_mintpy): True / 1 = water (excluded)

Usage (from project root, e.g. /d/loma):
    python /d/searles/src/workflows/cslc_dolphin/build_water_masks.py

Adjust TRACK_FILTER below to process one track, or None for all dolphin_config_T*.yaml.
Run again after changing AOI, strides, or land-cover settings (before dolphin run).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from dolphin.io import VRTStack
from dolphin.workflows.config import DisplacementWorkflow
from opera_utils import group_by_burst


from insar_workflow.processing.landcover_water_mask import (  # noqa: E402
    BAY_AREA_VALIDATION_POINTS,
    DEFAULT_NALCMS_USA_LANDCOVER,
    crop_landcover_to_aoi,
    parse_water_classes,
    sample_landcover_at_points,
    save_validation_report,
    summarize_landcover,
    subset_vrt_stack_to_bounds,
    utm_bounds_from_polygon,
    warp_mask_to_like_raster,
    write_water_mask_geotiff,
)
from insar_workflow.utils.project_config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    get_dolphin_config,
    get_dolphin_tracks,
    load_project_config,
)

# --- User-adjustable ---
TRACK_FILTER: Optional[str] = None  # e.g. "T035"; None = all tracks in configs_dir
VALIDATION_POINTS = BAY_AREA_VALIDATION_POINTS


def _water_mask_cfg(dolphin_cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict(dolphin_cfg.get("water_mask") or {})


def _build_aoi_products(
    active_root: Path,
    dolphin_cfg: Dict[str, Any],
    polygon_wkt: str,
) -> Dict[str, Any]:
    wm = _water_mask_cfg(dolphin_cfg)
    if wm.get("enabled") is False:
        raise RuntimeError("dolphin.water_mask.enabled is false — nothing to build.")

    landcover_path = Path(
        wm.get("landcover_file") or DEFAULT_NALCMS_USA_LANDCOVER
    )
    if not landcover_path.exists():
        raise FileNotFoundError(f"Land-cover source not found: {landcover_path}")

    buffer_deg = float(wm.get("buffer_deg", 0.01))
    water_classes = parse_water_classes(wm.get("water_classes"))
    lc_dir = active_root / wm.get("cropped_landcover_dir", "data/temp/landcover")
    cropped_lc = lc_dir / "nalcms_aoi.tif"
    utm_mask = lc_dir / "water_mask_utm.tif"
    report_path = lc_dir / "water_mask_validation.json"

    print(f"Land-cover source: {landcover_path}")
    print(f"Cropping to AOI (buffer={buffer_deg} deg)...")
    crop_landcover_to_aoi(landcover_path, cropped_lc, polygon_wkt, buffer_deg)

    from osgeo import gdal

    ds = gdal.Open(str(cropped_lc))
    if ds is None:
        raise RuntimeError(f"Could not open cropped land cover: {cropped_lc}")
    lc_arr = ds.GetRasterBand(1).ReadAsArray()
    ds = None
    summary = summarize_landcover(lc_arr, water_classes)
    samples = sample_landcover_at_points(cropped_lc, VALIDATION_POINTS)

    print("\n--- Land-cover class histogram (cropped AOI) ---")
    for cls, count in sorted(summary["class_histogram"].items()):
        pct = 100.0 * count / summary["n_pixels"]
        print(f"  class {cls:2d}: {count:8d} px ({pct:5.1f}%)")
    print(
        f"Water fraction (classes {list(water_classes)}): "
        f"{summary['water_fraction']:.1%}"
    )

    print("\n--- Spot-check samples ---")
    mismatches = 0
    for row in samples:
        ok = "OK" if row["match"] else "MISMATCH"
        if not row["match"]:
            mismatches += 1
        print(
            f"  {row['label']:16s} expected={row['expected_class']} "
            f"observed={row['observed_class']} [{ok}]"
        )
    if mismatches:
        print(
            f"WARNING: {mismatches} validation point(s) outside cropped buffer or "
            "unexpected class — review water_classes if needed."
        )

    utm_epsg = int(dolphin_cfg.get("utm_epsg", 32610))
    bounds = utm_bounds_from_polygon(polygon_wkt, utm_epsg)
    strides = dolphin_cfg.get("strides") or {"x": 1, "y": 1}
    x_res = 5.0 * float(strides.get("x", 1))
    y_res = 10.0 * float(strides.get("y", 1))

    print(f"\nWriting UTM water mask EPSG:{utm_epsg} at {x_res}×{y_res} m...")
    write_water_mask_geotiff(
        cropped_lc,
        utm_mask,
        water_classes,
        dst_epsg=utm_epsg,
        dst_bounds=bounds,
        x_res=x_res,
        y_res=y_res,
    )

    report = {
        "landcover_source": str(landcover_path),
        "cropped_landcover": str(cropped_lc),
        "utm_water_mask": str(utm_mask),
        "water_classes": list(water_classes),
        "dolphin_convention": "0=water/masked, 1=land/valid (layover_shadow_mask_files, mask_file)",
        "mintpy_convention": "waterMask True/1=water (written by prep_for_mintpy.py after Dolphin)",
        "class_definitions": {
            "0": "NALCMS unlabeled; open ocean/bay water in coastal AOIs",
            "18": "NALCMS Water",
            "11": "NLCD open water (use if NLCD source)",
        },
        "summary": summary,
        "validation_points": samples,
        "utm_epsg": utm_epsg,
        "utm_bounds": list(bounds),
        "output_resolution_m": [x_res, y_res],
    }
    save_validation_report(report_path, report)
    print(f"Validation report: {report_path}")

    return {
        "cropped_landcover": cropped_lc,
        "utm_water_mask": utm_mask,
        "water_classes": water_classes,
        "report_path": report_path,
    }


def _burst_mask_paths(
    cfg: DisplacementWorkflow,
    utm_mask: Path,
    mask_out_dir: Path,
) -> List[Path]:
    """Per-burst masks for PS + phase linking (layover_shadow_mask_files)."""
    grouped = group_by_burst(cfg.cslc_file_list)
    bounds = cfg.output_options.bounds
    bounds_epsg = cfg.output_options.bounds_epsg
    subdataset = cfg.input_options.subdataset
    mask_paths: List[Path] = []

    for burst_id, burst_files in sorted(grouped.items()):
        burst_dir = mask_out_dir / burst_id
        burst_dir.mkdir(parents=True, exist_ok=True)
        vrt_stack = VRTStack(
            burst_files,
            subdataset=subdataset,
            outfile=burst_dir / "slc_stack.vrt",
        )
        if bounds is not None and bounds_epsg is not None:
            subset_vrt_stack_to_bounds(vrt_stack, bounds, bounds_epsg)

        out_mask = burst_dir / f"{burst_id}_water_mask.tif"
        warp_mask_to_like_raster(utm_mask, vrt_stack.outfile, out_mask)
        mask_paths.append(out_mask)
        from osgeo import gdal

        valid_frac = float(np.mean(gdal.Open(str(out_mask)).ReadAsArray() == 1))
        print(f"  {burst_id}: {out_mask.name}  land_fraction={valid_frac:.1%}")

    return mask_paths


def _stitched_mask_path(
    cfg: DisplacementWorkflow,
    utm_mask: Path,
    track_mask_dir: Path,
) -> Path:
    """
    Stitched-grid mask for Dolphin unwrap + timeseries (mask_file).

    Dolphin warps mask_file to match stitched IFGs via _get_matching_raster; if
    stitched products already exist, warp now for a size check.
    """
    out = track_mask_dir / "water_mask_stitched.tif"
    track_mask_dir.mkdir(parents=True, exist_ok=True)

    work_dir = Path(cfg.work_directory)
    stitched_ifg = None
    for candidate in (
        work_dir / "interferograms_stitched",
        work_dir / "interferograms",
    ):
        if candidate.is_dir():
            matches = sorted(candidate.glob("*.int.tif"))
            if matches:
                stitched_ifg = matches[0]
                break
    unwrapped = sorted((work_dir / "unwrapped").glob("*.unw.tif")) if (work_dir / "unwrapped").is_dir() else []
    template = unwrapped[0] if unwrapped else stitched_ifg

    if template is not None:
        print(f"  Stitched mask template: {template.name}")
        warp_mask_to_like_raster(utm_mask, template, out)
    else:
        print("  No stitched IFG/unw yet — using UTM mask (Dolphin will warp at unwrap).")
        out = utm_mask
    return out


def _patch_dolphin_config(
    config_path: Path,
    burst_mask_paths: List[Path],
    stitched_mask_path: Path,
) -> None:
    with open(config_path, "r") as f:
        cfg_dict = yaml.safe_load(f)

    cfg_dict["layover_shadow_mask_files"] = [str(p) for p in burst_mask_paths]
    cfg_dict["mask_file"] = str(stitched_mask_path)

    ts_opts = dict(cfg_dict.get("timeseries_options") or {})
    ts_opts["apply_mask_to_timeseries"] = True
    cfg_dict["timeseries_options"] = ts_opts

    unwrap_opts = dict(cfg_dict.get("unwrap_options") or {})
    unwrap_opts["zero_where_masked"] = True
    cfg_dict["unwrap_options"] = unwrap_opts

    with open(config_path, "w") as f:
        yaml.safe_dump(cfg_dict, f, sort_keys=False)

    print(f"Updated {config_path.name}:")
    print(f"  layover_shadow_mask_files: {len(burst_mask_paths)} burst mask(s)")
    print(f"  mask_file: {stitched_mask_path}")
    print("  timeseries_options.apply_mask_to_timeseries: true")
    print("  unwrap_options.zero_where_masked: true")


def main() -> None:
    proj_conf = load_project_config()
    active_root = DEFAULT_CONFIG_PATH.parent
    dolphin_cfg = get_dolphin_config(proj_conf)
    wm = _water_mask_cfg(dolphin_cfg)

    polygon_wkt = dolphin_cfg["polygon"]
    aoi = _build_aoi_products(active_root, dolphin_cfg, polygon_wkt)

    configs_dir = active_root / dolphin_cfg.get("configs_dir", "results/configs")
    tracks = [TRACK_FILTER] if TRACK_FILTER else get_dolphin_tracks(proj_conf)
    mask_root = active_root / wm.get("mask_output_dir", "data/temp/water_masks")

    for track in tracks:
        config_path = configs_dir / f"dolphin_config_{track}.yaml"
        if not config_path.exists():
            print(f"Skipping missing config: {config_path}")
            continue
        print(f"\n=== Masks for {track} ===")
        cfg = DisplacementWorkflow.from_yaml(config_path)
        track_mask_dir = mask_root / track
        burst_paths = _burst_mask_paths(cfg, aoi["utm_water_mask"], track_mask_dir)
        stitched_path = _stitched_mask_path(cfg, aoi["utm_water_mask"], track_mask_dir)
        _patch_dolphin_config(config_path, burst_paths, stitched_path)

    print(
        "\nWater masks ready for Dolphin (PS, phase linking, unwrap, timeseries)."
        "\nAfter Dolphin completes, run prep_for_mintpy.py to build MintPy waterMask.h5."
    )


if __name__ == "__main__":
    main()
