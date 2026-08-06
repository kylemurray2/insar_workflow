#!/usr/bin/env python3
"""Write MintPy config for an ISCE2 stripmap ALOS stack."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from insar_workflow.utils.project_config import (
    format_mintpy_network_date,
    get_alos_config,
    get_mintpy_config,
    load_project_config,
    resolve_project_path,
)
from insar_workflow.workflows.alos_stripmap.alos_geom import (
    build_alos_water_mask,
    sync_alos_stack_metadata,
    sync_geom_roipac_rsc,
)


def _relative_path(path: Path, start: Path) -> str:
    try:
        rel = path.relative_to(start)
    except ValueError:
        rel = Path(os.path.relpath(path, start))
    return rel.as_posix()


def _choose_geometry_dir(stack_dir: Path) -> Path:
    """Return the geometry directory matching the stripmapStack ifgram grid."""
    candidates = [
        stack_dir / "geom_reference",
        stack_dir / "merged" / "geom_reference",
    ]
    for geom_dir in candidates:
        required = ["hgt.rdr", "lat.rdr", "lon.rdr", "los.rdr"]
        if all((geom_dir / name).is_file() for name in required):
            return geom_dir
    raise FileNotFoundError(
        "Could not find ALOS geometry files in %s/geom_reference or "
        "%s/merged/geom_reference" % (stack_dir, stack_dir)
    )


def _resolve_water_mask(geom_dir: Path, cfg: dict) -> Path | None:
    """Return land-cover water mask on the radar grid (build if missing)."""
    built = build_alos_water_mask(geom_dir, config_dict=cfg)
    if built is not None:
        return built
    for name in ("waterMask.rdr", "waterMask_mintpy.rdr"):
        path = geom_dir / name
        if path.is_file():
            return path
    return None


def _check_stack_grid_consistency(stack_dir: Path) -> None:
    """Fail fast when ISCE geometry and ifgrams are on different grids."""
    from insar_workflow.workflows.alos_stripmap.alos_geom import _gdal_size

    geom_lat = stack_dir / "geom_reference" / "lat.rdr"
    igrams = sorted(stack_dir.glob("Igrams/*/filt*_snaphu.unw"))
    if not geom_lat.is_file() or not igrams:
        return
    g_shape = _gdal_size(geom_lat)
    i_shape = _gdal_size(igrams[0])
    if g_shape is None or i_shape is None:
        return
    if g_shape != i_shape:
        raise RuntimeError(
            "ALOS stack grid mismatch: geom_reference is %dx%d but ifgrams are %dx%d. "
            "Finish rerunning the ISCE stack after changing azimuth/range looks:\n"
            "  bash results/configs/run_alos_isce.sh"
            % (*g_shape, *i_shape)
        )


def _harbor_subset_yx(geom_dir: Path, bbox: str, *, pad: int = 3) -> str | None:
    """Return mintpy.subset.yx from an SNWE box using lat/lon geometry rasters."""
    from osgeo import gdal
    import numpy as np

    vals = [v for v in str(bbox).replace(",", " ").split() if v]
    if len(vals) != 4:
        raise ValueError("mintpy_bbox must be SNWE: 'S N W E'")
    s, n, w, e = map(float, vals)
    lat = gdal.Open(str(geom_dir / "lat.rdr")).ReadAsArray()
    lon = gdal.Open(str(geom_dir / "lon.rdr")).ReadAsArray()
    mask = (lat >= s) & (lat <= n) & (lon >= w) & (lon <= e)
    if not np.any(mask):
        raise RuntimeError("mintpy_bbox %s does not intersect ALOS geometry" % bbox)
    rows, cols = np.where(mask)
    y0 = max(int(rows.min()) - pad, 0)
    y1 = min(int(rows.max()) + pad + 1, lat.shape[0])
    x0 = max(int(cols.min()) - pad, 0)
    x1 = min(int(cols.max()) + pad + 1, lat.shape[1])
    return "%d:%d,%d:%d" % (y0, y1, x0, x1)


def _run_prep_isce(
    *,
    mintpy_dir: Path,
    stack_dir: Path,
    geom_dir: Path,
    ref_date: str,
    water_mask: Path | None,
) -> None:
    """Write ISCE/MintPy .rsc sidecars (EARTH_RADIUS, looks, etc.)."""
    meta = stack_dir / "merged" / "SLC" / ref_date / "referenceShelve" / "data"
    if not meta.is_file():
        raise FileNotFoundError("Missing ISCE reference shelve: %s" % meta)

    geom_files = ["hgt.rdr", "lat.rdr", "lon.rdr", "los.rdr"]
    if water_mask and water_mask.is_file():
        geom_files.append(water_mask.name)

    rel = lambda p: _relative_path(p, mintpy_dir)
    cmd = [
        "prep_isce.py",
        "-m", rel(meta),
        "-g", rel(geom_dir),
        "-b", rel(stack_dir / "merged" / "baselines"),
        "-f", "%s/Igrams/*/filt*_snaphu.unw" % rel(stack_dir),
        "--geom-files", *geom_files,
    ]
    print("Running %s" % " ".join(cmd))
    subprocess.run(cmd, cwd=str(mintpy_dir), check=True)
    sync_geom_roipac_rsc(geom_dir)

    # Drop cached MintPy inputs if they lack radar metadata needed for subset.lalo.
    inputs = mintpy_dir / "inputs"
    for name in ("geometryRadar.h5", "ifgramStack.h5"):
        h5 = inputs / name
        if not h5.is_file():
            continue
        try:
            from mintpy.utils import readfile
            atr = readfile.read_attribute(str(h5))
            if atr.get("EARTH_RADIUS") is None:
                h5.unlink()
                print("Removed stale %s (missing EARTH_RADIUS)" % h5)
        except Exception:
            h5.unlink()
            print("Removed stale %s" % h5)


def _mintpy_bbox_lines(alos: dict, geom_dir: Path) -> list[str]:
    bbox = alos.get("mintpy_bbox") or alos.get("bbox")
    if not bbox:
        return []
    vals = [v for v in str(bbox).replace(",", " ").split() if v]
    if len(vals) != 4:
        raise ValueError("alos.mintpy_bbox must be SNWE: 'S N W E'")
    s, n, w, e = vals
    pad = int(alos.get("mintpy_bbox_pad", 3))
    yx = _harbor_subset_yx(geom_dir, bbox, pad=pad)
    return [
        "mintpy.subset.yx = %s" % yx,
        "mintpy.geocode.SNWE = %s,%s,%s,%s" % (s, n, w, e),
    ]


def write_mintpy_alos_config(
    *,
    stack_dir: Path | None = None,
    track_label: str = "ALOS",
) -> Path:
    cfg = load_project_config()
    alos = get_alos_config(cfg)
    mint = get_mintpy_config(cfg)
    stack_dir = stack_dir or resolve_project_path(
        alos.get("mintpy_stack_dir", alos.get("work_dir", "results/alos_stack")))
    configs_dir = resolve_project_path(alos.get("configs_dir", "results/configs"))
    mintpy_dir = resolve_project_path(alos.get("mintpy_dir", "results/mintpy_ALOS"))
    configs_dir.mkdir(parents=True, exist_ok=True)
    mintpy_dir.mkdir(parents=True, exist_ok=True)

    # Paths relative to mintpy_dir (MintPy cwd) — ISCE stripmapStack layout
    s = _relative_path(stack_dir, mintpy_dir)
    ref_date = alos.get("reference_date") or alos.get("referenceDate") or "20070520"
    geom_dir = _choose_geometry_dir(stack_dir)
    sync_alos_stack_metadata(stack_dir)
    _check_stack_grid_consistency(stack_dir)
    geom = _relative_path(geom_dir, mintpy_dir)
    meta = "%s/merged/SLC/%s/referenceShelve/data" % (s, ref_date)
    water_mask = _resolve_water_mask(geom_dir, cfg)
    water_mask_value = (
        _relative_path(water_mask, mintpy_dir) if water_mask and water_mask.is_file() else "auto"
    )

    _run_prep_isce(
        mintpy_dir=mintpy_dir,
        stack_dir=stack_dir,
        geom_dir=geom_dir,
        ref_date=ref_date,
        water_mask=water_mask,
    )

    lines = [
        "# Generated by insar_workflow alos_stripmap/prep_for_mintpy.py",
        "mintpy.load.processor = isce",
        "mintpy.load.metaFile = %s" % meta,
        "mintpy.load.baselineDir = %s/merged/baselines" % s,
        "mintpy.load.unwFile = %s/Igrams/*/filt*_snaphu.unw" % s,
        "mintpy.load.corFile = %s/Igrams/*/filt*.cor" % s,
        "mintpy.load.connCompFile = %s/Igrams/*/filt*_snaphu.unw.conncomp" % s,
        "mintpy.load.demFile = %s/hgt.rdr" % geom,
        "mintpy.load.lookupYFile = %s/lat.rdr" % geom,
        "mintpy.load.lookupXFile = %s/lon.rdr" % geom,
        "mintpy.load.incAngleFile = %s/los.rdr" % geom,
        "mintpy.load.waterMaskFile = %s" % water_mask_value,
        "mintpy.compute.cluster = %s" % mint.get("compute_cluster", "local"),
        "mintpy.compute.numWorker = %s" % mint.get("num_worker", 8),
        "mintpy.network.coherenceBased = no",
        "mintpy.network.minCoherence = %s" % mint.get("network_min_coherence", 0.35),
        "mintpy.troposphericDelay.method = no",
        "mintpy.topographicResidual = no",
        "mintpy.reference.lalo = auto",
        "mintpy.geocode = yes",
        "mintpy.save.kmz = no",
        "mintpy.network.startDate = %s" % format_mintpy_network_date(
            mint.get("date_start") or alos.get("date_start")),
        "mintpy.network.endDate = %s" % format_mintpy_network_date(
            mint.get("date_end") or alos.get("date_end")),
    ]
    lines.extend(_mintpy_bbox_lines(alos, geom_dir))
    out = configs_dir / ("mintpy_config_%s.txt" % track_label)
    out.write_text("\n".join(lines) + "\n")
    print("Wrote %s" % out)
    print("Run: cd %s && smallbaselineApp.py %s" % (mintpy_dir, out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MintPy config for ALOS stripmap stack")
    parser.add_argument("--stack-dir", default=None)
    parser.add_argument("--label", default="ALOS")
    args = parser.parse_args(argv)
    stack = resolve_project_path(args.stack_dir) if args.stack_dir else None
    write_mintpy_alos_config(stack_dir=stack, track_label=args.label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
