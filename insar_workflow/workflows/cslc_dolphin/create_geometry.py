#!/usr/bin/env python3
"""
Generate minimal geometry file for MintPy from DEM.
"""
from __future__ import annotations

import glob
import argparse
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import rasterio
from osgeo import gdal


from insar_workflow.utils.project_config import get_dolphin_config, load_project_config


def resolve_template(template: str) -> Path:
    """
    Accept: a single GeoTIFF path, a directory (first *.unw.tif or *.int.tif), or a glob.

    When unwrapping.method is pdcnf, Dolphin may not create unwrapped/*.unw.tif; use
    interferograms/*.int.tif (same grid) as template.

    If you use a shell glob, quote it so the shell does not expand to many arguments.
    """
    p = Path(template)
    if not p.exists():
        raise SystemExit(
            f"Template path does not exist: {p.resolve()}\n"
            "Use e.g. results/dolphin_T064/interferograms (or one .int.tif / .unw.tif inside)."
        )
    if p.is_file():
        return p
    if p.is_dir():
        matches = sorted(p.glob("*.unw.tif"))
        kind = "unw"
        if not matches:
            matches = sorted(p.glob("*.int.tif"))
            kind = "int"
        if not matches:
            raise SystemExit(
                f"No *.unw.tif or *.int.tif under directory: {p}\n"
                "With pdcnf, Dolphin often has no unwrapped/; point --template at interferograms/."
            )
        chosen = matches[0]
        print(f"Using first *.{kind}.tif in directory ({len(matches)} total): {chosen.name}")
        return chosen
    matches = sorted(glob.glob(template))
    if matches:
        chosen = Path(matches[0])
        print(f"Using first glob match ({len(matches)} total): {chosen}")
        return chosen
    raise SystemExit(
        f"Template not found: {template!r}\n"
        "Pass one .unw.tif or .int.tif file, a directory containing them, or a quoted glob."
    )


def main():
    parser = argparse.ArgumentParser(description="Create geometry file for MintPy")
    parser.add_argument("--dem", required=True, help="Input DEM file")
    parser.add_argument(
        "--template",
        required=True,
        help="One .unw.tif file, or a directory of them (first used), or a quoted glob",
    )
    parser.add_argument("--output", default="inputs/geometryGeo.h5", help="Output geometry file")
    args = parser.parse_args()

    template_path = resolve_template(args.template)

    with rasterio.open(template_path) as ds:
        gt = ds.transform
        width = ds.width
        height = ds.height
        epsg = ds.crs.to_epsg() if ds.crs else None

    if epsg is None:
        epsg = int(get_dolphin_config(load_project_config()).get("utm_epsg", 32611))

    x_first = gt.c
    y_first = gt.f
    x_step = gt.a
    y_step = gt.e

    x_last = x_first + width * x_step
    y_last = y_first + height * y_step

    print(f"Template size: {width} x {height}")
    print(f"Bounds: ({x_first}, {y_last}) to ({x_last}, {y_first})")
    print(f"Target CRS: EPSG:{epsg}")

    # Warp DEM to match template
    dem_warped = "/tmp/dem_warped.tif"
    cmd = (
        f'gdalwarp -t_srs "EPSG:{epsg}" -te {x_first} {y_last} {x_last} {y_first} '
        f"-tr {abs(x_step)} {abs(y_step)} -r bilinear {args.dem} {dem_warped} -overwrite"
    )
    print(f"Warping DEM: {cmd}")
    subprocess.run(cmd, shell=True, check=True)
    
    # Read warped DEM
    dem_ds = gdal.Open(dem_warped)
    height_data = dem_ds.ReadAsArray()
    print(f"DEM shape: {height_data.shape}")
    
    # Create HDF5 geometry file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with h5py.File(output_path, 'w') as f:
        # Height dataset
        f.create_dataset('height', data=height_data.astype(np.float32), compression='gzip')
        
        # Metadata
        f.attrs['PROCESSOR'] = 'dolphin'
        f.attrs['FILE_TYPE'] = 'geometry'
        f.attrs['WIDTH'] = str(width)
        f.attrs['LENGTH'] = str(height)
        f.attrs['X_FIRST'] = str(x_first)
        f.attrs['Y_FIRST'] = str(y_first)
        f.attrs['X_STEP'] = str(x_step)
        f.attrs['Y_STEP'] = str(y_step)
        f.attrs['X_UNIT'] = 'meters'
        f.attrs['Y_UNIT'] = 'meters'
        f.attrs['EPSG'] = str(epsg)
        zone = epsg % 100 if epsg >= 32601 else None
        f.attrs['UTM_ZONE'] = f"{zone}N" if zone else str(epsg)
        
    print(f"Created: {output_path}")

if __name__ == "__main__":
    main()
