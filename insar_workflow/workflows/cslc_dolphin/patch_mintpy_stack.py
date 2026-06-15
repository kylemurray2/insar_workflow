#!/usr/bin/env python3
"""
Patch MintPy ifgramStack.h5 with geocoding metadata from geometryGeo.h5.

Dolphin GeoTIFF outputs are natively geocoded. When MintPy's load_data (falling back
to ISCE or GDAL) generates ifgramStack.h5, it sometimes drops the map coordinates.
This causes MintPy to assume the stack is in radar coordinates, leading to a
FileNotFoundError for geometryRadar.h5 during subsequent steps.

This script elegantly injects the missing geographic attributes into ifgramStack.h5
so MintPy natively recognizes it as geocoded.

Usage:
    python3 patch_mintpy_stack.py results/mintpy_T064
"""

import sys
from pathlib import Path
import h5py

def main():
    if len(sys.argv) < 2:
        print("Usage: patch_mintpy_stack.py <mintpy_work_dir>")
        sys.exit(1)

    work_dir = Path(sys.argv[1]).resolve()
    ifg_path = work_dir / "inputs" / "ifgramStack.h5"
    geo_path = work_dir / "inputs" / "geometryGeo.h5"

    if not ifg_path.exists():
        print(f"Error: {ifg_path} not found. Run smallbaselineApp.py load_data first.")
        sys.exit(1)
        
    if not geo_path.exists():
        print(f"Error: {geo_path} not found. Run create_geometry.py first.")
        sys.exit(1)

    print(f"Reading geographic attributes from: {geo_path.name}")
    try:
        with h5py.File(geo_path, "r") as fg:
            geo_attrs = {k: v for k, v in fg.attrs.items()}
    except Exception as e:
        print(f"Error reading {geo_path}: {e}")
        sys.exit(1)

    keys_to_transfer = [
        "X_FIRST", "Y_FIRST", "X_STEP", "Y_STEP", 
        "X_UNIT", "Y_UNIT", "EPSG", "UTM_ZONE"
    ]

    print(f"Patching: {ifg_path.name}")
    patched = 0
    with h5py.File(ifg_path, "r+") as fi:
        for k in keys_to_transfer:
            if k in geo_attrs:
                fi.attrs[k] = geo_attrs[k]
                patched += 1
                
        # Fix missing WAVELENGTH exception for Sentinel-1 missing from metadata
        if "WAVELENGTH" not in fi.attrs:
            fi.attrs["WAVELENGTH"] = "0.05546576"
            patched += 1
            
        # Fix missing ALOOKS and RLOOKS (MintPy inversion weights)
        if "ALOOKS" not in fi.attrs:
            fi.attrs["ALOOKS"] = "1"
            patched += 1
            
        if "RLOOKS" not in fi.attrs:
            fi.attrs["RLOOKS"] = "1"
            patched += 1
            
        # Fix missing PLATFORM to bypass Envisat-specific corrections
        if "PLATFORM" not in fi.attrs:
            fi.attrs["PLATFORM"] = "Sentinel-1"
            patched += 1
                
    print(f"Successfully injected {patched} geocoding attributes into ifgramStack.h5.")
    print("MintPy will now natively detect this stack as geocoded.")

if __name__ == "__main__":
    main()
