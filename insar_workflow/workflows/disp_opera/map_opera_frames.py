#!/usr/bin/env python3
"""
Map OPERA DISP Frames
=====================

Scans the OPERA DISP download directory for frames and maps their extents over a
World Shaded Relief basemap. Produces separate PNGs for ascending and descending
passes (secondary acquisition UTC hour, same rule as process_opera_disp_stack.py).
"""

import matplotlib

matplotlib.use("Agg")  # file output only; avoids Qt/Wayland when no display

import argparse
import glob
import os
from pathlib import Path

import yaml
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.io.img_tiles as cimgt
import xarray as xr
import pyproj

from insar_workflow.utils.opera_disp_paths import pass_direction_from_opera_disp_path


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_frame_id(filename):
    fname = os.path.basename(filename)
    parts = fname.split('_')
    # OPERA convention: OPERA_L2_DISP-S1_{FRAMEID}_...
    # Look for part satisfying F\d{5}
    for p in parts:
        if p.startswith('F') and len(p) == 6 and p[1:].isdigit():
            return p
    return 'Unknown'

def get_frame_extent(nc_file):
    """
    Opens the NetCDF file, reads the projection and coordinates, 
    and returns variables needed to construct the bounding box in WGS84.
    """
    try:
        with xr.open_dataset(nc_file) as ds:
            # Check for spatial ref
            if 'spatial_ref' in ds:
                crs_wkt = ds.spatial_ref.attrs.get('crs_wkt', ds.spatial_ref.attrs.get('spatial_ref'))
            else:
                # Fallback or error
                raise ValueError("No spatial_ref found")
            
            # Get bounds in native CRS
            x = ds.x
            y = ds.y
            minx, maxx = x.min().item(), x.max().item()
            miny, maxy = y.min().item(), y.max().item()
            
            return crs_wkt, minx, maxx, miny, maxy
    except Exception as e:
        print(f"Error reading {nc_file}: {e}")
        return None


def bounds_latlon_from_native(crs_wkt, minx, maxx, miny, maxy):
    wgs84 = pyproj.CRS("EPSG:4326")
    native_crs = pyproj.CRS(crs_wkt)
    transformer = pyproj.Transformer.from_crs(native_crs, wgs84, always_xy=True)
    corners_x = [minx, minx, maxx, maxx]
    corners_y = [miny, maxy, maxy, miny]
    lons, lats = transformer.transform(corners_x, corners_y)
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    return min_lon, max_lon, min_lat, max_lat


def frame_extent_latlon(nc_file):
    res = get_frame_extent(nc_file)
    if not res:
        return None
    crs_wkt, minx, maxx, miny, maxy = res
    return bounds_latlon_from_native(crs_wkt, minx, maxx, miny, maxy)


def map_extent_for_polys(frame_polys, pad_deg=0.5):
    if not frame_polys:
        return None
    all_lons = []
    all_lats = []
    for bounds in frame_polys.values():
        min_lon, max_lon, min_lat, max_lat = bounds
        all_lons.extend([min_lon, max_lon])
        all_lats.extend([min_lat, max_lat])
    return [
        min(all_lons) - pad_deg,
        max(all_lons) + pad_deg,
        min(all_lats) - pad_deg,
        max(all_lats) + pad_deg,
    ]


def render_frame_map(frame_polys, title, output_path, edge_color="#c41e3a"):
    """Write one basemap figure with rectangular frame outlines."""
    if not frame_polys:
        return False

    map_extent = map_extent_for_polys(frame_polys)
    url = (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        "World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}.jpg"
    )
    tiler = cimgt.GoogleTiles(url=url)

    fig = plt.figure(figsize=(12, 12))
    ax = plt.axes(projection=tiler.crs)
    ax.set_extent(map_extent, crs=ccrs.PlateCarree())

    span = max(map_extent[1] - map_extent[0], map_extent[3] - map_extent[2])
    zoom = 8 if span < 2 else (6 if span < 10 else 4)
    print(f"  Using zoom level {zoom}")
    ax.add_image(tiler, zoom)

    for fid, bounds in frame_polys.items():
        min_lon, max_lon, min_lat, max_lat = bounds
        x = [min_lon, max_lon, max_lon, min_lon, min_lon]
        y = [min_lat, min_lat, max_lat, max_lat, min_lat]
        ax.plot(
            x,
            y,
            transform=ccrs.PlateCarree(),
            color=edge_color,
            linewidth=2,
            alpha=0.9,
        )
        cx = (min_lon + max_lon) / 2
        cy = (min_lat + max_lat) / 2
        ax.text(
            cx,
            cy,
            fid,
            transform=ccrs.PlateCarree(),
            color="white",
            fontsize=12,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=2),
        )

    gl = ax.gridlines(draw_labels=True, linestyle="--", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    plt.title(title)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Map saved to {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Map OPERA DISP frame footprints (separate ASC / DESC PNGs)."
    )
    parser.add_argument("--config", default="config_disp.yaml", help="Path to config file")
    parser.add_argument(
        "--output",
        default="results/figures/disp_opera/frames_map.png",
        help="Base path; writes <stem>_asc<ext> and <stem>_desc<ext>",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Config file {args.config} not found.")
        return

    config = load_config(args.config)
    data_dir = config["download"]["output_directory"]

    print(f"Scanning {data_dir} for frames (per granule pass)...")
    files = glob.glob(os.path.join(data_dir, "**", "*.nc"), recursive=True)

    if not files:
        print("No .nc files found.")
        return

    # One representative file per (frame_id, pass) for footprint
    frame_by_pass = {}
    skipped = 0
    for f in files:
        pdir = pass_direction_from_opera_disp_path(f)
        if pdir is None:
            skipped += 1
            continue
        fid = parse_frame_id(f)
        key = (fid, pdir)
        if key not in frame_by_pass:
            frame_by_pass[key] = f

    if skipped:
        print(f"  ({skipped} files skipped — could not parse secondary time for pass)")

    polys_asc = {}
    polys_desc = {}
    for (fid, pdir), fpath in sorted(frame_by_pass.items(), key=lambda x: (x[0][1], x[0][0])):
        print(f"  Reading extent for {fid} ({pdir})...")
        ext = frame_extent_latlon(fpath)
        if not ext:
            continue
        if pdir == "asc":
            polys_asc[fid] = ext
        else:
            polys_desc[fid] = ext

    print(
        f"Unique footprints: ascending {len(polys_asc)} {sorted(polys_asc.keys())}, "
        f"descending {len(polys_desc)} {sorted(polys_desc.keys())}"
    )

    out = Path(args.output)
    stem = out.stem
    ext = out.suffix if out.suffix else ".png"
    out_asc = out.parent / f"{stem}_asc{ext}"
    out_desc = out.parent / f"{stem}_desc{ext}"

    if polys_asc:
        print("Generating ascending map...")
        render_frame_map(
            polys_asc,
            "OPERA DISP frames — ascending (secondary UTC hour < 12)",
            out_asc,
            edge_color="#1a5276",
        )
    else:
        print("No ascending frames found; skipping ascending map.")

    if polys_desc:
        print("Generating descending map...")
        render_frame_map(
            polys_desc,
            "OPERA DISP frames — descending (secondary UTC hour ≥ 12)",
            out_desc,
            edge_color="#922b21",
        )
    else:
        print("No descending frames found; skipping descending map.")


if __name__ == "__main__":
    main()
