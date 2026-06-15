#!/usr/bin/env python3
"""
Simplified OPERA DISP-S1 Processing Script

This version computes velocity per-frame FIRST, then mosaics the velocity maps.
This avoids complex temporal stitching that causes discontinuities.
"""
import argparse
import yaml
import glob
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
import pyproj
from shapely.ops import transform
import shapely.wkt

plt.style.use('seaborn-v0_8-whitegrid')

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_filename(filepath):
    """Parse frame ID and dates from OPERA filename."""
    fname = os.path.basename(filepath)
    parts = fname.split('_')
    # Frame ID is like F16941
    frame_id = [p for p in parts if p.startswith('F') and len(p) == 6][0]
    # Dates
    dates = [p for p in parts if len(p) == 16 and 'T' in p and 'Z' in p]
    ref_str, sec_str = dates[0], dates[1]
    return frame_id, ref_str, sec_str

def transform_polygon(polygon_wkt, target_crs_wkt):
    poly = shapely.wkt.loads(polygon_wkt)
    src_crs = pyproj.CRS("EPSG:4326")
    tgt_crs = pyproj.CRS(target_crs_wkt)
    project = pyproj.Transformer.from_crs(src_crs, tgt_crs, always_xy=True).transform
    return transform(project, poly)

def compute_frame_velocity(frame_files, minx, maxx, miny, maxy):
    """
    Compute velocity for a single frame's time series.
    Returns velocity DataArray and mean coherence DataArray.
    """
    # Load all timesteps for this frame
    disp_list = []
    coh_list = []
    times = []
    
    for f in sorted(frame_files, key=lambda x: parse_filename(x)[2]):  # Sort by secondary date
        try:
            _, ref_str, sec_str = parse_filename(f)
            sec_dt = datetime.strptime(sec_str, "%Y%m%dT%H%M%SZ")
            
            with xr.open_dataset(f) as ds:
                d = ds['displacement'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                c = ds['temporal_coherence'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                m = ds['recommended_mask'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                
                d = d.where(m == 1)
                c = c.where(m == 1)
                
                if d.notnull().sum() > 0:
                    disp_list.append(d.load())
                    coh_list.append(c.load())
                    times.append(sec_dt)
        except Exception as e:
            continue
    
    if len(disp_list) < 3:  # Need at least 3 points for velocity
        return None, None
    
    # Stack into time series
    disp_stack = xr.concat(disp_list, dim='time')
    disp_stack['time'] = pd.to_datetime(times)
    
    coh_stack = xr.concat(coh_list, dim='time')
    coh_stack['time'] = pd.to_datetime(times)
    
    # Compute velocity (linear fit)
    # Convert time to years from first observation
    t0 = pd.Timestamp(times[0])
    time_years = np.array([(pd.Timestamp(t) - t0).days / 365.25 for t in times])
    
    try:
        # Manual vectorized linear regression
        # For each pixel: velocity = cov(t, d) / var(t)
        
        # Time vector (1D)
        t = time_years
        n = len(t)
        t_mean = t.mean()
        t_var = np.sum((t - t_mean) ** 2)
        
        # Displacement: shape (time, y, x)
        d = disp_stack.values  # (time, y, x)
        
        # Mean over time for each pixel
        d_mean = np.nanmean(d, axis=0)  # (y, x)
        
        # Covariance: sum((t - t_mean) * (d - d_mean)) for each pixel
        t_centered = (t - t_mean).reshape(-1, 1, 1)  # (time, 1, 1) for broadcasting
        d_centered = d - d_mean  # (time, y, x)
        
        cov = np.nansum(t_centered * d_centered, axis=0)  # (y, x)
        
        # Velocity in meters/year
        velocity_mpy = cov / t_var
        
        # Convert to mm/yr
        velocity = velocity_mpy * 1000
        
        # Create DataArray with same coords as input
        velocity = xr.DataArray(
            velocity,
            dims=['y', 'x'],
            coords={'y': disp_stack.y, 'x': disp_stack.x}
        )
        
    except Exception as e:
        print(f"    Velocity fit failed: {e}")
        return None, None
    
    # Mean coherence
    mean_coh = coh_stack.mean(dim='time')
    
    return velocity, mean_coh

def process_path(path_id, files, config, output_dir):
    print(f"\nProcessing Path: {path_id} ({len(files)} files)")
    
    # 1. Group files by frame
    frame_files = {}
    valid_files = []
    
    print("  Validating and grouping files...")
    for f in files:
        try:
            with xr.open_dataset(f) as temp_ds:
                crs_wkt = temp_ds.spatial_ref.attrs.get('crs_wkt', temp_ds.spatial_ref.attrs.get('spatial_ref'))
        except Exception as e:
            print(f"  Skipping corrupted file: {os.path.basename(f)}")
            continue
        
        try:
            frame_id, ref_str, sec_str = parse_filename(f)
            sec_dt = datetime.strptime(sec_str, "%Y%m%dT%H%M%SZ")
            
            # Date filter
            proc_start = config['processing'].get('start_time')
            proc_end = config['processing'].get('end_time')
            
            if proc_start:
                if sec_dt.date() < pd.to_datetime(proc_start).date():
                    continue
            if proc_end:
                if sec_dt.date() > pd.to_datetime(proc_end).date():
                    continue
            
            if frame_id not in frame_files:
                frame_files[frame_id] = []
            frame_files[frame_id].append(f)
            valid_files.append(f)
        except Exception as e:
            continue
    
    if not frame_files:
        print("  No valid files after filtering.")
        return
    
    print(f"  Found {len(frame_files)} frames: {list(frame_files.keys())}")
    
    # 2. Get crop bounds
    polygon_wkt = config['search'].get('polygon')
    with xr.open_dataset(valid_files[0]) as ds:
        crs_wkt = ds.spatial_ref.attrs.get('crs_wkt', ds.spatial_ref.attrs.get('spatial_ref'))
    
    poly_proj = transform_polygon(polygon_wkt, crs_wkt)
    minx, miny, maxx, maxy = poly_proj.bounds
    print(f"  Cropping to: X({minx:.0f}, {maxx:.0f}), Y({miny:.0f}, {maxy:.0f})")
    
    # 3. Compute velocity for each frame
    velocity_maps = []
    coherence_maps = []
    
    for frame_id, flist in frame_files.items():
        print(f"  Computing velocity for {frame_id} ({len(flist)} files)...")
        vel, coh = compute_frame_velocity(flist, minx, maxx, miny, maxy)
        if vel is not None:
            velocity_maps.append(vel)
            coherence_maps.append(coh)
            print(f"    Done. Velocity range: {float(vel.min()):.1f} to {float(vel.max()):.1f} mm/yr")
    
    if not velocity_maps:
        print("  No velocity maps computed.")
        return
    
    # 4. Mosaic velocity maps with distance-weighted blending
    print("  Mosaicking velocity maps with feathering...")
    
    if len(velocity_maps) == 1:
        final_velocity = velocity_maps[0]
        final_coherence = coherence_maps[0]
    else:
        # Sort by Y coordinate (North to South)
        sorted_pairs = sorted(zip(velocity_maps, coherence_maps), 
                              key=lambda x: float(x[0].y.max()), reverse=True)
        velocity_maps = [p[0] for p in sorted_pairs]
        coherence_maps = [p[1] for p in sorted_pairs]
        
        # Start with the first frame
        merged_vel = velocity_maps[0]
        merged_coh = coherence_maps[0]
        
        for i in range(1, len(velocity_maps)):
            next_vel = velocity_maps[i]
            next_coh = coherence_maps[i]
            
            # Align to common grid
            m_vel, n_vel = xr.align(merged_vel, next_vel, join='outer')
            m_coh, n_coh = xr.align(merged_coh, next_coh, join='outer')
            
            # Create weight maps based on distance from data edge
            # For each frame, weight is 1 where it's the only data, 
            # and transitions to 0.5 at the center of overlap
            
            m_valid = m_vel.notnull()
            n_valid = n_vel.notnull()
            overlap = m_valid & n_valid
            
            if overlap.sum() > 0:
                # Find overlap y-range
                overlap_y = m_vel.y.where(overlap.any(dim='x'), drop=True)
                if len(overlap_y) > 0:
                    y_min_ov = float(overlap_y.min())
                    y_max_ov = float(overlap_y.max())
                    y_range = y_max_ov - y_min_ov
                    
                    if y_range > 0:
                        # Create linear weight: 1 at top of overlap, 0 at bottom
                        # This makes the northern frame dominate at top, southern at bottom
                        y_coords = m_vel.y.values
                        weight_1d = np.clip((y_coords - y_min_ov) / y_range, 0, 1)
                        
                        # Create 2D weight array
                        weight_m = xr.DataArray(
                            np.tile(weight_1d[:, np.newaxis], (1, len(m_vel.x))),
                            dims=['y', 'x'],
                            coords={'y': m_vel.y, 'x': m_vel.x}
                        )
                        weight_n = 1 - weight_m
                        
                        # Apply weights only in overlap region
                        # Outside overlap, use whichever frame has data
                        m_only = m_valid & ~n_valid
                        n_only = n_valid & ~m_valid
                        
                        # Weighted blend
                        blended = xr.where(overlap,
                                           m_vel * weight_m + n_vel * weight_n,
                                           xr.where(m_only, m_vel, n_vel))
                        
                        blended_coh = xr.where(overlap,
                                               m_coh * weight_m + n_coh * weight_n,
                                               xr.where(m_only, m_coh, n_coh))
                        
                        merged_vel = blended
                        merged_coh = blended_coh
                        print(f"    Feathered frame {i} over {y_range:.0f}m overlap")
                    else:
                        # No real overlap, just combine
                        merged_vel = m_vel.combine_first(n_vel)
                        merged_coh = m_coh.combine_first(n_coh)
                else:
                    merged_vel = m_vel.combine_first(n_vel)
                    merged_coh = m_coh.combine_first(n_coh)
            else:
                # No overlap
                merged_vel = m_vel.combine_first(n_vel)
                merged_coh = m_coh.combine_first(n_coh)
        
        final_velocity = merged_vel
        final_coherence = merged_coh
    
    # 5. Save and plot
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Determine flight direction
    sample_file = valid_files[0]
    _, _, sec_str = parse_filename(sample_file)
    sec_dt = datetime.strptime(sec_str, "%Y%m%dT%H%M%SZ")
    flight_dir = "asc" if sec_dt.hour < 12 else "desc"
    
    # Create proper output path
    proc_start = config['processing'].get('start_time', '20170101').replace('-', '')[:8]
    proc_end = config['processing'].get('end_time', '20220101').replace('-', '')[:8]
    date_range = f"{proc_start}_{proc_end}"
    
    out_path = Path(output_dir) / date_range / f"{flight_dir}_{path_id}"
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Save
    final_velocity.to_netcdf(out_path / f"velocity_{path_id}.nc")
    final_coherence.to_netcdf(out_path / f"coherence_{path_id}.nc")
    
    # Plot velocity
    fig, ax = plt.subplots(figsize=(10, 8))
    vmax = min(50, float(np.nanpercentile(np.abs(final_velocity.values), 98)))
    final_velocity.plot(ax=ax, cmap='RdBu_r', vmin=-vmax, vmax=vmax, 
                        cbar_kwargs={'label': 'Velocity (mm/yr)'})
    ax.set_title(f'Average LOS Velocity - Path {path_id}')
    ax.set_aspect('equal')
    plt.savefig(out_path / f"velocity_map_{path_id}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot coherence
    fig, ax = plt.subplots(figsize=(10, 8))
    final_coherence.plot(ax=ax, cmap='viridis', vmin=0, vmax=1,
                         cbar_kwargs={'label': 'Mean Coherence'})
    ax.set_title(f'Mean Temporal Coherence - Path {path_id}')
    ax.set_aspect('equal')
    plt.savefig(out_path / f"coherence_map_{path_id}.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Results saved to {out_path}")

def main():
    parser = argparse.ArgumentParser(description='Process OPERA DISP-S1 data (Simplified)')
    parser.add_argument('--config', required=True, help='Path to configuration file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    data_dir = config['download']['output_directory']
    output_dir = config['processing']['output_dir']
    
    # Find all paths
    print(f"Searching for data in {data_dir}")
    path_dirs = sorted(glob.glob(os.path.join(data_dir, '*')))
    path_dirs = [d for d in path_dirs if os.path.isdir(d)]
    
    if not path_dirs:
        print("No path directories found.")
        return
    
    paths = [os.path.basename(d) for d in path_dirs]
    print(f"Found paths: {paths}")
    
    for path_dir in path_dirs:
        path_id = os.path.basename(path_dir)
        files = glob.glob(os.path.join(path_dir, '*.nc'))
        if files:
            process_path(path_id, files, config, output_dir)

if __name__ == '__main__':
    main()
