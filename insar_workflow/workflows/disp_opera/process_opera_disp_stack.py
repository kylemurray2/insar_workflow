#!/usr/bin/env python3
"""
OPERA DISP-S1 Processing - Stack Stitching Approach

1. For each common acquisition date, load all path frames.
2. Stitch spatial frames by calculating and removing a scalar median bias in the overlap.
   (User validation confirms bias is largely scalar).
3. Stack the stitched displacements into a documented data cube.
4. Compute velocity from the stitched stack.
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
from sklearn.linear_model import RANSACRegressor
from numba import guvectorize, float64
import math
import concurrent.futures

from insar_workflow.utils.opera_disp_paths import (
    frame_dir_suffix,
    normalize_processing_frames,
    parse_opera_disp_filename,
    pass_direction_from_opera_disp_path,
    resolve_under_base,
    run_subpath,
)

plt.style.use('seaborn-v0_8-whitegrid')

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def add_cf_crs_metadata(ds, crs_wkt):
    """
    Attach CF-compatible CRS metadata so GIS tools (e.g., QGIS) georeference NetCDF grids.
    """
    if not crs_wkt:
        return ds

    ds = ds.copy()
    ds.attrs["Conventions"] = "CF-1.8"
    crs_attrs = {"spatial_ref": crs_wkt, "crs_wkt": crs_wkt}
    try:
        crs_attrs.update(pyproj.CRS(crs_wkt).to_cf())
    except Exception:
        pass
    ds["spatial_ref"] = xr.DataArray(0, attrs=crs_attrs)

    if "x" in ds.coords:
        ds["x"].attrs.setdefault("standard_name", "projection_x_coordinate")
        ds["x"].attrs.setdefault("long_name", "x coordinate of projection")
        ds["x"].attrs.setdefault("units", "m")
    if "y" in ds.coords:
        ds["y"].attrs.setdefault("standard_name", "projection_y_coordinate")
        ds["y"].attrs.setdefault("long_name", "y coordinate of projection")
        ds["y"].attrs.setdefault("units", "m")

    for var_name, da in ds.data_vars.items():
        if var_name == "spatial_ref":
            continue
        if "x" in da.dims and "y" in da.dims:
            ds[var_name].attrs["grid_mapping"] = "spatial_ref"

    return ds


def write_netcdf_atomic(ds, out_path):
    """
    Write NetCDF via temp file + atomic replace to avoid partial/locked targets.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    ds.to_netcdf(tmp_path, mode="w")
    os.replace(tmp_path, out_path)

def transform_polygon(polygon_wkt, target_crs_wkt):
    poly = shapely.wkt.loads(polygon_wkt)
    src_crs = pyproj.CRS("EPSG:4326")
    tgt_crs = pyproj.CRS(target_crs_wkt)
    project = pyproj.Transformer.from_crs(src_crs, tgt_crs, always_xy=True).transform
    return transform(project, poly)

def get_crop_bounds(valid_files, polygon_wkt):
    with xr.open_dataset(valid_files[0]) as ds:
        crs_wkt = ds.spatial_ref.attrs.get('crs_wkt', ds.spatial_ref.attrs.get('spatial_ref'))
    poly_proj = transform_polygon(polygon_wkt, crs_wkt)
    return poly_proj.bounds

def load_tropo_products(tropo_dir, polygon_wkt):
    """
    Load OPERA TROPO-ZENITH products for tropospheric delay correction.
    Returns a dictionary mapping dates to delay DataArrays.
    
    TROPO-ZENITH products contain:
    - zenith_total_delay: Combined hydrostatic + wet delay (meters)
    - zenith_wet_delay: Wet component only
    - zenith_hydrostatic_delay: Hydrostatic/dry component only
    """
    from pathlib import Path
    
    tropo_dir = Path(tropo_dir)
    if not tropo_dir.exists():
        print(f"    Warning: Tropo directory {tropo_dir} does not exist.")
        return {}
    
    tropo_files = list(tropo_dir.glob("*.nc"))
    if not tropo_files:
        print(f"    Warning: No TROPO-ZENITH products found in {tropo_dir}")
        return {}
    
    print(f"  Loading {len(tropo_files)} TROPO-ZENITH products...")
    
    tropo_delays = {}
    
    for f in tropo_files:
        try:
            # Parse date from filename
            # OPERA TROPO-ZENITH filename format: OPERA_L4_TROPO-ZENITH_YYYYMMDDTHHMMSS_...
            fname = f.name
            parts = fname.split('_')
            date_str = None
            for p in parts:
                if len(p) >= 8 and p[:8].isdigit():
                    date_str = p[:8]  # YYYYMMDD
                    break
            
            if not date_str:
                continue
                
            date_key = datetime.strptime(date_str, "%Y%m%d").date()
            
            # Load the zenith total delay
            with xr.open_dataset(f) as ds:
                # TROPO-ZENITH products typically have 'zenith_total_delay' variable
                # or similar. Check available variables.
                if 'zenith_total_delay' in ds:
                    delay = ds['zenith_total_delay']
                elif 'tropospheric_delay' in ds:
                    delay = ds['tropospheric_delay']
                else:
                    # Try first data variable
                    data_vars = list(ds.data_vars)
                    if data_vars:
                        delay = ds[data_vars[0]]
                    else:
                        continue
                
                # Store the delay (load into memory as tropo products are typically small)
                tropo_delays[date_key] = delay.load()
                
        except Exception as e:
            print(f"    Error loading tropo file {f.name}: {e}")
            continue
    
    print(f"  Loaded tropo delays for {len(tropo_delays)} dates.")
    return tropo_delays

def apply_tropo_correction(displacement, tropo_delay, disp_coords):
    """
    Apply tropospheric delay correction to displacement data.
    
    The TROPO-ZENITH product provides one-way zenith delay in meters.
    For InSAR, we need to account for:
    1. Two-way path (multiply by 2)
    2. Incidence angle projection (divide by cos(inc))
    3. Differential delay between reference and secondary dates
    
    For OPERA DISP products which are already differential displacements,
    we subtract the tropo delay difference from the displacement.
    
    Args:
        displacement: xarray DataArray of displacement (meters)
        tropo_delay: xarray DataArray of zenith delay (meters)
        disp_coords: Dictionary with 'x', 'y' coordinates and CRS info
    
    Returns:
        Corrected displacement DataArray
    """
    if tropo_delay is None:
        return displacement
    
    try:
        # Interpolate tropo delay to displacement grid
        # TROPO products are typically on a coarser grid (lat/lon)
        # Displacement is on a finer projected grid
        
        # Check if tropo has lat/lon coords
        if 'latitude' in tropo_delay.coords and 'longitude' in tropo_delay.coords:
            # Need to project displacement coords to lat/lon for interpolation
            # For now, use simple nearest-neighbor resampling
            
            # Get center lat/lon of displacement area
            # This is a simplified approach - assumes relatively uniform delay across small areas
            delay_value = float(tropo_delay.mean())
            
        elif 'x' in tropo_delay.coords and 'y' in tropo_delay.coords:
            # Same projection - can interpolate directly
            delay_interp = tropo_delay.interp(x=displacement.x, y=displacement.y, method='linear')
            delay_value = delay_interp.values
        else:
            # Scalar or unknown format - use mean
            delay_value = float(tropo_delay.mean())
        
        # Apply correction
        # OPERA DISP products are in LOS, tropo delay is in zenith
        # Typical incidence angle for Sentinel-1 is ~30-45 degrees
        # Using approximate factor of 1/cos(37°) ≈ 1.25 for zenith->LOS projection
        los_factor = 1.25
        
        # The delay is one-way, radar measures two-way
        two_way_factor = 2.0
        
        # Total correction factor
        correction = delay_value * two_way_factor * los_factor
        
        # Subtract delay from displacement (delay causes apparent motion toward satellite)
        corrected = displacement - correction
        
        return corrected
        
    except Exception as e:
        print(f"    Warning: Could not apply tropo correction: {e}")
        return displacement

def stitch_frames_for_date(files_for_date, minx, maxx, miny, maxy, config):
    """
    Stitch multiple frames for a single date using scalar median bias correction.
    Assumes files are sorted North-to-South (by Y coord).
    """
    # Load all frames
    das = []
    cohs = []
    
    # 1. Load and Crop
    loaded_frames = []
    for f in files_for_date:
        try:
            ds = xr.open_dataset(f, chunks={'y': 1024, 'x': 1024})
            # Load spatial ref once
            if not loaded_frames:
                crs = ds.spatial_ref
                
            d = ds['displacement'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
            c = ds['temporal_coherence'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
            m = ds['recommended_mask'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
            
            # Load additional quality layers
            cc = ds['connected_component_labels'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
            
            # Quality Threshold from config
            q_thresh = config['processing'].get('quality_threshold', 0.5)
            
            # Combined Mask
            # 1. Recommended Mask (1=Valid)
            mask = (m == 1)
            
            # 2. Coherence Threshold
            mask = mask & (c >= q_thresh)
            
            # 3. Connected Components (0=Background/Noise)
            mask = mask & (cc > 0)
            
            # 4. Water Mask (Explicitly exclude water)
            if 'water_mask' in ds:
                    w = ds['water_mask'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                    mask = mask & (w == 1)

            
            # Apply Mask
            d = d.where(mask)
            c = c.where(mask)

            if d.count().compute() > 0:
                loaded_frames.append({
                    'disp': d,
                    'coh': c,
                    'y_max': float(d.y.max())
                })
        except Exception as e:
            print(f"    Error loading {os.path.basename(f)}: {e}")
            continue

    if not loaded_frames:
        return None, None

    # 2. Sort North-to-South
    loaded_frames.sort(key=lambda x: x['y_max'], reverse=True)
    
    # 3. Stitch with Planar Ramp Removal and Feathering
    merged_disp = loaded_frames[0]['disp']
    merged_coh = loaded_frames[0]['coh']
    
    for i in range(1, len(loaded_frames)):
        next_disp = loaded_frames[i]['disp']
        next_coh = loaded_frames[i]['coh']
        
        # Overlap
        x_ov = np.intersect1d(merged_disp.x, next_disp.x)
        y_ov = np.intersect1d(merged_disp.y, next_disp.y)
        
        if len(x_ov) > 10 and len(y_ov) > 10:
            m_cut = merged_disp.sel(x=x_ov, y=y_ov)
            n_cut = next_disp.sel(x=x_ov, y=y_ov)
            
            # --- Scalar Correction (Median Bias) ---
            diff = m_cut - n_cut
            valid_mask = np.isfinite(diff)
            
            if valid_mask.sum().compute() > 10:
                diff_val = diff.compute()
                bias = float(np.nanmedian(diff_val))
                next_disp = next_disp + bias
            
            # --- Feathering (Enabled) ---
            # Re-align after correction
            m_aligned, n_aligned = xr.align(merged_disp, next_disp, join='outer')
            mc_aligned, nc_aligned = xr.align(merged_coh, next_coh, join='outer')
            
            m_valid = m_aligned.notnull()
            n_valid = n_aligned.notnull()
            overlap = m_valid & n_valid
            
            if overlap.sum().compute() > 0:
                # Geographic weighting (Linear transition North->South)
                # Overlap extent
                ov_y_coords = m_aligned.y.where(overlap.any(dim='x').compute(), drop=True)
                if len(ov_y_coords) > 0:
                    y_max_ov = float(ov_y_coords.max())
                    y_min_ov = float(ov_y_coords.min())
                    y_range = y_max_ov - y_min_ov
                    
                    if y_range > 0:
                        W = (m_aligned.y - y_min_ov) / y_range
                        W = W.clip(0, 1)
                        # Broadcast to 2D
                        W = xr.DataArray(np.tile(W.values[:, None], (1, len(m_aligned.x))),
                                            coords=m_aligned.coords, dims=m_aligned.dims).chunk({'y': 1024, 'x': 1024})
                        
                        # Blend in overlap
                        blended_disp = xr.where(overlap, 
                                                m_aligned * W + n_aligned * (1-W), 
                                                m_aligned.combine_first(n_aligned))
                        
                        blended_coh = xr.where(overlap, 
                                                mc_aligned * W + nc_aligned * (1-W), 
                                                mc_aligned.combine_first(nc_aligned))
                        
                        merged_disp = blended_disp
                        merged_coh = blended_coh
                    else:
                        merged_disp = m_aligned.combine_first(n_aligned)
                        merged_coh = mc_aligned.combine_first(nc_aligned)
                else:
                    merged_disp = m_aligned.combine_first(n_aligned)
                    merged_coh = mc_aligned.combine_first(nc_aligned)
            else:
                    merged_disp = m_aligned.combine_first(n_aligned)
                    merged_coh = mc_aligned.combine_first(nc_aligned)
        else:
            merged_disp = merged_disp.combine_first(next_disp)
            merged_coh = merged_coh.combine_first(next_coh)
            
    return merged_disp, merged_coh

# Define Solver (Numba Optimized)
# Signature: (n),(n),(m)->(m) 
# We pass a dummy array of valid size to define 'm'.
@guvectorize(["void(float64[:], float64[:], float64[:], float64[:])"], "(n),(n),(m)->(m)", nopython=True)
def robust_harmonic_solver_numba(y, t, dummy, out):
    n = y.shape[0]
    # Init output to NaN
    for k in range(6):
        out[k] = np.nan
        
    # Check valid
    valid_count = 0
    for i in range(n):
        if not np.isnan(y[i]):
            valid_count += 1
            
    if valid_count < 10:
        return

    # 1. First Pass OLS
    ATA = np.zeros((6, 6))
    ATy = np.zeros(6)
    
    pi2 = 2.0 * 3.141592653589793
    
    for i in range(n):
        if np.isnan(y[i]): continue
        ti = t[i]
        yi = y[i]
        omega = pi2 * ti
        
        # Basis: t, 1, sin, cos, sin2, cos2
        row0 = ti
        row1 = 1.0
        row2 = math.sin(omega)
        row3 = math.cos(omega)
        row4 = math.sin(2*omega)
        row5 = math.cos(2*omega)
        
        # Update ATy
        ATy[0] += row0 * yi
        ATy[1] += row1 * yi
        ATy[2] += row2 * yi
        ATy[3] += row3 * yi
        ATy[4] += row4 * yi
        ATy[5] += row5 * yi
        
        # Update ATA (Symmetric)
        vals = np.array([row0, row1, row2, row3, row4, row5])
        for r in range(6):
            for c in range(6):
                    ATA[r, c] += vals[r] * vals[c]

    # Solve x = ATA^-1 * ATy
    try:
        x = np.linalg.solve(ATA, ATy)
    except:
            return # Singular matrix
    
    # Store first pass
    for k in range(6):
        out[k] = x[k]

    # 2. Robust Steps (Filter > 2.5 MAD)
    residuals = np.empty(valid_count)
    res_idx = 0
    median_work = np.empty(valid_count)
    
    # Calculate residuals
    for i in range(n):
        if np.isnan(y[i]): continue
        ti = t[i]
        yi = y[i]
        omega = pi2 * ti
        pred = x[0]*ti + x[1] + x[2]*math.sin(omega) + x[3]*math.cos(omega) + x[4]*math.sin(2*omega) + x[5]*math.cos(2*omega)
        r = yi - pred
        residuals[res_idx] = r
        median_work[res_idx] = r
        res_idx += 1
        
    # Median of residuals
    med_resid = np.median(median_work)
    
    # MAD
    for i in range(valid_count):
        median_work[i] = abs(residuals[i] - med_resid)
        
    sigma_mad = 1.4826 * np.median(median_work)
    
    # 3. Second Pass OLS
    ATA[:] = 0.0
    ATy[:] = 0.0
    
    limit = 2.5 * sigma_mad
    inlier_count = 0
    
    res_ptr = 0
    for i in range(n):
        if np.isnan(y[i]): continue
        
        r = residuals[res_ptr]
        res_ptr += 1
        
        if abs(r) <= limit:
            inlier_count += 1
            ti = t[i]
            yi = y[i]
            omega = pi2 * ti
            
            row0 = ti
            row1 = 1.0
            row2 = math.sin(omega)
            row3 = math.cos(omega)
            row4 = math.sin(2*omega)
            row5 = math.cos(2*omega)
            
            vals = np.array([row0, row1, row2, row3, row4, row5])
            for j in range(6):
                ATy[j] += vals[j] * yi
                for k in range(6):
                    ATA[j, k] += vals[j] * vals[k]
                    
    if inlier_count > 10:
        try:
            x_final = np.linalg.solve(ATA, ATy)
            for k in range(6):
                out[k] = x_final[k]
        except:
            pass # Keep first pass

def process_path(path_id, files, config, output_dir):
    print(f"\nProcessing Path: {path_id} ({len(files)} files)")
    
    frames_ft = normalize_processing_frames(config["processing"].get("frame", "all"))
    frame_suffix = frame_dir_suffix(frames_ft)
    print(
        f"  Target frames: {'all (AOI)' if frames_ft is None else ', '.join(frames_ft)} "
        f"(output segment: {frame_suffix})"
    )

    # 1. Group by Secondary Date
    date_groups = {}
    valid_files = []
    
    proc_start = pd.to_datetime(config['processing'].get('start_time', '1900-01-01')).date()
    proc_end = pd.to_datetime(config['processing'].get('end_time', '2100-01-01')).date()

    for f in files:
        try:
            fid, _, sec_str = parse_opera_disp_filename(f)
            
            # Filter by frame if requested
            if frames_ft is not None and fid not in frames_ft:
                continue

            sec_dt = datetime.strptime(sec_str, "%Y%m%dT%H%M%SZ").date()
            if proc_start <= sec_dt <= proc_end:
                if sec_dt not in date_groups:
                    date_groups[sec_dt] = []
                date_groups[sec_dt].append(f)
                valid_files.append(f)
        except:
            continue
            
    sorted_dates = sorted(date_groups.keys())
    print(f"  Found {len(sorted_dates)} unique dates from {len(valid_files)} frames.")
    
    if not sorted_dates:
        print("  No dates found matching criteria.")
        return

    # Update range to actual data found for directory naming
    proc_start_actual = sorted_dates[0]
    proc_end_actual = sorted_dates[-1]

    # 2. Get Bounds
    # If single frame, bounds are naturally just that frame.
    minx, miny, maxx, maxy = get_crop_bounds([valid_files[0]], config['search']['polygon'])
    # print(f"  Bounds: {minx:.0f}, {maxx:.0f}, {miny:.0f}, {maxy:.0f}")
    
    # --- 3. Paths: Zarr under data/temp; figures and NetCDF/CSV under results/ ---
    sample_file = valid_files[0]
    flight_dir = pass_direction_from_opera_disp_path(sample_file)
    if flight_dir is None:
        raise RuntimeError(f"Cannot determine asc/desc from filename: {sample_file}")

    proc_conf = config["processing"]
    run_rel = run_subpath(
        flight_dir,
        path_id,
        proc_start_actual,
        proc_end_actual,
        frame_suffix,
    )

    cache_root = resolve_under_base(proc_conf.get("cache_directory", "data/temp"))
    figures_root = resolve_under_base(proc_conf.get("figures_directory", "results/figures/disp_opera"))
    outputs_root = resolve_under_base(proc_conf.get("outputs_directory", "results/outputs/disp_opera"))
    legacy_base = resolve_under_base(proc_conf.get("output_dir", output_dir))

    stack_zarr_path = cache_root / "opera_disp" / run_rel / f"stack_{path_id}.zarr"
    legacy_zarr_path = legacy_base / run_rel / f"stack_{path_id}.zarr"

    fig_dir = figures_root / run_rel
    data_out_dir = outputs_root / run_rel
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_out_dir.mkdir(parents=True, exist_ok=True)
    stack_zarr_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Zarr cache: {stack_zarr_path}")
    print(f"  Figures:    {fig_dir}")
    print(f"  Tabular:    {data_out_dir}")

    zarr_read_path = None
    if stack_zarr_path.exists():
        zarr_read_path = stack_zarr_path
    elif legacy_zarr_path.exists():
        zarr_read_path = legacy_zarr_path
        print(
            f"  Using legacy Zarr at {legacy_zarr_path}; "
            f"new builds write to {stack_zarr_path}"
        )

    if zarr_read_path is not None:
        print(f"  Found existing stack at {zarr_read_path}. Loading directly...")
        ds_reloaded = xr.open_zarr(zarr_read_path, consolidated=True)
        ds_stack = ds_reloaded['displacement'].chunk({'time': -1, 'y': 128, 'x': 128})
        coh_stack = ds_reloaded['coherence'].chunk({'time': -1, 'y': 128, 'x': 128})
        
        # CRS info might be lost in Zarr roundtrip, try to recover from attributes
        if 'crs_wkt' in ds_stack.attrs:
            crs_wkt = ds_stack.attrs['crs_wkt']
        else:
            # Fallback to loading from raw files
             try:
                with xr.open_dataset(valid_files[0]) as ds_crs:
                    crs_wkt = ds_crs.spatial_ref.attrs.get('crs_wkt', ds_crs.spatial_ref.attrs.get('spatial_ref'))
             except:
                crs_wkt = None
    else:
        # --- 4. Process and Stitch (If no Zarr found) ---
        
        # 4a. Load tropospheric delay products if correction is enabled
        tropo_delays = {}
        remove_tropo = config['processing'].get('remove_tropo', False)
        if remove_tropo:
            tropo_dir = config['download'].get('tropo_directory', 'data/insar/opera_tropo')
            print(f"  Loading tropospheric delay products from {tropo_dir}...")
            tropo_delays = load_tropo_products(tropo_dir, config['search']['polygon'])
            if not tropo_delays:
                print("  Warning: No tropo products loaded. Proceeding without tropo correction.")
                remove_tropo = False
        
        # 4b. Process each date
        stitched_disps = []
        stitched_cohs = []
        times = []
        
        print("  Processing frames per date (Parallel)...")
        
        def process_date_wrapper(d):
            files_day = date_groups[d]
            # Multi-burst stitching across the AOI needs ≥2 granules on the same date.
            # Restricted frame list (one or more Fxxxxx): allow single granule per date.
            if frames_ft is None and len(files_day) < 2:
                return None
            if frames_ft is not None and len(files_day) < 1:
                return None
            return stitch_frames_for_date(files_day, minx, maxx, miny, maxy, config)
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            future_to_date = {executor.submit(process_date_wrapper, d): d for d in sorted_dates}
            
            completed_count = 0
            for future in concurrent.futures.as_completed(future_to_date):
                d = future_to_date[future]
                try:
                    res = future.result()
                    if res is not None:
                        d_map, c_map = res
                        if d_map is not None:
                            stitched_disps.append(d_map)
                            stitched_cohs.append(c_map)
                            times.append(d)
                except Exception as e:
                    print(f"Error processing date {d}: {e}")
                
                completed_count += 1
                if completed_count % 10 == 0:
                     print(f"    Processed {completed_count}/{len(sorted_dates)} dates...")
                     
        # Sort results by time
        if times:
            sorted_indices = np.argsort(times)
            times = [times[i] for i in sorted_indices]
            stitched_disps = [stitched_disps[i] for i in sorted_indices]
            stitched_cohs = [stitched_cohs[i] for i in sorted_indices]
        
        # 4c. Apply tropospheric correction if enabled
        if remove_tropo and tropo_delays:
            print("  Applying tropospheric delay correction...")
            corrected_disps = []
            tropo_applied_count = 0
            for i, (d, disp) in enumerate(zip(times, stitched_disps)):
                if d in tropo_delays:
                    tropo_delay = tropo_delays[d]
                    disp_coords = {'x': disp.x, 'y': disp.y}
                    corrected = apply_tropo_correction(disp, tropo_delay, disp_coords)
                    corrected_disps.append(corrected)
                    tropo_applied_count += 1
                else:
                    corrected_disps.append(disp)
            stitched_disps = corrected_disps
            print(f"    Applied tropo correction to {tropo_applied_count}/{len(times)} dates.")
    
        if not stitched_disps:
            print("  No data processed.")
            return
    
        # 4d. Stack
        print("  Stacking...")
        aligned_disps = xr.align(*stitched_disps, join='outer')
        aligned_cohs = xr.align(*stitched_cohs, join='outer')
        
        ds_stack = xr.concat(aligned_disps, dim='time')
        ds_stack['time'] = pd.to_datetime(times)
        
        coh_stack = xr.concat(aligned_cohs, dim='time')
        coh_stack['time'] = pd.to_datetime(times)
        
        # --- Persistent Masking Removed from here (Doing it post-load) ---

        # 4e. Persist to Stable Zarr Store
        print(f"  Persisting stack to Zarr store: {stack_zarr_path}...")
        
        ds_merged = xr.Dataset({'displacement': ds_stack, 'coherence': coh_stack})
        
        # Preserve CRS info before Zarr
        try:
            with xr.open_dataset(valid_files[0]) as ds_crs:
                crs_wkt = ds_crs.spatial_ref.attrs.get('crs_wkt', ds_crs.spatial_ref.attrs.get('spatial_ref'))
        except:
            crs_wkt = None
        
        # Chunk for writing
        ds_merged = ds_merged.chunk({'time': 1, 'y': 1024, 'x': 1024})
        
        # Save to Zarr (overwrite if exists, though check above prevents this usually)
        ds_merged.to_zarr(stack_zarr_path, mode='w', compute=True, consolidated=True)
        
        # Reload from Zarr
        ds_reloaded = xr.open_zarr(stack_zarr_path, consolidated=True)
        ds_stack = ds_reloaded['displacement'].chunk({'time': -1, 'y': 128, 'x': 128})
        coh_stack = ds_reloaded['coherence'].chunk({'time': -1, 'y': 128, 'x': 128})
        
        # Restore CRS info as attribute on the stacks
        if crs_wkt:
            ds_stack.attrs['crs_wkt'] = crs_wkt
            coh_stack.attrs['crs_wkt'] = crs_wkt


    # --- 5. Seasonal & Velocity Analysis (with Parameter Caching) ---
    print("  Performing Robust Seasonal Analysis...")
    
    # Convert time to years (Always needed for solver or reconstruction)
    t_years = (ds_stack.time - ds_stack.time[0]).dt.days / 365.25

    # --- Data-Driven Seasonal Differential Metric (New) ---
    print("  Calculating Data-Driven Seasonal Differential...")
    # Group by year and calculate Peak-to-Peak (Max - Min)
    ds_years = ds_stack.groupby('time.year')
    yearly_diffs = ds_years.max(dim='time') - ds_years.min(dim='time')
    
    # Calculate Median Seasonal Differential across all years (robust to outliers)
    seasonal_diff_median = yearly_diffs.median(dim='year') * 1000 # Convert to mm
    
    # Propagate CRS
    if crs_wkt:
        seasonal_diff_median.attrs['crs_wkt'] = crs_wkt


    # --- Apply Persistent Masking (Post-Zarr) ---
    # We do this here so we can experiment with thresholds without reloading the stack.
    print("  Applying Persistent Masking (obs > 60%)...")
    mask_thresh = 0.6
    
    # Calculate stats on lazily loaded dask array
    valid_count = ds_stack.notnull().sum(dim='time')
    total_dates = len(ds_stack.time)
    valid_fraction = valid_count / total_dates
    
    persistent_mask = (valid_fraction > mask_thresh)
    
    # Compute mask hash to invalidate old params if threshold changes
    mask_version = f"v1_thresh{mask_thresh}"
    
    ds_stack = ds_stack.where(persistent_mask)
    coh_stack = coh_stack.where(persistent_mask)

    params_nc_path = data_out_dir / f"model_params_{path_id}.nc"
    
    # Check config for solver
    perform_solver = config['processing'].get('perform_seasonal_analysis', True)
    
    if perform_solver:
        if params_nc_path.exists():
            print(f"  Found existing model params at {params_nc_path}. Checking version...")
            try:
                ds_params = xr.open_dataset(params_nc_path)
                
                # Check Version/Hash
                saved_version = ds_params.attrs.get('mask_version', 'unknown')
                if saved_version != mask_version:
                     print(f"    Mask version mismatch (Saved: {saved_version}, Current: {mask_version}). Re-running solver.")
                     ds_params.close() # Close before delete
                     os.remove(params_nc_path)
                     params_disp = None
                else:
                    print("    Version match. Loading params...")
                    params_disp = ds_params['params_disp'].load()
                    params_coh = ds_params['params_coh'].load()
                    ds_params.close()
            except Exception as e:
                print(f"    Error loading existing params: {e}. Re-running solver.")
                if params_nc_path.exists():
                    os.remove(params_nc_path) 
                params_disp = None
        else:
            params_disp = None
    
        if params_disp is None:
            # Create dummy array for 'm' dimension (size 6)
            dummy_m = xr.DataArray(np.zeros(6), dims='params_in')
            
            # 5a. Analyze Displacement
            print("    Analyzing Displacement (Velocity + Annual + Semi-Annual)...")
            # Using apply_ufunc with Numba gufunc
            params_disp = xr.apply_ufunc(
                robust_harmonic_solver_numba,
                ds_stack,
                t_years,
                dummy_m,
                input_core_dims=[['time'], ['time'], ['params_in']],
                output_core_dims=[['params']],
                vectorize=False,
                dask='parallelized',
                output_dtypes=[np.float64],
                dask_gufunc_kwargs={'output_sizes': {'params': 6}}
            )
            
            # 5b. Analyze Coherence
            print("    Analyzing Coherence Seasonality...")
            params_coh = xr.apply_ufunc(
                robust_harmonic_solver_numba,
                coh_stack,
                t_years,
                dummy_m,
                input_core_dims=[['time'], ['time'], ['params_in']],
                output_core_dims=[['params']],
                vectorize=False,
                dask='parallelized',
                output_dtypes=[np.float64],
                dask_gufunc_kwargs={'output_sizes': {'params': 6}}
            )
            
            # Save Params for future fast runs
            print(f"  Saving model params to {params_nc_path}...")
            ds_params = xr.Dataset({
                'params_disp': params_disp,
                'params_coh': params_coh
            })
            ds_params.attrs['mask_version'] = mask_version
            ds_params = add_cf_crs_metadata(ds_params, crs_wkt)
            write_netcdf_atomic(ds_params, params_nc_path)
    else:
        print("  Skipping Robust Seasonal Solver (configured in processing options).")
        params_disp = None
        params_coh = None

    # Extract Components (From loaded or computed params)
    if params_disp is not None:
        # params: 0=vel, 1=const, 2=s1, 3=c1, 4=s2, 5=c2
        vel_disp = params_disp.isel(params=0) * 1000  # m/yr -> mm/yr
        amp_annual_disp = np.sqrt(params_disp.isel(params=2)**2 + params_disp.isel(params=3)**2) * 1000 # mm
        amp_semi_disp = np.sqrt(params_disp.isel(params=4)**2 + params_disp.isel(params=5)**2) * 1000  # mm
        
        amp_annual_coh = np.sqrt(params_coh.isel(params=2)**2 + params_coh.isel(params=3)**2)
        amp_semi_coh = np.sqrt(params_coh.isel(params=4)**2 + params_coh.isel(params=5)**2)
    else:
        # Create placeholders (NaN)
        zero_grid = ds_stack.isel(time=0).drop_vars('time') * np.nan
        vel_disp = zero_grid.copy()
        amp_annual_disp = zero_grid.copy()
        amp_semi_disp = zero_grid.copy()
        amp_annual_coh = zero_grid.copy()
        amp_semi_coh = zero_grid.copy()
        
    coh_mean = coh_stack.mean(dim='time') # This might be expensive if not cached? 
    # coh_stack is from Zarr, so mean() scans it. 
    # Is it worth caching coh_mean in params? 
    # Let's check if we saved it? No.
    # We can save it to params_nc as well or just recompute (it's fast compared to solver).

    
    # Propagate CRS to result arrays for plotting
    if crs_wkt:
        vel_disp.attrs['crs_wkt'] = crs_wkt
        coh_mean.attrs['crs_wkt'] = crs_wkt
        amp_annual_disp.attrs['crs_wkt'] = crs_wkt
        amp_semi_disp.attrs['crs_wkt'] = crs_wkt

    # 6. Global Bias Removal (Reference to High Coherence Area)
    print("  Referencing to median of high coherence pixels (Coh > 0.8)...")
    
    coh_vals = coh_mean.values
    vel_vals = vel_disp.values
    
    if np.all(np.isnan(coh_vals)):
        print("    Warning: All coherence values are NaN. Skipping referencing.")
    else:
        # Mask high coherence pixels
        high_coh_mask = (coh_vals > 0.8) & np.isfinite(vel_vals)
        
        # If not enough high coherence pixels, lower threshold
        if high_coh_mask.sum() < 1000:
             print("    Not enough pixels with Coh > 0.8. Trying > 0.5...")
             high_coh_mask = (coh_vals > 0.5) & np.isfinite(vel_vals)
        
        if high_coh_mask.sum() > 0:
            # Use Median for Robustness!
            ref_vel_median = np.nanmedian(vel_vals[high_coh_mask])
            ref_coh_mean = np.nanmean(coh_vals[high_coh_mask])
            
            print(f"    Reference Area: {high_coh_mask.sum()} pixels (Mean Coh={ref_coh_mean:.3f})")
            print(f"    Subtracting Ref Velocity: {ref_vel_median:.2f} mm/yr")
            
            vel_disp = vel_disp - ref_vel_median
        else:
            print("    Warning: No valid reference pixels found.")
    
    # 7. Save Outputs
    # Output directory created earlier
    
    # Save datasets
    print(f"  Saving NetCDF results to {data_out_dir}...")
    ds_results = xr.Dataset({
        'velocity': vel_disp,
        'amplitude_annual': amp_annual_disp,
        'amplitude_semiannual': amp_semi_disp,
        'seasonal_diff_median_mm': seasonal_diff_median, # New Metric
        'coherence_mean': coh_mean,
        'coherence_amp_annual': amp_annual_coh,
        'coherence_amp_semiannual': amp_semi_coh
    })

    ds_results = add_cf_crs_metadata(ds_results, crs_wkt)
    write_netcdf_atomic(ds_results, data_out_dir / f"seasonal_analysis_{path_id}.nc")
    
    # Cleanup Zarr (non-fatal)
    # Cleanup Zarr (moved to end of function)
    # try:
    #     if temp_zarr_path.exists():
    #         print(f"  Cleaning up {temp_zarr_path}...")
    #         subprocess.run(["rm", "-rf", str(temp_zarr_path)], check=False)
    # except:
    #     pass

    # --- Plotting Section ---
    print(f"  Generating plots under {fig_dir}...")
    # Import local makeMap
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '../../visualization'))
    try:
        from makeMap import mapImg, mapBackground
    except ImportError:
        print("    Warning: Could not import makeMap. Skipping basemap plotting.")
        mapImg = None

    # Get Plotting Config
    plot_conf = config.get('plotting', {})
    
    # Ranges
    vel_vmin = plot_conf.get('velocity', {}).get('vmin', -10)
    vel_vmax = plot_conf.get('velocity', {}).get('vmax', 10)
    coh_vmin = plot_conf.get('coherence', {}).get('vmin', 0.0)
    coh_vmax = plot_conf.get('coherence', {}).get('vmax', 1.0)
    
    bg_type = plot_conf.get('basemap', 'World_Shaded_Relief')
    padding_pct = plot_conf.get('padding', 0.1) # e.g. 0.1 for 10%
    
    # helper for bounds with padding (lat/lon)
    # The data is in correct CRS (WGS84 usually for plotting with makeMap?)
    # makeMap expects lons, lats vectors.
    
    def plot_with_basemap(da, title, out_name, vmin, vmax, cmap, unit, marker_points=None):
        if mapImg is None:
            # Fallback
            fig, ax = plt.subplots(figsize=(10, 8))
            da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, cbar_kwargs={'label': unit})
            ax.set_title(title)
            plt.savefig(out_name, dpi=150, bbox_inches='tight')
            plt.close()
            return

        # Prepare data for mapImg
        # da has coords x, y in EPSG...
        # We need to project to Lat/Lon for mapImg? 
        # mapImg takes lons, lats 1D arrays if it meshes them, or 2D?
        # Looking at makeMap.py: plot_data uses pcolormesh(lons, lats, img...).
        # If lons/lats are 1D, pcolormesh handles it.
        
        # Convert coords to WGS84
        # We need 2D grid of lat/lon
        X, Y = np.meshgrid(da.x, da.y)
        
        # Reproject to WGS84
        # Get CRS from attrs (set after Zarr reload) or spatial_ref
        if 'crs_wkt' in da.attrs:
            crs_wkt_plot = da.attrs['crs_wkt']
        elif hasattr(da, 'spatial_ref'):
            crs_wkt_plot = da.spatial_ref.attrs.get('crs_wkt', da.spatial_ref.attrs.get('spatial_ref'))
        else:
            # Fallback: try to get from original files
            try:
                with xr.open_dataset(valid_files[0]) as ds_crs_plot:
                    crs_wkt_plot = ds_crs_plot.spatial_ref.attrs.get('crs_wkt', ds_crs_plot.spatial_ref.attrs.get('spatial_ref'))
            except:
                print(f"      Warning: Could not determine CRS for plotting. Using simple plot.")
                fig, ax = plt.subplots(figsize=(10, 8))
                da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, cbar_kwargs={'label': unit})
                ax.set_title(title)
                plt.savefig(str(out_name).replace('.png', '_simple.png'), dpi=150, bbox_inches='tight')
                plt.close()
                return
        

        
        print(f"      Plotting CRS WKT: {crs_wkt_plot[:50]}...")
        proj_in = pyproj.Proj(crs_wkt_plot) # e.g. UTM
        proj_out = pyproj.Proj('EPSG:4326')
        
        transformer = pyproj.Transformer.from_proj(proj_in, proj_out, always_xy=True)
        lons, lats = transformer.transform(X, Y)
        
        print(f"      Coords range: Lon [{np.nanmin(lons):.4f}, {np.nanmax(lons):.4f}], Lat [{np.nanmin(lats):.4f}, {np.nanmax(lats):.4f}]")
        print(f"      Data range: [{np.nanmin(da.values):.4f}, {np.nanmax(da.values):.4f}]")

        
        # Padding calculation (degrees?)
        # width = lons.max() - lons.min()
        # pad_deg = width * padding_pct
        # mapImg takes padding argument, but implementation treats it as degrees added to extent.
        # We'll estimate degrees padding.
        lon_span = np.nanmax(lons) - np.nanmin(lons)
        pad_val = lon_span * padding_pct
        
        # Use mapImg
        # Note: mapImg creates its own figure/ax.
        try:
             # mapImg(img, lons, lats, vmin, vmax, padding=0, ...)
             # It saves to file? No, it calls plt.show(). We need to modify it or capture it.
             # makeMap.py shows plt.show() at end. We can't easily save unless we monkeypatch or rewrite.
             # Actually mapImg returns None.
             # But we can grab current figure?
             
             # Better approach: Use mapBackground to get ax, then plot_data manually, then save.
             # mapBackground(minlon, maxlon, minlat, maxlat, ...)
             
             # --- Calculate Extent from VALID pixels only ---
             # The da.values array might contain NaNs (masked areas)
             # We want to zoom into the valid data, not the full frame bbox
             valid_mask = np.isfinite(da.values)
             
             if valid_mask.sum() > 0:
                 valid_lons = lons[valid_mask]
                 valid_lats = lats[valid_mask]
                 
                 minlon, maxlon = np.nanmin(valid_lons), np.nanmax(valid_lons)
                 minlat, maxlat = np.nanmin(valid_lats), np.nanmax(valid_lats)
             else:
                 # Fallback if everything is NaN?
                 minlon, maxlon = np.nanmin(lons), np.nanmax(lons)
                 minlat, maxlat = np.nanmin(lats), np.nanmax(lats)
                 
             print(f"      Valid Data Extent: Lon [{minlon:.4f}, {maxlon:.4f}], Lat [{minlat:.4f}, {maxlat:.4f}]")
             
             # Calculate Aspect Ratio for Figure Size
             # Re-calculate span/pad based on valid extent
             lon_span = maxlon - minlon
             lat_span = maxlat - minlat
             pad_val = max(lon_span, lat_span) * padding_pct # Use max dimension for consistent relative padding
             
             lon_range_pad = lon_span + 2*pad_val
             lat_range_pad = lat_span + 2*pad_val
             
             # Target ~10 inches for largest dimension
             if lon_range_pad > lat_range_pad:
                 scale = 10 / lon_range_pad
                 figsize = (10, lat_range_pad * scale)
             else:
                 scale = 10 / lat_range_pad
                 figsize = (lon_range_pad * scale, 10)
             
             # Enforce min size
             figsize = (max(figsize[0], 6), max(figsize[1], 6))
             
             # Create Map
             fig = plt.figure(figsize=figsize)
             # mapBackground returns ax, fig, map_crs
             # mapBackground(minlon, maxlon, minlat, maxlat, zoomLevel=6, title='map', bg='World_Shaded_Relief',pad=0, ...)
             # We let mapImg logic happen manually here for control.
             
             # Actually mapImg calls plot_data. Let's use mapImg but handle the save.
             # We need to prevent plt.show().
             # Quick dirty fix: set interactive mode off?
             plt.ioff()
             
             # mapImg uses plt.subplots inside. We can't control filename easily.
             # Let's import plot_data, mapBackground from makeMap and compose.
             from makeMap import plot_data, add_colorbar, configure_gridlines, scale_bar
             import cartopy.crs as ccrs
             import cartopy.io.img_tiles as cimgt
             
             # Setup tiles
             url = f'https://server.arcgisonline.com/ArcGIS/rest/services/{bg_type}/MapServer/tile/{{z}}/{{y}}/{{x}}.jpg'
             image_tiles = cimgt.GoogleTiles(url=url)
             
             ax = plt.axes(projection=image_tiles.crs)
             
             # Set extent
             # Padding
             ext = [minlon-pad_val, maxlon+pad_val, minlat-pad_val, maxlat+pad_val]
             ax.set_extent(ext, crs=ccrs.PlateCarree())
             
             # Add background (Higher zoom for better quality)
             ax.add_image(image_tiles, 10) 
             
             # Gridlines
             configure_gridlines(ax, minlon, maxlon, minlat, maxlat, pad_val)
             
             # Plot Data
             handle = plot_data(ax, lons, lats, da.values, vmin, vmax, contour=False, cm=cmap)
             
             # Colorbar
             add_colorbar(fig, handle, unit)
             
             # Scalebar (Dynamic location: Bottom Right)
             # x, y in axes fraction
             scale_bar(ax, (0.75, 0.05), 10) 
             
             # Overlay Time Series Points
             if marker_points:
                 for i, (lon_p, lat_p) in enumerate(marker_points):
                     ax.plot(lon_p, lat_p, marker='*', color='black', markersize=15, 
                             transform=ccrs.PlateCarree(), zorder=100, markeredgecolor='white', markeredgewidth=1)
                     # Optional: Add label
                     # ax.text(lon_p, lat_p, str(i), transform=ccrs.PlateCarree(), fontsize=12, color='black', fontweight='bold', zorder=101)
                     
             ax.set_title(title)
             
             # TIGHT LAYOUT is crucial for removing whitespace
             plt.tight_layout()
             plt.savefig(out_name, dpi=150, bbox_inches='tight', pad_inches=0.1)
             plt.close(fig)
             
        except Exception as e:
            print(f"      Error plotting basemap: {e}. Falling back to simple plot.")
            fig, ax = plt.subplots(figsize=(10, 8))
            da.plot(ax=ax, cmap=cmap, vmin=vmin, vmax=vmax, cbar_kwargs={'label': unit})
            ax.set_title(title)
            plt.savefig(str(out_name).replace('.png', '_simple.png'), dpi=150, bbox_inches='tight')
            plt.close()

    # 1. Plots
    print("    Plotting Velocity...")
    # Get Time Series Points for overlay
    ts_points = plot_conf.get('points', [])
    
    if vel_disp.notnull().any():
        plot_with_basemap(vel_disp, f"Velocity ({path_id})", fig_dir / f"velocity_map_{path_id}.png",
                          vel_vmin, vel_vmax, 'RdBu_r', 'mm/yr', marker_points=ts_points)
    else:
        print("    Skipping Velocity Plot (No valid data or Model Skipped).")
                      
    print("    Plotting Coherence...")
    plot_with_basemap(coh_mean, f"Avg Coherence ({path_id})", fig_dir / f"coherence_mean_{path_id}.png",
                      coh_vmin, coh_vmax, 'gray', 'Coherence', marker_points=ts_points) # Also nice to see on coherence
                      
    print("    Plotting Displacement Amplitude (Annual)...")
    try:
        # Auto-scale or use reasonable defaults (0-10mm)
        plot_with_basemap(amp_annual_disp, f"Annual Disp Amp ({path_id})", fig_dir / f"amp_annual_disp_{path_id}.png",
                          0, 10, 'magma', 'Amplitude (mm)', marker_points=ts_points)
    except Exception as e:
        print(f"    Error plotting disp amp: {e}")

    print("    Plotting Coherence Amplitude (Annual)...")
    try:
        # Reasonable defaults (0-0.2)
        plot_with_basemap(amp_annual_coh, f"Annual Coh Amp ({path_id})", fig_dir / f"amp_annual_coh_{path_id}.png",
                          0, 0.2, 'viridis', 'Amplitude (Coh)')
    except Exception as e:
        print(f"    Error plotting coh amp: {e}")

    # Plot New Metric
    print("    Plotting Median Seasonal Differential...")
    try:
        plot_with_basemap(seasonal_diff_median, f"Median Seasonal Diff ({path_id})", fig_dir / f"seasonal_diff_median_{path_id}.png",
                          0, 50, 'magma', 'Diff (mm)', marker_points=ts_points)
    except Exception as e:
        print(f"    Error plotting seasonal diff: {e}")

                      
    # 2. Time Series Extraction
    points = plot_conf.get('points', [])
    if points:
        print(f"    Extracting time series for {len(points)} points...")
        
        # Prepare Coords for lookup
        # ds_stack has time, y, x
        # Need to project query points (lon, lat) to (x, y)
        # Use crs_wkt that was preserved earlier
        crs_wkt_ts = crs_wkt if crs_wkt else None
        if not crs_wkt_ts:
            print("      Warning: No CRS available for time series extraction. Skipping.")
        else:
            proj_data = pyproj.Proj(crs_wkt_ts)
            # Assuming input points are WGS84
            proj_ll = pyproj.Proj('EPSG:4326')
            transformer_ts = pyproj.Transformer.from_proj(proj_ll, proj_data, always_xy=True)
            
            ts_dir_fig = fig_dir / "time_series"
            ts_dir_csv = data_out_dir / "time_series"
            ts_dir_fig.mkdir(parents=True, exist_ok=True)
            ts_dir_csv.mkdir(parents=True, exist_ok=True)
            
            for idx, pt in enumerate(points):
                lon_p, lat_p = pt
                # Project to data coords
                x_p, y_p = transformer_ts.transform(lon_p, lat_p)
                
                # Need to lookup parameters from full params results
                # params_disp IS NOT currently passed to this function scope fully or easily?
                # Actually we can reload them or use the variables 'params_disp' which is in scope above
                
                try:
                    # Select displacement time series
                    disp_ts = ds_stack.sel(x=x_p, y=y_p, method='nearest')
                    
                    # Check valid
                    if np.isnan(disp_ts.values).all():
                        print(f"      Point {idx} ({lon_p}, {lat_p}) is NaN.")
                        continue
                    
                    # Model Parameters logic
                    model_vals = None
                    rate_mm_yr = 0.0
                    
                    if params_disp is not None:
                        # Get Model Params for this pixel
                        # params_disp has dims (y, x, params) or similar depending on chunking
                        # It was computed on the full grid.
                        # We need to extract it at the same x_p, y_p
                        point_params = params_disp.sel(x=x_p, y=y_p, method='nearest').values
                        
                        # Unpack Params (m/yr, m, m, m, m, m)
                        vel = point_params[0]
                        const = point_params[1]
                        s1, c1 = point_params[2], point_params[3]
                        s2, c2 = point_params[4], point_params[5]
                        
                        # Time vector
                        dates = pd.to_datetime(disp_ts.time.values)
                        t_yrs = (dates - dates[0]).days / 365.25
                        
                        # Construct Model
                        model_vals = (vel * t_yrs + const + 
                                      s1 * np.sin(2 * np.pi * t_yrs) + c1 * np.cos(2 * np.pi * t_yrs) +
                                      s2 * np.sin(4 * np.pi * t_yrs) + c2 * np.cos(4 * np.pi * t_yrs))
                         
                         # Long Term Rate
                        rate_mm_yr = vel * 1000
                    else:
                        dates = pd.to_datetime(disp_ts.time.values)

                    # --- Statistics ---
                    # 2. Seasonal Differential Analysis (Data-Driven)

                    
                    # 2. Seasonal Differential Analysis (Data-Driven)
                    # Use the raw time series directly, same logic as map
                    df_ts = pd.DataFrame({'date': dates, 'disp': disp_ts.values * 1000, 'year': dates.year})
                    # Use 75th percentile - 25th percentile? Or Max - Min?
                    # User asked for "difference between year high and year low"
                    yearly_diff = df_ts.groupby('year')['disp'].agg(lambda x: x.max() - x.min())
                    
                    # Filter out years with too few points? (e.g. valid points < 5)
                    # For now assume robust
                    
                    avg_seas_diff = yearly_diff.median() # Use median as baseline metric
                    max_seas_diff = yearly_diff.max()
                    min_seas_diff = yearly_diff.min()
                    
                    max_year = yearly_diff.idxmax()
                    min_year = yearly_diff.idxmin()
                    
                    # --- Plotting ---
                    fig, ax = plt.subplots(figsize=(12, 6))
                    
                    # Plot Raw Data
                    ax.plot(dates, disp_ts.values * 1000, 'o', color='black', markersize=3, alpha=0.6, label='Raw Data')
                    
                    # Plot Model (Optional - can toggle off or make dashed)
                    # Plot Model (Optional - can toggle off or make dashed)
                    if config['processing'].get('plot_model_fit', True) and model_vals is not None:
                         ax.plot(dates, model_vals * 1000, '--', color='red', linewidth=1.5, alpha=0.8, label='Robust Fit')
                    
                    ax.set_ylabel('Displacement (mm)')
                    ax.set_title(f"Time Series Point {idx}: {lon_p:.4f}, {lat_p:.4f}")
                    ax.grid(True, alpha=0.3)
                    
                    # Info Panel
                    # Info Panel
                    rate_str = f"{rate_mm_yr:.2f} mm/yr" if params_disp is not None else "N/A (Model Skipped)"
                    
                    info_text = (
                        f"Long Term Rate: {rate_str}\n"
                        f"Median Seas Diff: {avg_seas_diff:.2f} mm\n"
                        f"Max Seas Diff: {max_seas_diff:.2f} mm ({max_year})\n"
                        f"Min Seas Diff: {min_seas_diff:.2f} mm ({min_year})"
                    )
                    
                    # Place text box in upper left
                    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
                            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                    
                    # Mark Max/Min Years on timeline?
                    # Maybe vertical spans highlighting those years?
                    # Highlight Max Year
                    ax.axvspan(pd.Timestamp(f"{max_year}-01-01"), pd.Timestamp(f"{max_year}-12-31"), color='red', alpha=0.1, label=f'Max Seas ({max_year})')
                    # Highlight Min Year
                    ax.axvspan(pd.Timestamp(f"{min_year}-01-01"), pd.Timestamp(f"{min_year}-12-31"), color='blue', alpha=0.1, label=f'Min Seas ({min_year})')
                    
                    ax.legend(loc='lower left')
                    
                    plt.tight_layout()
                    plt.savefig(ts_dir_fig / f"ts_point_{idx}.png", dpi=150)
                    plt.close()
                    
                    # Save CSV
                    df_ts = pd.DataFrame({'date': pd.to_datetime(disp_ts.time.values), 'displacement_mm': disp_ts.values * 1000})
                    df_ts.to_csv(ts_dir_csv / f"ts_point_{idx}.csv", index=False)
                    
                except Exception as e:
                    print(f"      Error extracting point {pt}: {e}")

    print(f"  Analysis complete.")
    
    # Cleanup Zarr - DISABLED to allow re-use
    # try:
    #     if stack_zarr_path.exists():
    #         print(f"  Cleaning up {stack_zarr_path}...")
    #         subprocess.run(["rm", "-rf", str(stack_zarr_path)], check=False)
    # except:
    #     pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config_disp.yaml', help='Path to config file')
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print(f"Error: Config file '{args.config}' not found.")
        return

    config = load_config(args.config)
    
    data_dir = resolve_under_base(config["download"]["output_directory"])
    output_dir = config["processing"]["output_dir"]
    
    for p_dir in glob.glob(os.path.join(str(data_dir), "*")):
        if os.path.isdir(p_dir):
            files = glob.glob(os.path.join(p_dir, '*.nc'))
            if files:
                process_path(os.path.basename(p_dir), files, config, output_dir)

if __name__ == '__main__':
    main()
