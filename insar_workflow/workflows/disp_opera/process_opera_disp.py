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

# Set up plotting style
plt.style.use('seaborn-v0_8-whitegrid')

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_filename_dates(filepath):
    """Parse reference and secondary dates from OPERA filenames."""
    # Assuming format: ..._RefDate_SecDate_...
    # e.g., OPERA_L3_DISP-S1_IW_F16941_VV_20191225T014950Z_20200417T015031Z_v1.0_20250620T025406Z.nc
    fname = os.path.basename(filepath)
    parts = fname.split('_')
    # Find the parts that look like dates (YYYYMMDDTHHMMSSZ)
    dates = [p for p in parts if len(p) == 16 and 'T' in p and 'Z' in p]
    if len(dates) >= 2:
        return dates[0], dates[1]
    return None, None

    frames = {}
    return frames

def transform_polygon(polygon_wkt, target_crs_wkt):
    poly = shapely.wkt.loads(polygon_wkt)
    src_crs = pyproj.CRS("EPSG:4326")
    tgt_crs = pyproj.CRS(target_crs_wkt)
    project = pyproj.Transformer.from_crs(src_crs, tgt_crs, always_xy=True).transform
    return transform(project, poly)

def process_path(path_id, files, config, output_dir):
    print(f"\nProcessing Path: {path_id} ({len(files)} files)")
    
    # 1. Parse Metadata
    data_list = []
    print("  Validating files...")
    for f in files:
        # Check if file is valid HDF5/NetCDF
        try:
            with xr.open_dataset(f) as temp_ds:
                pass
        except Exception as e:
            print(f"  Skipping corrupted file {os.path.basename(f)}: {e}")
            continue

        ref_str, sec_str = parse_filename_dates(f)
        if not ref_str:
             continue
        
        ref_dt = datetime.strptime(ref_str, "%Y%m%dT%H%M%SZ")
        sec_dt = datetime.strptime(sec_str, "%Y%m%dT%H%M%SZ")
        
        data_list.append({
            'file': f,
            'reference_date': ref_dt, # Keep original datetime for precision if needed? No, use normalized for grouping
            'secondary_date': sec_dt,
            'reference_day': ref_dt.date(),
            'secondary_day': sec_dt.date(),
            'reference_str': ref_str,
            'secondary_str': sec_str
        })
    
    if not data_list:
        print("  No valid files found for this frame.")
        return
    
    df = pd.DataFrame(data_list)
    
    # Filter by user-defined start/end time from processing config
    proc_start = config['processing'].get('start_time')
    proc_end = config['processing'].get('end_time')
    
    if proc_start:
        s_dt = pd.to_datetime(proc_start).date()
        # df = df[df['reference_day'] >= s_dt] # Don't filter reference date, it can be earlier
        df = df[df['secondary_day'] >= s_dt]
    
    if proc_end:
        e_dt = pd.to_datetime(proc_end).date()
        # df = df[df['reference_day'] <= e_dt]
        df = df[df['secondary_day'] <= e_dt]
        
    if df.empty:
        print(f"  No files found within processing window {proc_start} to {proc_end}")
        return

    # Determine flight direction (heuristic based on UTC time)
    # S1 Ascending over CA is ~01:00-02:00 UTC. Descending is ~13:00-14:00 UTC.
    sample_hour = df.iloc[0]['reference_date'].hour
    if 0 <= sample_hour <= 4:
        flight_dir = "asc"
    elif 12 <= sample_hour <= 16:
        flight_dir = "desc"
    else:
        flight_dir = "unk"
        
    path_str = f"{flight_dir}_{path_id}"
    
    # Create output directory with date range
    # Format: output_dir / YYYYMMDD_YYYYMMDD / path_str
    # If no start/end provided, use min/max of data?
    # User requested directory structure based on config dates if available?
    # "put the start/stop dates for the parent directories"
    
    if proc_start and proc_end:
        date_range_str = f"{proc_start.replace('-','')}01_{proc_end.replace('-','')}01" # Assuming simple YYYY-MM provided?
        # User example: 20200101_20220101. Config is "2017-01-01".
        # Let's clean the separators.
        d1 = pd.to_datetime(proc_start).strftime('%Y%m%d')
        d2 = pd.to_datetime(proc_end).strftime('%Y%m%d')
        date_folder = f"{d1}_{d2}"
    else:
        date_folder = "full_range"
        
    path_out_dir = Path(output_dir) / date_folder / path_str
    path_out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Output directory: {path_out_dir}")
    # User requested 'reference_date: first'
    # Find global min date in this frame's data
    min_date = min(df['reference_date'].min(), df['secondary_date'].min())
    print(f"  Earliest date found: {min_date}")
    
    # Check for disjoint headers
    # Load data for the largest consistent block or all if we assume consistency
    
    # Sort by secondary day
    df = df.sort_values('secondary_day')

    # 3. Load and Stitch Data Stacks
    # Group files by reference date (DAY) to identify "burst blocks"
    groups = df.groupby('reference_day')
    ref_dates = sorted(list(groups.groups.keys()))
    print(f" found {len(ref_dates)} reference blocks: {ref_dates}")
    
    # Get Target Projection bounds from first file
    polygon = config['search']['polygon']
    with xr.open_dataset(files[0]) as ds:
         crs_wkt = ds['spatial_ref'].attrs['crs_wkt']
         # Transform polygon to this CRS
         # Check if polygon is WGS84 (implied by config format)
         projected_polygon = transform_polygon(polygon, crs_wkt)
         minx, miny, maxx, maxy = projected_polygon.bounds
         # Standard indices for S1/OPERA projected coords
         # X increases, Y decreases (North Up)
    
    print(f"  Cropping to projected bounds: {minx:.1f}, {miny:.1f}, {maxx:.1f}, {maxy:.1f}")

    # Helper function to load a list of files into a DataArray
    def load_block(block_files):
        b_stack_list = []
        b_dates = []
        for idx, row in block_files.iterrows():
            try:
                with xr.open_dataset(row['file']) as ds:
                    # .. existing crop/mask logic ..
                    # Copied logic for brevity/consistency
                    minx, miny, maxx, maxy = bounds # calculated below
                    disp_slice = ds['displacement'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                    coh_slice = ds['temporal_coherence'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                    mask_slice = ds['recommended_mask'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                    
                    disp_slice = disp_slice.where(mask_slice == 1)
                    coh_slice = coh_slice.where(mask_slice == 1)
                    
                    if disp_slice.size > 0:
                        b_stack_list.append(disp_slice.load())
                        b_dates.append(row['secondary_date'])
            except Exception as e:
                print(f"Error loading {row['file']}: {e}")
        
        if not b_stack_list:
            return None, None
            
        da = xr.concat(b_stack_list, dim='time')
        da = da.assign_coords(time=b_dates)
        return da.sortby('time')

    # Re-calc bounds (moved up)
    wkt_poly = config['search']['polygon']
    shapely_poly = shapely.wkt.loads(wkt_poly)
    
    # Reproject (simplified for brevity, assume logic from before works or is repeated)
    # ... We need the `bounds` variable set correctly before loading ...
    # We'll assume the CRS logic stays roughly same but we need it before the loop.
    # Get CRS from first available file
    with xr.open_dataset(df.iloc[0]['file']) as ds0:
         crs_wkt = ds0.spatial_ref.attrs['crs_wkt']
         try:
             target_crs = pyproj.CRS.from_wkt(crs_wkt)
         except:
             target_crs = pyproj.CRS.from_epsg(32611)
    
    src_crs = pyproj.CRS.from_epsg(4326)
    project = pyproj.Transformer.from_crs(src_crs, target_crs, always_xy=True).transform
    poly_proj = transform(project, shapely_poly)
    # bounds used in loading
    bounds = poly_proj.bounds # minx, miny, maxx, maxy 
    minx, miny, maxx, maxy = bounds
    print(f"  Cropping to projected bounds: {minx:.1f}, {miny:.1f}, {maxx:.1f}, {maxy:.1f}")

    # Check if stitched products already exist
    # Updated output path
    disp_nc_path = path_out_dir / f"stitched_displacement_{path_id}.nc"
    coh_nc_path = path_out_dir / f"stitched_coherence_{path_id}.nc"
    
    ds_stack_rel = None
    ds_coh_stack = None
    
    if disp_nc_path.exists() and coh_nc_path.exists():
        print(f"  Loading existing products from {disp_nc_path.parent}...")
        try:
            ds_stack_rel_in = xr.open_dataset(disp_nc_path)
            # Handle potential Dataset wrapper
            if isinstance(ds_stack_rel_in, xr.Dataset):
                # Try to find 'displacement' or take first var
                 v_name = 'displacement' if 'displacement' in ds_stack_rel_in else list(ds_stack_rel_in.data_vars)[0]
                 ds_stack_rel = ds_stack_rel_in[v_name]
            else:
                 ds_stack_rel = ds_stack_rel_in
                 
            ds_coh_stack_in = xr.open_dataset(coh_nc_path)
            if isinstance(ds_coh_stack_in, xr.Dataset):
                 v_name = 'temporal_coherence' if 'temporal_coherence' in ds_coh_stack_in else list(ds_coh_stack_in.data_vars)[0]
                 ds_coh_stack = ds_coh_stack_in[v_name]
            else:
                 ds_coh_stack = ds_coh_stack_in
                 
            print("  Loaded successfully.")
        except Exception as e:
            print(f"  Error loading existing files: {e}. Re-processing.")
            ds_stack_rel = None
            ds_coh_stack = None

    if ds_stack_rel is None:
        # Helper: Spatial Stitching with Bias correction
        def spatial_stitch(da_list, filenames):
            if not da_list:
                return None
            if len(da_list) == 1:
                return da_list[0]
            
            # Sort pairs by latitude
            paired = list(zip(da_list, filenames))
            paired.sort(key=lambda x: x[0].y.max().item(), reverse=True)
            
            da_sorted = [p[0] for p in paired]
            files_sorted = [os.path.basename(p[1]) for p in paired]
            
            merged = da_sorted[0]
            print(f"      Stitching {len(da_sorted)} frames: {[f[:15]+'..' for f in files_sorted]}")
            
            for i in range(1, len(da_sorted)):
                next_da = da_sorted[i]
                fid = files_sorted[i]
                
                # Find overlap
                x_ov = np.intersect1d(merged.x, next_da.x)
                y_ov = np.intersect1d(merged.y, next_da.y)
                
                if len(x_ov) > 0 and len(y_ov) > 0:
                    try:
                        m_cut = merged.sel(x=x_ov, y=y_ov)
                        n_cut = next_da.sel(x=x_ov, y=y_ov)
                        
                        # Only use valid pixels in both
                        valid_mask = m_cut.notnull() & n_cut.notnull()
                        
                        if valid_mask.sum() > 1000: # Need enough points for plane fit
                            diff = m_cut - n_cut
                            
                            # Prepare data for plane fit
                            X_ov, Y_ov = np.meshgrid(x_ov, y_ov) 
                            
                            # Flatten
                            d_flat = diff.values.flatten()
                            x_flat = X_ov.flatten()
                            y_flat = Y_ov.flatten()
                            mask_flat = valid_mask.values.flatten()
                            
                            d_sub = d_flat[mask_flat]
                            x_sub = x_flat[mask_flat]
                            y_sub = y_flat[mask_flat]
                            
                            # Center coordinates for numerical stability
                            x_mean = x_sub.mean()
                            y_mean = y_sub.mean()
                            dx = x_sub - x_mean
                            dy = y_sub - y_mean
                            
                            # Design matrix: z = ax + by + c
                            A = np.c_[dx, dy, np.ones_like(dx)]
                            
                            C, resid, rank, s = np.linalg.lstsq(A, d_sub, rcond=None)
                            a, b, c_off = C
                            
                            print(f"      Correcting {fid} with Centered Plane: z = {a:.2e}*(x-xc) + {b:.2e}*(y-yc) + {c_off:.2e}")
                            
                            # Apply correction
                            X_next, Y_next = np.meshgrid(next_da.x, next_da.y)
                            correction = a * (X_next - x_mean) + b * (Y_next - y_mean) + c_off
                            
                            if np.abs(c_off) < 100:
                                next_da = next_da + correction
                            else:
                                print(f"      WARNING: Correction too large ({c_off:.2f}). Skipping.")
                            
                        else:
                             print(f"      No valid overlapping pixels for {fid}")

                    except Exception as e:
                        print(f"      Bias calc failed: {e}")
                
                # Average Merge (Smooths seams)
                # Align to union of grids
                m_a, n_a = xr.align(merged, next_da, join='outer')
                
                # Numerator: Sum valid values
                numerator = m_a.fillna(0) + n_a.fillna(0)
                
                # Denominator: Count valid values
                den = m_a.notnull().astype(int) + n_a.notnull().astype(int)
                
                # Result
                merged = numerator / den.where(den > 0)
            
            return merged

        # Process blocks
        stitched_disp = None
        all_coh = [] # Just collect all coherences
        
        # We iterate through sorted reference dates
        # First block establishes the baseline.
        # Subsequent blocks are shifted to match the growing stitched stack.
        
        for i, ref_d in enumerate(ref_dates):
            # Group by Secondary Date within this Reference Block (Using DAY)
            # groups was created with reference_day, so ref_d is already a date object
            ref_block_df = groups.get_group(ref_d).sort_values('secondary_day')
            sec_groups = ref_block_df.groupby('secondary_day')
            
            print(f"  Processing block {i+1}/{len(ref_dates)}: Ref {ref_d} with {len(sec_groups)} timesteps")
            
            block_da_list = []
            block_coh_list = []
            block_dates = []
        
            for sec_d, sec_files in sec_groups:
                # Spatial Merge for this timestep (sec_d is a date object)
                timestep_da_list = []
                timestep_coh_list = []
                timestep_filenames = []
                
                for idx, row in sec_files.iterrows():
                    try:
                         with xr.open_dataset(row['file']) as ds:
                            d_sl = ds['displacement'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                            c_sl = ds['temporal_coherence'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                            m_sl = ds['recommended_mask'].sel(x=slice(minx, maxx), y=slice(maxy, miny))
                            
                            d_sl = d_sl.where(m_sl == 1)
                            c_sl = c_sl.where(m_sl == 1)
                            
                            if d_sl.notnull().sum() > 0:
                                timestep_da_list.append(d_sl.load())
                                timestep_coh_list.append(c_sl.load())
                                timestep_filenames.append(row['file'])
                    except Exception as e:
                        pass
                
                if not timestep_da_list:
                    continue
        
                # Merge frames spatially
                try:
                    # Use robust spatial stitching
                    merged_disp = spatial_stitch(timestep_da_list, timestep_filenames)
                    
                    # Mosaic coherence sorted by Y
                    paired_c = list(zip(timestep_coh_list, timestep_filenames))
                    paired_c.sort(key=lambda x: x[0].y.max().item(), reverse=True)
                    
                    # For coherence, we can also avg or use max. 
                    # Let's use avg logic manually or combine_first loop
                    # m_coh_aligned, _ = xr.align(paired_c[0][0], paired_c[0][0], join='outer') # init valid grid
                    
                    # Simple combine_first loop for coherence (less critical for seam)
                    merged_coh = paired_c[0][0]
                    for c_next, _ in paired_c[1:]:
                         merged_coh = merged_coh.combine_first(c_next)
                    
                    block_da_list.append(merged_disp)
                    block_coh_list.append(merged_coh)
                    block_dates.append(pd.to_datetime(sec_d))
                    
                except Exception as e:
                    print(f"    Error merging frames for {sec_d}: {e}")
                    import traceback
                    traceback.print_exc()
        
            if not block_da_list:
                continue
                
            # Concat along time for this block
            block_da = xr.concat(block_da_list, dim='time').assign_coords(time=block_dates).sortby('time')
            all_coh.extend(block_coh_list) # Keep list of merged 2D arrays
            
            if stitched_disp is None:
                # First block is the anchor
                stitched_disp = block_da
            else:
                # Stitching: Find offset
                try:
                    # Look for nearest date within small tolerance
                    ref_dt_lookup = pd.to_datetime(ref_d)
                    offset_map = stitched_disp.sel(time=ref_dt_lookup, method='nearest', tolerance=np.timedelta64(12, 'D'))
                    # Shift current block
                    shifted_block = block_da + offset_map
                    
                    # Merge
                    stitched_disp = xr.concat([stitched_disp, shifted_block], dim='time').sortby('time')
                    
                    # Handle duplicates (averaging)
                    stitched_disp = stitched_disp.groupby('time').mean()
                    
                except KeyError:
                    print(f"    Warning: Could not stitch block {ref_d}. No overlap found in existing series.")
                    stitched_disp = xr.concat([stitched_disp, block_da], dim='time').sortby('time')
        
        if stitched_disp is None:
            print("No valid data processed.")
            return
    
        ds_stack_rel = stitched_disp
        
        # Center to 0 at start? 
        # NO: This causes masking issues if the first time slice has partial coverage (NaNs). 
        # We leave the stack as is for polyfit (slope is invariant to offset).
        # ds_stack_rel = ds_stack_rel - ds_stack_rel.isel(time=0)
        
        
        # Save the stitched stack to NetCDF
        stack_output_path = path_out_dir / f"stitched_displacement_{path_id}.nc" # Keep filename simple or include dates?
        # User didn't specify filename change, just dir.
        print(f"  Saving stitched stack to {stack_output_path}...")
        ds_stack_rel.to_netcdf(stack_output_path)
        
        # Process Coherence Stack
        print("  Concatenating coherence stack...")
        ds_coh_stack = xr.concat(all_coh, dim='time')
        coh_nc_path = path_out_dir / f"stitched_coherence_{path_id}.nc"
        print(f"  Saving stitched coherence to {coh_nc_path}...")
        ds_coh_stack.to_netcdf(coh_nc_path)
        
        # Save the stitched stack to NetCDF
        # Already done in loop/load block
        pass
        
    # 4. Compute Velocity (Slope of linear fit)
    print("  Computing Average Velocity...")
    # Time in years
    time_years = (ds_stack_rel.time - ds_stack_rel.time[0]).astype(float) / 1e9 / 3600 / 24 / 365.25
    
    # Polyfit: fit deg 1
    # xarray polyfit
    # Polyfit: fit deg 1
    # xarray polyfit returns a Dataset. The coefficients variable is named "{var}_polyfit_coefficients"
    poly = ds_stack_rel.polyfit(dim='time', deg=1)
    
    # Identify the coefficients variable
    if 'displacement_polyfit_coefficients' in poly:
        coeffs = poly['displacement_polyfit_coefficients']
    elif 'polyfit_coefficients' in poly:
        coeffs = poly['polyfit_coefficients']
    else:
        # Fallback: take the first data variable
        var_name = list(poly.data_vars)[0]
        coeffs = poly[var_name]
        
    velocity_map = coeffs.sel(degree=1) * 1e9 * 3600 * 24 * 365.25 # Convert nsec^-1 to year^-1
    
    # 5. Compute Average Coherence
    print("  Computing Average Coherence...")
    # 5. Compute Average Coherence
    print("  Computing Average Coherence...")
    # Handle Dataset return from concat/open_dataset
    if isinstance(ds_coh_stack, xr.Dataset):
         # Extract var
         if 'temporal_coherence' in ds_coh_stack:
             ds_coh_stack = ds_coh_stack['temporal_coherence']
         else:
             ds_coh_stack = ds_coh_stack[list(ds_coh_stack.data_vars)[0]]
             
    avg_coh = ds_coh_stack.mean(dim='time')
    
    # 6. Plotting
    # path_out_dir defined earlier
    
    # Map Velocity
    plt.figure(figsize=(10, 8))
    # Convert to mm/yr
    vel_mm = velocity_map * 1000 # m to mm
    
    # Simple robust plot limits
    vmin, vmax = np.nanpercentile(vel_mm, [2, 98])
    vel_mm.plot(cmap='RdBu_r', vmin=vmin, vmax=vmax, cbar_kwargs={'label': 'Velocity (mm/yr)'})
    # plt.title(f'Average LOS Velocity - Path {path_id}\nRef: {valid_dates[0].date()} to {valid_dates[-1].date()}')
    plt.title(f'Average LOS Velocity - Path {path_id}')
    plt.savefig(path_out_dir / f'velocity_map_{path_id}.png', dpi=150)
    plt.close()

    # Map Coherence
    plt.figure(figsize=(10, 8))
    avg_coh.plot(cmap='gray', vmin=0, vmax=1, cbar_kwargs={'label': 'Coherence'})
    plt.title(f'Average Temporal Coherence - Path {path_id}')
    plt.savefig(path_out_dir / f'coherence_map_{path_id}.png', dpi=150)
    plt.close()
    
    # Save Metadata CSV
    df.to_csv(path_out_dir / f'metadata_{path_id}.csv', index=False)
    
    print(f"  Path {path_id} processing complete. Results in {path_out_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config_disp.yaml')
    args = parser.parse_args()
    
    cfg = load_config(args.config)
    data_dir = cfg['download']['output_directory']
    out_dir = cfg['processing']['output_dir']
    
    path_dir = Path(data_dir)
    if not path_dir.exists():
        # fallback relative
        path_dir = Path(os.getcwd()) / data_dir
        
    print(f"Searching for data in {path_dir}")
    files = sorted(list(path_dir.glob('**/*.nc')))
    
    if not files:
        print("No .nc files found.")
        return

    # Identify paths from directory structure
    path_dirs = [d for d in path_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    
    if not path_dirs:
         # Backward compatibility or flat structure
         print("No path directories found, falling back to flat search")
         # Logic for flat search if needed, but we essentially want path processing.
         # For now, let's treat the whole dir as one path "unk" if no numbered dirs
         process_path("0", files, cfg, out_dir)
    else:
        print(f"Found paths: {[p.name for p in path_dirs]}")
        for p_dir in path_dirs:
            p_files = sorted(list(p_dir.glob('**/*.nc')))
            if p_files:
                process_path(p_dir.name, p_files, cfg, out_dir)

if __name__ == "__main__":
    main()
