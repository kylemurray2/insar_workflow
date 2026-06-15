import asf_search as asf
import os
import sys
import netrc
import h5py
import subprocess
from datetime import datetime, timedelta
from datetime import time as dt_time

import yaml

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

from insar_workflow.utils.project_config import (
    DEFAULT_CONFIG_PATH,
    get_dolphin_config,
    load_project_config,
    parse_config_date,
)

config = load_project_config()

# Active project root resolved from CWD (same logic as setup_dolphin.py)
_ACTIVE_ROOT = DEFAULT_CONFIG_PATH.parent

POLYGON_WKT = config['asf_search']['polygon']
START_DATE   = config['asf_search']['start']
END_DATE     = config['asf_search']['end']
DOWNLOAD_DIR = str(_ACTIVE_ROOT / get_dolphin_config(config).get("data_dir", "data/sar/opera_cslc"))

def verify_downloads(results, download_dir):
    """
    Verifies that downloaded files are complete and valid HDF5 files.
    Deletes files that fail verification.
    """
    print("\nVerifying downloads...")
    
    for product in results:
        filename = product.properties.get('fileName')
        if not filename:
            print(f"Warning: Could not determine filename for product {product.properties.get('fileID')}")
            continue
            
        file_path = os.path.join(download_dir, filename)
        
        if not os.path.exists(file_path):
            print(f"Missing file: {filename} (Download failed?)")
            continue
            
        # 1. Check file size against metadata
        expected_size = product.properties.get('bytes')
        
        # Handle case where bytes is a dict (filename -> {bytes: size})
        if isinstance(expected_size, dict):
            if filename in expected_size:
                expected_size = expected_size[filename].get('bytes')
            else:
                expected_size = None
                
        if expected_size is not None:
            try:
                expected_size = int(expected_size)
                actual_size = os.path.getsize(file_path)
                if actual_size != expected_size:
                    print(f"Size mismatch for {filename}: expected {expected_size}, got {actual_size}. Deleting...")
                    try:
                        os.remove(file_path)
                    except OSError as e:
                        print(f"Error deleting {filename}: {e}")
                    continue
            except (ValueError, TypeError):
                print(f"Warning: Could not parse expected size: {expected_size}")

        # 2. Check HDF5 structure integrity
        if filename.endswith('.h5'):
            try:
                with h5py.File(file_path, 'r') as f:
                    pass # Just verify we can open it
            except Exception as e:
                print(f"Corrupt HDF5 file {filename}: {e}. Deleting...")
                try:
                    os.remove(file_path)
                except OSError as e:
                    print(f"Error deleting {filename}: {e}")
        else:
            print(f"Skipping HDF5 check for non-h5 file: {filename}")

    print("Verification complete.")


def main():
    print("--- OPERA CSLC Stack Downloader ---")
    
    # 1. Authenticate (Skipped - relying on curl using .netrc)

    # 2. Search
    print(f"Searching for CSLC products from {START_DATE} to {END_DATE}...")
    print(f"ROI: {POLYGON_WKT}")
    
    try:
        from dateutil.parser import parse as parse_date
        from datetime import timedelta

        start_dt = parse_date(START_DATE)
        end_dt = parse_date(END_DATE)

        dconf = get_dolphin_config(config)
        ds = parse_config_date(dconf.get("date_start"))
        de = parse_config_date(dconf.get("date_end"))
        if ds is not None:
            clip = datetime.combine(ds, dt_time.min)
            if start_dt.tzinfo is not None:
                clip = clip.replace(tzinfo=start_dt.tzinfo)
            if clip > start_dt:
                start_dt = clip
                print(f"  Dolphin date_start clips search begin to {start_dt}")
        if de is not None:
            clip_e = datetime.combine(de, dt_time.max)
            if end_dt.tzinfo is not None:
                clip_e = clip_e.replace(tzinfo=end_dt.tzinfo)
            if clip_e < end_dt:
                end_dt = clip_e
                print(f"  Dolphin date_end clips search end to {end_dt}")
        if start_dt >= end_dt:
            print("ERROR: Effective ASF date range empty after dolphin date clip.")
            return

        results = []
        current_start = start_dt
        
        # Relative orbits (Dolphin section)
        paths = dconf.get("paths")
        if paths:
            if isinstance(paths, str):
                paths = [int(p.strip()) for p in paths.split(',')]
            elif isinstance(paths, int):
                paths = [paths]
            # else: assume it's already a list
            
        print(f"  Limiting search to path(s): {paths}")

        from shapely.geometry import shape
        import shapely.wkt
        
        roi_poly = shapely.wkt.loads(POLYGON_WKT)

        while current_start < end_dt:
            current_end = current_start.replace(year=current_start.year + 1)
            if current_end > end_dt:
                current_end = end_dt
                
            chunk_start_str = current_start.strftime("%Y-%m-%dT%H:%M:%SZ")
            chunk_end_str = current_end.strftime("%Y-%m-%dT%H:%M:%SZ")
            
            print(f"  Searching chunk: {chunk_start_str} to {chunk_end_str}...")
            
            try:
                # Build search arguments
                search_kwargs = {
                    'dataset': 'OPERA-S1',
                    'processingLevel': 'CSLC',
                    'intersectsWith': POLYGON_WKT,
                    'start': chunk_start_str,
                    'end': chunk_end_str
                }
                
                if paths:
                     search_kwargs['relativeOrbit'] = paths

                chunk_results = asf.search(**search_kwargs)
                print(f"    Found {len(chunk_results)} products in this chunk (pre-filter).")
                
                # Explicitly filter by intersection with polygon
                filtered_chunk = []
                for p in chunk_results:
                    if p.geometry:
                        try:
                            p_shape = shape(p.geometry)
                            if roi_poly.intersects(p_shape):
                                filtered_chunk.append(p)
                        except Exception as e:
                            print(f"      Warning: Could not check geometry for {p.properties.get('fileID')}: {e}")
                            # Keep it if we can't check? or drop? Drop is safer if we want to strict.
                            # But usually geometry is valid.
                            continue
                
                print(f"    Keeping {len(filtered_chunk)} products after polygon intersection check.")
                results.extend(filtered_chunk)
                
            except Exception as e:
                print(f"    Error searching chunk {chunk_start_str} - {chunk_end_str}: {e}")
                
            current_start = current_end
        
        
        print(f"Found {len(results)} products.")
        
        # Analyze and print Coverage Stats
        import collections
        stats = collections.defaultdict(set)
        for r in results:
            # Format: OPERA_L2_CSLC-S1_T{TRACK}-{BURSTID}-{SWATH}_{DATE}...
            f = r.properties.get('fileName', '')
            parts = f.split('_')
            if len(parts) > 3:
                # Part 3 is T064-135527-IW2
                burst_info = parts[3]
                if '-' in burst_info:
                    try:
                        _, bid, sw = burst_info.split('-')
                        stats[f"{bid}-{sw}"].add(r.properties.get('startTime'))
                    except ValueError:
                        pass
        
        print("\nSearch Result Coverage (Burst-Subswath : Count)")
        for key in sorted(stats.keys()):
            print(f"  {key}: {len(stats[key])} dates")
        print("-------------------------------------------\n")

        if len(results) > 0:
            print(f"Sample product: {results[0].properties.get('fileID')}")
        
        if len(results) == 0:
            print("No products found. Exiting.")
            return

        # 3. Download
        if not os.path.exists(DOWNLOAD_DIR):
            os.makedirs(DOWNLOAD_DIR)
            print(f"Created directory: {DOWNLOAD_DIR}")
        
        print(f"Starting download to {DOWNLOAD_DIR}...")
        
        # Parallel Download Setup
        parallel_downloads = config.get('asf_search', {}).get('parallel_downloads', 1)
        print(f"Using {parallel_downloads} parallel download workers.")

        cwd = os.getcwd()
        os.chdir(DOWNLOAD_DIR)
        
        try:
            import concurrent.futures
            import time

            def download_product(product):
                url = product.properties.get('url')
                filename = product.properties.get('fileName')
                
                if not url or not filename:
                    return None
                    
                if os.path.exists(filename):
                     # print(f"File {filename} exists. Skipping.")
                     return filename
                
                # print(f"Downloading {filename}...")
                cookie_jar = os.path.join(cwd, "cookies.txt")
                cmd = ["curl", "-s", "-n", "-L", "-c", cookie_jar, "-b", cookie_jar, "-o", filename, url]
                
                try:
                    start_t = time.time()
                    subprocess.check_call(cmd)
                    end_t = time.time()
                    duration = end_t - start_t
                    size_mb = os.path.getsize(filename) / (1024 * 1024)
                    speed = size_mb / duration if duration > 0 else 0
                    return (filename, size_mb, duration, speed)
                except subprocess.CalledProcessError:
                    print(f"Failed to download {filename}")
                    return None

            total_files = len(results)
            completed = 0
            
            print(f"\nProgress: 0/{total_files}")
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_downloads) as executor:
                futures = {executor.submit(download_product, product): product for product in results}
                
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    completed += 1
                    if result and isinstance(result, tuple):
                        fname, size, dur, speed = result
                        print(f"[{completed}/{total_files}] Downloaded {fname}: {size:.2f} MB in {dur:.2f}s ({speed:.2f} MB/s)")
                    elif result:
                        # Existing file case
                        print(f"[{completed}/{total_files}] Skipped {result} (exists)")
                    else:
                        print(f"[{completed}/{total_files}] Failed or invalid product")

        finally:
            os.chdir(cwd)
        
        print("Download complete.")
        
        # 4. Verify
        verify_downloads(results, DOWNLOAD_DIR)
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
