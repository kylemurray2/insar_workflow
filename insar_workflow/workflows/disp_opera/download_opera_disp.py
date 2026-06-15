from __future__ import annotations

import argparse
import yaml
import asf_search as asf
from pathlib import Path
import os
import netCDF4 as nc
from collections import defaultdict

from insar_workflow.utils.opera_disp_paths import normalize_processing_frames


def _print_asf_auth_hint(exc=None):
    print(
        "ASF / Earthdata authentication may be missing, wrong, or expired. "
        "Configure credentials for asf_search (e.g. ~/.netrc for urs.earthdata.nasa.gov, "
        "or EARTHDATA_LOGIN / EARTHDATA_PASSWORD per ASF docs)."
    )
    if exc is not None:
        print(f"  Underlying error: {exc}")


def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def _active_frame_filter_ids(config):
    """Frames used to subset DISP downloads. `search.frames` overrides `processing.frame` if present."""
    search = config.get("search") or {}
    if "frames" in search:
        raw = search.get("frames")
    else:
        raw = (config.get("processing") or {}).get("frame", "all")
    ft = normalize_processing_frames(raw)
    if ft is None:
        return None
    return list(ft)


def _granule_name(product):
    p = getattr(product, "properties", None) or {}
    return (
        p.get("fileName")
        or p.get("sceneName")
        or p.get("granuleName")
        or p.get("title")
        or ""
    )


def _disp_primary_local_path(product, path_dir: Path) -> Path | None:
    """
    Expected path for the default DISP file after ASFProduct.download (DEFAULT_FILE).

    asf_search.download.download_url also skips if this file exists (see download_url in asf_search).
    """
    props = getattr(product, "properties", None) or {}
    default_filename = props.get("fileName")
    url = props.get("url")
    if not default_filename or not url:
        return None
    base = ".".join(default_filename.split(".")[:-1])
    ext = url.split(".")[-1]
    return path_dir / f"{base}.{ext}"


def _disp_product_needs_download(product, path_dir: Path) -> bool:
    """False if the primary local file already exists (resume-friendly)."""
    props = getattr(product, "properties", None) or {}
    if props.get("additionalUrls"):
        return True
    local = _disp_primary_local_path(product, path_dir)
    if local is None:
        return True
    return not local.is_file()


def filter_disp_products_by_frame(products, frame_ids):
    """
    Keep only ASF products whose granule name contains an OPERA burst id like _F09157_.
    """
    if not frame_ids:
        return list(products)

    out = []
    for r in products:
        label = _granule_name(r)
        if not label:
            continue
        if any(f"_{fid}_" in label for fid in frame_ids):
            out.append(r)
            continue
        # Rare API variants without surrounding underscores
        if any(label.endswith(f"{fid}.nc") or label.endswith(fid) for fid in frame_ids):
            out.append(r)

    return out


def check_downloads(directory):
    """
    Check for corrupt NetCDF files in the given directory.
    Deletes corrupt files and reports them.
    """
    print(f"\nVerifying downloaded files in {directory}...")
    directory = Path(directory)
    if not directory.exists():
        print("Directory does not exist.")
        return

    corrupt_files = []
    # Recursive verification to handle path subdirectories
    nc_files = list(directory.glob("**/*.nc"))
    
    for f in nc_files:
        try:
            # Try opening the file to check for corruption
            with nc.Dataset(f) as ds:
                pass
        except Exception as e:
            # If opening fails, mark as corrupt
            corrupt_files.append(str(f))
            print(f"Detected corrupt file: {f.name} ({e})")
            
    if corrupt_files:
        print(f"\nFound {len(corrupt_files)} corrupt files. Deleting...")
        for f_path in corrupt_files:
            try:
                os.remove(f_path)
                print(f"Deleted: {os.path.basename(f_path)}")
            except Exception as e:
                print(f"Failed to delete {os.path.basename(f_path)}: {e}")
        
        print("\nSummary of deleted files:")
        for f_path in corrupt_files:
            print(f" - {os.path.basename(f_path)}")
        print("Please re-run the download script to re-acquire these files.")
    else:
        print("All downloaded files verified successfully.")

def download_tropo_data(config):
    """
    Download OPERA L4 TROPO-ZENITH troposphere delay products.
    These provide zenith-integrated tropospheric delays for atmospheric correction.
    
    Only downloads TROPO products for dates that match existing DISP data files.
    This prevents downloading unnecessary global products (~2GB each, 4 per day).
    """
    import concurrent.futures
    import time
    import requests
    from datetime import datetime, timedelta
    import re

    download_params = config['download']

    print(f"\n=== Downloading OPERA TROPO-ZENITH products ===")
    
    # First, scan existing DISP data to find what dates we actually need
    disp_dir = Path(download_params.get('output_directory', 'data/insar/opera_disp'))
    if not disp_dir.is_absolute():
        disp_dir = Path(os.getcwd()) / disp_dir
    
    if not disp_dir.exists():
        print(f"  DISP data directory {disp_dir} not found. Download DISP data first.")
        return
    
    # Parse dates from DISP filenames
    # Format: OPERA_L3_DISP-S1_IW_FXXXXX_VV_YYYYMMDDTHHMMSSZ_YYYYMMDDTHHMMSSZ_...
    disp_dates = set()
    disp_files = list(disp_dir.glob("**/*.nc"))
    
    print(f"  Scanning {len(disp_files)} DISP files for dates...")
    
    for f in disp_files:
        # Extract secondary date (the second timestamp in filename)
        fname = f.name
        # Look for YYYYMMDDTHHMMSSZ pattern
        matches = re.findall(r'(\d{8})T\d{6}Z', fname)
        if len(matches) >= 2:
            # Second date is the acquisition date
            date_str = matches[1]
            try:
                date = datetime.strptime(date_str, "%Y%m%d").date()
                disp_dates.add(date)
            except:
                continue
    
    if not disp_dates:
        print("  No DISP dates found. Cannot determine which TROPO products to download.")
        return
    
    min_date = min(disp_dates)
    max_date = max(disp_dates)
    
    print(f"  Found {len(disp_dates)} unique DISP dates: {min_date} to {max_date}")

    # ASF JSON API (asf_search does not expose TROPO-ZENITH). Query only calendar days that
    # appear in DISP filenames—parallel per-day requests avoid huge 30-day windows that
    # returned up to maxResults global granules and were slow to filter.
    api_url = "https://api.daac.asf.alaska.edu/services/search/param"
    disp_dates_sorted = sorted(disp_dates)
    n_days = len(disp_dates_sorted)
    tropo_workers = min(
        int(download_params.get("tropo_search_workers", 12)),
        max(1, n_days),
    )

    def _parse_asf_json_products(data):
        if not data:
            return []
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            return data[0]
        if isinstance(data, list):
            return data
        return []

    def fetch_tropo_for_day(day):
        s_date = day.strftime("%Y-%m-%d")
        params = {
            "output": "json",
            "dataset": "OPERA-S1",
            "processingLevel": "TROPO-ZENITH",
            "start": s_date,
            "end": s_date,
            "maxResults": 200,
        }
        last_status = None
        for attempt in range(4):
            try:
                response = requests.get(api_url, params=params, timeout=120)
                last_status = response.status_code
                if response.status_code == 200:
                    chunk = _parse_asf_json_products(response.json())
                    return chunk, None
                if response.status_code in (502, 503, 504) and attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                return [], response.status_code
            except Exception as e:
                if attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    continue
                return [], str(e)
        return [], last_status

    print(
        f"  Searching TROPO-ZENITH ({n_days} calendar days, {tropo_workers} parallel requests)..."
    )
    all_results = []
    seen_names = set()

    done = 0
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=tropo_workers) as pool:
        future_to_day = {
            pool.submit(fetch_tropo_for_day, d): d for d in disp_dates_sorted
        }
        for fut in concurrent.futures.as_completed(future_to_day):
            day = future_to_day[fut]
            try:
                chunk, err = fut.result()
                if err is not None:
                    errors.append((day, err))
                else:
                    for r in chunk:
                        fname = r.get("fileName") or r.get("granuleName")
                        if fname and fname not in seen_names:
                            seen_names.add(fname)
                            all_results.append(r)
            except Exception as e:
                errors.append((day, str(e)))
            done += 1
            if done % 50 == 0 or done == n_days:
                print(f"    ... TROPO search progress: {done}/{n_days} days")

    if errors:
        print(f"  Warning: {len(errors)} day-queries had errors (first: {errors[0]})")

    print(f"  Total TROPO products found (deduplicated): {len(all_results)}")
    
    if len(all_results) == 0:
        print("  No TROPO-ZENITH products found for the date range.")
        return

    # Per-day queries already restrict to DISP secondary dates. Do not filter again by
    # parsing filenames: OPERA L4 naming varies (e.g. TROPO-ZENITH-S1_...) and a strict
    # regex previously dropped every product after a successful search.
    filtered_results = all_results
    print(
        f"  Ready to download {len(filtered_results)} TROPO-ZENITH granule(s) "
        f"(one search per DISP date; deduped by file name)."
    )
        
    # Output directory for tropo products
    tropo_dir = Path(download_params.get('tropo_directory', 'data/insar/opera_tropo'))
    if not tropo_dir.is_absolute():
        tropo_dir = Path(os.getcwd()) / tropo_dir
        
    tropo_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"  Downloading {len(filtered_results)} TROPO-ZENITH products to {tropo_dir}...")
    
    # Download and crop each file
    import xarray as xr
    
    # CONUS bounds (with buffer for edge effects)
    CONUS_BOUNDS = {
            'lon_min': -130.0,
            'lon_max': -60.0,
            'lat_min': 20.0,
            'lat_max': 55.0
        }
        
    def download_and_crop_file(result):
        # Debug: print when starting
        fname_debug = result.get('fileName') or result.get('granuleName', 'unknown')
        # print(f"DEBUG: Starting {fname_debug}")
        
        try:
            # Get download URL
            url = result.get('downloadUrl') or result.get('url')
            if not url:
                return f"Skipped (no URL): {fname_debug}"
                
            filename = fname_debug + '.nc'
            filepath = tropo_dir / filename
            
            # Check if cropped version already exists
            cropped_path = tropo_dir / filename.replace('.nc', '_conus.nc')
            if cropped_path.exists():
                return f"Exists (cropped): {filename[:50]}..."
            
            # Download to temp file first
            temp_path = tropo_dir / f".tmp_{filename}"
            
            # Download with authentication
            session = asf.ASFSession()
            resp = session.get(url, stream=True, timeout=600)
            resp.raise_for_status()
            
            with open(temp_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
            
            # Crop to CONUS bounds
            try:
                ds = xr.open_dataset(temp_path)
                
                # Determine coordinate names (could be lat/lon or latitude/longitude)
                lat_coord = 'latitude' if 'latitude' in ds.coords else 'lat'
                lon_coord = 'longitude' if 'longitude' in ds.coords else 'lon'
                
                # Handle different longitude conventions (-180 to 180 vs 0 to 360)
                lon_vals = ds[lon_coord].values
                if lon_vals.max() > 180:
                    # Convert 0-360 to -180 to 180
                    ds = ds.assign_coords({lon_coord: (ds[lon_coord] + 180) % 360 - 180})
                    ds = ds.sortby(lon_coord)
                
                # Crop to CONUS
                ds_cropped = ds.sel({
                    lat_coord: slice(CONUS_BOUNDS['lat_max'], CONUS_BOUNDS['lat_min']),
                    lon_coord: slice(CONUS_BOUNDS['lon_min'], CONUS_BOUNDS['lon_max'])
                })
                
                # Save cropped version
                ds_cropped.to_netcdf(cropped_path)
                ds.close()
                ds_cropped.close()
                
                # Remove original temp file
                temp_path.unlink()
                
                # Get size reduction info
                cropped_size_mb = cropped_path.stat().st_size / (1024*1024)
                
                return f"Downloaded & cropped ({cropped_size_mb:.0f}MB): {filename[:40]}..."
                
            except Exception as crop_err:
                # If cropping fails, keep the original
                if temp_path.exists():
                    temp_path.rename(filepath)
                return f"Downloaded (crop failed: {crop_err}): {filename[:40]}..."
                    
        except Exception as e:
            # Clean up temp file on error
            temp_path = tropo_dir / f".tmp_{filename}"
            if temp_path.exists():
                temp_path.unlink()
            return f"Error ({filename[:30]}): {e}"
    
    n_workers = min(download_params.get('nproc', 4), 4)  # Max 4 for large files
    downloaded = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(download_and_crop_file, r) for r in filtered_results]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result:
                downloaded += 1
                if downloaded % 10 == 0 or 'Downloaded' in result:
                    print(f"    [{downloaded}/{len(filtered_results)}] {result}")
    
    print(f"  TROPO-ZENITH download complete. {downloaded} files processed.")
    
    # Verify
    check_downloads(tropo_dir)
        


def search_disp_products(config):
    """
    Search ASF for OPERA DISP-S1 granules matching config; returns list of ASFProduct
    after AOI polygon intersection.
    """
    import shapely.wkt
    from shapely.geometry import shape

    search_params = config["search"]
    wkt = search_params["polygon"]
    start = search_params["start_time"]
    end = search_params["end_time"]
    product_name = search_params.get("product_name", "OPERA-S1-DISP")

    print(f"Searching for {product_name} data...")
    print(f"Time range: {start} to {end}")
    print(f"Area: {wkt}")

    search_kwargs = {
        "intersectsWith": wkt,
        "start": start,
        "end": end,
    }

    if "product_name" in search_params:
        search_kwargs["dataset"] = search_params["product_name"]

    if "platform" in search_params:
        search_kwargs["platform"] = search_params["platform"]

    if "processingLevel" in search_params:
        search_kwargs["processingLevel"] = search_params["processingLevel"]

    if "paths" in search_params and search_params["paths"] != "all":
        paths = search_params["paths"]
        if isinstance(paths, str):
            paths = [p.strip() for p in paths.split(",")]
        search_kwargs["relativeOrbit"] = paths

    print(f"Search parameters: {search_kwargs}")
    try:
        results = asf.search(**search_kwargs)
    except Exception as e:
        _print_asf_auth_hint(e)
        raise

    print(f"Found {len(results)} results (pre-filter).")

    roi_poly = shapely.wkt.loads(wkt)

    filtered_results = []
    for r in results:
        if r.geometry:
            try:
                r_shape = shape(r.geometry)
                if roi_poly.intersects(r_shape):
                    filtered_results.append(r)
            except Exception:
                continue

    print(f"Keeping {len(filtered_results)} results after polygon intersection check.")

    frame_ids = _active_frame_filter_ids(config)
    if frame_ids:
        n_before = len(filtered_results)
        filtered_results = filter_disp_products_by_frame(filtered_results, frame_ids)
        print(
            f"Keeping {len(filtered_results)} results after frame filter {frame_ids} "
            f"(removed {n_before - len(filtered_results)} granules from other frames)."
        )
        if n_before > 0 and len(filtered_results) == 0:
            print(
                "WARNING: Frame filter left zero granules. "
                "Check processing.frame / search.frames against OPERA filenames, "
                "or set processing.frame to 'all' to download every frame in the AOI."
            )

    return filtered_results


def download_data(config, dry_run=False):
    download_params = config["download"]

    results = search_disp_products(config)

    if len(results) == 0:
        print("No results found. Check your configuration.")
        return

    out_dir = Path(download_params['output_directory'])
    if not out_dir.is_absolute():
        # Assume relative to project root (where config likely is, or CWD)
        # We'll just use CWD as base if relative
        out_dir = Path(os.getcwd()) / out_dir

    if dry_run:
        by_path = defaultdict(int)
        for r in results:
            pn = r.properties.get("pathNumber", "unknown")
            by_path[pn] += 1
        print(f"Dry-run: {len(results)} OPERA DISP-S1 granules would be downloaded:")
        for pn in sorted(by_path.keys(), key=lambda x: str(x)):
            print(f"  Path {pn}: {by_path[pn]} files")
        print(f"  Target directory: {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading to {out_dir}...")

    try:
        # Use nproc if available, otherwise fallback to threads, then 1.
        n_processes = download_params.get('nproc', download_params.get('threads', 1))
        print(f"Downloading with {n_processes} processes.")
        
        # Group results by path number
        results_by_path = defaultdict(list)
        for r in results:
            # asf_search results have 'pathNumber' in properties
            # Some results might not have it (?) but OPERA-S1 should.
            path_num = r.properties.get('pathNumber', 'unknown')
            results_by_path[path_num].append(r)
            
        # Download each group into its own subdirectory
        for path_num, group_results in results_by_path.items():
            path_dir = out_dir / str(path_num)
            path_dir.mkdir(parents=True, exist_ok=True)
            to_fetch = [p for p in group_results if _disp_product_needs_download(p, path_dir)]
            n_skip = len(group_results) - len(to_fetch)
            if n_skip:
                print(
                    f"  Path {path_num}: {n_skip} granule(s) already on disk — skipping "
                    f"(asf_search.download_url also skips existing files)."
                )
            if not to_fetch:
                print(f"  Path {path_num}: nothing to download (all {len(group_results)} present).")
                continue
            print(
                f"  Path {path_num}: downloading {len(to_fetch)} of {len(group_results)} "
                f"granule(s) to {path_dir}..."
            )

            group_search_results = asf.ASFSearchResults(to_fetch)
            group_search_results.download(
                path=str(path_dir),
                processes=n_processes
            )

        print("Download complete.")
    except Exception as e:
        _print_asf_auth_hint(e)
        print(f"Error during download: {e}")

    # Post-download verification
    check_downloads(out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OPERA-S1-DISP data.")
    parser.add_argument("--config", type=str, default="config_disp.yaml", help="Path to config file")
    parser.add_argument("--tropo-only", action="store_true", help="Only download TROPO-ZENITH products (skip DISP data verification)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="DISP search only: print granule counts by path. Skips downloads and TROPO.",
    )
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        # Try looking in parent dirs or assumption of project root
        if os.path.exists(os.path.join(os.path.dirname(__file__), "../../../", args.config)):
             args.config = os.path.join(os.path.dirname(__file__), "../../../", args.config)
        elif os.path.exists(os.path.join("..", args.config)):
             args.config = os.path.join("..", args.config)
        elif os.path.exists(os.path.join(".", args.config)):
             pass
        else:
             print(f"Config file {args.config} not found.")
             exit(1)

    config = load_config(args.config)
    
    if not args.tropo_only:
        download_data(config, dry_run=args.dry_run)

    if args.dry_run:
        if config["search"].get("download_tropo", False):
            print(
                "\n(dry-run: skipped TROPO-ZENITH search and download; "
                "run without --dry-run after DISP is downloaded)"
            )
    elif args.tropo_only or config["search"].get("download_tropo", False):
        download_tropo_data(config)
