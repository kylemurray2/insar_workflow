#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Get the Copernicus DEM 30m for ISCE processing.

Refined to integrate with the project workflow:
- Reads polygon bounds from config.yaml
- Stores DEM in a consistent location (DEM/ directory)
- Outputs ISCE-compatible format

Requirements:
- OpenTopography API key in ~/.otkey (get one at https://opentopography.org)
- GDAL installed (for gdal_translate)

Example usage:
    python3 src/data/get_dem.py
    
Or with explicit bounds:
    python3 src/data/get_dem.py --bounds "35.5,36.0,-118.0,-117.0"
"""
import os
import sys
import argparse
import requests
import yaml
import re


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '../../config.yaml')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    return {}


def polygon_to_bounds(polygon_wkt):
    """
    Convert WKT POLYGON to bounds string 'S,N,W,E'.
    
    Input: "POLYGON((-117.9277 35.5353,-117.1988 35.5353,...))"
    Output: "35.5353,35.9573,-117.9277,-117.1988"
    """
    # Extract coordinates from POLYGON WKT
    # Format: POLYGON((lon1 lat1, lon2 lat2, ...))
    match = re.search(r'POLYGON\s*\(\((.*?)\)\)', polygon_wkt, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse polygon WKT: {polygon_wkt}")
    
    coords_str = match.group(1)
    coords = []
    for pair in coords_str.split(','):
        parts = pair.strip().split()
        if len(parts) >= 2:
            lon, lat = float(parts[0]), float(parts[1])
            coords.append((lon, lat))
    
    if not coords:
        raise ValueError("No coordinates found in polygon")
    
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    
    # S,N,W,E
    south = min(lats)
    north = max(lats)
    west = min(lons)
    east = max(lons)
    
    # Add buffer for DEM (0.1 degree ~ 10km)
    buffer = 0.1
    south -= buffer
    north += buffer
    west -= buffer
    east += buffer
    
    return f"{south},{north},{west},{east}"


def get_dem(bounds, dem_dir='data/DEM', demtype='COP30', api_key=None, use_srtm=False):
    """
    Download DEM for the specified bounds.
    
    Parameters:
    -----------
    bounds : str
        Bounds string in format 'S,N,W,E' (e.g., '35.5,36.0,-118.0,-117.0')
    dem_dir : str
        Output directory for DEM files
    demtype : str
        DEM type for OpenTopography ('COP30', 'SRTMGL1', etc.)
    api_key : str
        OpenTopography API key (reads from ~/.otkey if not provided)
    use_srtm : bool
        If True, use ISCE's dem.py for SRTM instead of OpenTopography
    
    Returns:
    --------
    str : Path to the output DEM file
    """
    home_dir = os.environ['HOME']
    
    # Create output directory
    if not os.path.isdir(dem_dir):
        os.makedirs(dem_dir, exist_ok=True)
    
    miny, maxy, minx, maxx = bounds.split(',')
    
    print(f"Downloading DEM for bounds: S={miny}, N={maxy}, W={minx}, E={maxx}")
    
    if use_srtm:
        # Use ISCE's dem.py for SRTM
        cmd = f'dem.py -a stitch -b {miny} {maxy} {minx} {maxx} -r -s 1 -c -f'
        print(f"Running: {cmd}")
        os.system(cmd)
        os.system(f'mv demL* {dem_dir}/')
        dem_path = os.path.join(dem_dir, 'demLat_*.dem')  # Glob pattern
        print(f"SRTM DEM saved to {dem_dir}/")
        return dem_path
    
    else:
        # Use OpenTopography API for Copernicus DEM
        if api_key is None:
            print("No API key provided. Reading from ~/.otkey...")
            otkey_path = os.path.join(home_dir, '.otkey')
            
            if os.path.isfile(otkey_path):
                with open(otkey_path) as f:
                    api_key = f.readline().strip()
            else:
                print("ERROR: No .otkey file found.")
                print("Get an API key from https://opentopography.org and save it to ~/.otkey")
                sys.exit(1)
        
        # OpenTopography API request
        baseurl = "https://portal.opentopography.org/API/globaldem?"
        
        params = {
            'demtype': demtype,
            'south': miny,
            'north': maxy,
            'west': minx,
            'east': maxx,
            'outputFormat': 'GTiff',
            'API_Key': api_key
        }
        
        print(f"Requesting {demtype} from OpenTopography...")
        try:
            r = requests.get(baseurl, params=params, timeout=300, allow_redirects=True)
            r.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"ERROR downloading DEM: {e}")
            sys.exit(1)
        
        # Save GeoTIFF
        tif_path = os.path.join(dem_dir, 'dem.tif')
        with open(tif_path, 'wb') as f:
            f.write(r.content)
        print(f"Downloaded DEM to {tif_path} ({len(r.content)/1024/1024:.1f} MB)")
        
        # Convert to ISCE format
        dem_path = os.path.join(dem_dir, 'cop_dem_glo30.dem')
        vrt_path = os.path.join(dem_dir, 'cop_dem_glo30.dem.vrt')
        xml_path = os.path.join(dem_dir, 'cop_dem_glo30.dem.xml')
        
        # Use gdal_translate to convert to ISCE format (ENVI-like)
        cmd = f'gdal_translate -of ISCE {tif_path} {dem_path}'
        print(f"Converting to ISCE format: {cmd}")
        ret = os.system(cmd)
        
        if ret == 0:
            print(f"DEM saved to {dem_path}")
            return dem_path
        else:
            print("WARNING: gdal_translate failed. DEM may not be in ISCE format.")
            return tif_path


def main():
    parser = argparse.ArgumentParser(
        description='Download DEM for ISCE processing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 src/data/get_dem.py                    # Uses polygon from config.yaml
  python3 src/data/get_dem.py --bounds "35.5,36.0,-118.0,-117.0"
  python3 src/data/get_dem.py --srtm             # Use SRTM instead of Copernicus
        """
    )
    parser.add_argument('--bounds', type=str, 
                        help='Bounds as "S,N,W,E" (e.g., "35.5,36.0,-118.0,-117.0")')
    parser.add_argument('--output-dir', type=str, default='data/DEM',
                        help='Output directory for DEM files')
    parser.add_argument('--srtm', action='store_true',
                        help='Use SRTM DEM via ISCE dem.py instead of Copernicus')
    parser.add_argument('--api-key', type=str,
                        help='OpenTopography API key (otherwise reads ~/.otkey)')
    
    args = parser.parse_args()
    
    # Determine bounds
    if args.bounds:
        bounds = args.bounds
    else:
        # Read from config.yaml
        conf = load_config()
        polygon = conf.get('asf_search', {}).get('polygon')
        
        if polygon:
            print(f"Using polygon from config.yaml: {polygon[:50]}...")
            bounds = polygon_to_bounds(polygon)
            print(f"Converted to bounds: {bounds}")
        else:
            print("ERROR: No bounds specified and no polygon found in config.yaml")
            print("Use --bounds 'S,N,W,E' or add polygon to config.yaml")
            sys.exit(1)
    
    # Download DEM
    dem_path = get_dem(
        bounds=bounds,
        dem_dir=args.output_dir,
        use_srtm=args.srtm,
        api_key=args.api_key
    )
    
    print(f"\nDEM ready: {dem_path}")
    print("Update setup_stack.py or config.yaml with this path for ISCE processing.")


if __name__ == '__main__':
    main()
