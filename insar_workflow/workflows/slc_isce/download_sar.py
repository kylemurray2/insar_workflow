#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug 11 15:10:53 2023

Download SAR SLCs, Orbit files, and DEM

@author: Kyle Murray
"""

import os, argparse, glob, zipfile, re, requests, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import concurrent.futures

# Adjust imports to local structure
import sys
# Add project root to path to allow importing src.common
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

try:
    from insar_workflow.common import asfQuery
except ImportError:
    # Fallback or try direct import if in python path
    import asfQuery

# Setup placeholders for stackSentinel/SARTS/config which might be missing in this env
# ... (rest of comments)

import yaml

nproc = int(os.cpu_count())

print('downloading with '  + str(nproc) + ' cpus')

def cmdLineParser():
    '''
    Command line parser.
    '''
    parser = argparse.ArgumentParser(
        description='Download SLCs, orbits, and DEM for stack processing',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-s', '--search-data', action='store_true', dest='searchData_flag', help='Search ASF for data and output to out.csv')
    parser.add_argument('-d', '--download-slc', action='store_true', dest='dlSlc_flag', help='download SLCs from ASF')
    parser.add_argument('-c', '--cores', type=int, default=1, dest='processes', help='Number of parallel processes')
    
    # Orbit and DEM flags can remain if needed for other workflows, 
    # but the user emphasized "asfQuery.py is just for getting the csv of urls".
    # We will keep existing flags but focus on integrating asfQuery logic.
    parser.add_argument('-o', '--download-orbits', action='store_true', dest='dlOrbs_flag', help='download orbit files')
    # parser.add_argument('-srtm', '--get-srtm', action='store_true', dest='get_srtm', help='Use SRTM dem instead of copernicus')

    return parser.parse_args()


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '../../../config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def download_orbits(conf):
    """
    Download orbit files from ASF for all acquisitions in out.csv.
    Uses precise orbits when available, falls back to restituted orbits.
    """
    import requests
    from lxml import html
    
    # Get orbit directory from config or fallback
    orbit_dir = conf.get('paths', {}).get('orbit_dir', 'orbits')
    print(f"Using orbit directory: {orbit_dir}")
    
    if not os.path.exists(orbit_dir):
        os.makedirs(orbit_dir, exist_ok=True) # use exist_ok just in case
    
    # Read out.csv
    if not os.path.exists('out.csv'):
        print("Error: out.csv not found. Run search first.")
        return
    
    df = pd.read_csv('out.csv')
    if 'Granule Name' not in df.columns:
        print("Error: 'Granule Name' column not found in out.csv")
        return
    
    # Extract unique satellite+date combinations
    # Granule format: S1_135526_IW2_20190517T015040_VH_AEC6-BURST
    # We need: S1A or S1B (from parent SLC name if available) and date
    # Actually, we need to derive the parent SLC info.
    # The Granule Name for bursts doesn't directly give us the full SLC name.
    # Let's extract date and try to find orbits for both S1A and S1B for that date.
    
    dates_set = set()
    for granule in df['Granule Name']:
        parts = granule.split('_')
        if len(parts) > 3:
            timestamp = parts[3]  # e.g., 20190517T015040
            date_str = timestamp.split('T')[0]  # e.g., 20190517
            dates_set.add(date_str)
    
    print(f"Found {len(dates_set)} unique acquisition dates. Checking orbits...")
    
    # Fetch orbit file lists from ASF
    urlPrecise = 'https://s1qc.asf.alaska.edu/aux_poeorb'
    urlResorb = 'https://s1qc.asf.alaska.edu/aux_resorb'
    
    print("Fetching precise orbit list from ASF...")
    try:
        r = requests.get(urlPrecise, timeout=60)
        webpage = html.fromstring(r.content)
        precise_orbits = webpage.xpath('//a/@href')
    except Exception as e:
        print(f"Failed to fetch precise orbit list: {e}")
        precise_orbits = []
    
    print("Fetching restituted orbit list from ASF...")
    try:
        rr = requests.get(urlResorb, timeout=60)
        webpager = html.fromstring(rr.content)
        resorb_orbits = webpager.xpath('//a/@href')
    except Exception as e:
        print(f"Failed to fetch restituted orbit list: {e}")
        resorb_orbits = []
    
    # Create dataframes for matching
    df_precise = pd.DataFrame({'orbit': precise_orbits})
    df_resorb = pd.DataFrame({'orbit': resorb_orbits})
    
    # Download orbits for each date (for both S1A and S1B)
    downloaded = 0
    skipped = 0
    failed = 0
    
    # Prepare tasks for parallel execution
    tasks = []
    
    # Pre-calculated wait time for polite access if needed or just use standard
    
    for date_str in sorted(dates_set):
        for sat in ['S1A', 'S1B']:
            # Check if orbit already exists using glob (loose match on date/sat)
            existing = glob.glob(os.path.join(orbit_dir, f'{sat}*{date_str}*.EOF'))
            if existing:
                skipped += 1
                continue
            
            tasks.append((sat, date_str))

    print(f"Queued {len(tasks)} orbit downloads (skipped {skipped} existing). Starting parallel download...")

    def download_one_orbit(args):
        sat, date_str, df_precise, df_resorb = args
        import requests 
        
        orbit_url = None
        # Try precise
        try:
            df_sat = df_precise[df_precise.orbit.str.startswith(sat)].copy()
            if not df_sat.empty:
                target_date = pd.to_datetime(date_str)
                day_before = (target_date - pd.to_timedelta(1, unit='d')).strftime('%Y%m%d')
                df_sat['startTime'] = df_sat.orbit.str[42:50] 
                match = df_sat[df_sat.startTime == day_before]
                if not match.empty:
                    orbit_file = match.iloc[0]['orbit']
                    orbit_url = f"{urlPrecise}/{orbit_file}"
        except:
             pass
             
        # Try restituted
        if orbit_url is None:
            try:
                df_sat_r = df_resorb[df_resorb.orbit.str.startswith(sat)].copy()
                if not df_sat_r.empty:
                    target_date = pd.to_datetime(date_str)
                    day_before = (target_date - pd.to_timedelta(1, unit='d')).strftime('%Y%m%d')
                    df_sat_r['startTime'] = df_sat_r.orbit.str[42:50]
                    match = df_sat_r[df_sat_r.startTime == day_before]
                    if not match.empty:
                        orbit_file = match.iloc[0]['orbit']
                        orbit_url = f"{urlResorb}/{orbit_file}"
            except:
                pass
        
        if orbit_url:
            filename = os.path.basename(orbit_url)
            path = os.path.join(orbit_dir, filename)
            
            # Double check existence to avoid race conditions or redundant download
            if os.path.exists(path):
                return 'skipped'

            try:
                # print(f"Downloading {filename}...")
                r = requests.get(orbit_url, timeout=120)
                r.raise_for_status()
                with open(path, 'wb') as f:
                    f.write(r.content)
                return 'downloaded'
            except Exception as e:
                print(f"Error downloading {filename}: {e}")
                return 'failed'
        else:
            return 'not_found'

    import concurrent.futures
    
    # Bundle args (passing big DFs is okay since they are read-only and shared in threads)
    # Bundle args (passing big DFs is okay since they are read-only and shared in threads)
    task_args = [(t[0], t[1], df_precise, df_resorb) for t in tasks]
    
    # Get parallel count (same as used for SLCs)
    num_processes = conf.get('asf_search', {}).get('parallel_downloads', 10)
    print(f"Using {num_processes} parallel processes for orbit downloads.")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_processes) as executor:
        results = list(executor.map(download_one_orbit, task_args))
        
    downloaded += results.count('downloaded')
    skipped += results.count('skipped')
    failed += results.count('failed')
    # not_found ignored for stats or count separately
    
    print(f"\nOrbit download complete: {downloaded} downloaded, {skipped} already existed, {failed} failed.")

def main(inps):
    
    # Load project config to get path settings
    # ps = config.getPS() # This seems to be from the old SARTS module. 
    # We will try to use the new config.yaml if possible, or fallback to the old way if strict compatibility is needed.
    # Given the user wants to refine for "our purposes" (this project), let's use config.yaml.
    
    conf = load_config()
    # Define default download directory from config or fallback
    # The user specifically asked for data/sar/bursts/asc and dec.
    # We can pass data/sar/bursts to download_files.
    
    if inps.searchData_flag:
        print("Searching for new data...")
        # asfQuery.getGran will use config.yaml internals now
        asfQuery.getGran(None, None, None, None, None, None)
    
    if inps.dlSlc_flag:
        print("Downloading SLCs...")
        # Resolve processes count: CLI arg > Config 'parallel_downloads' > Default 1
        processes = inps.processes
        if processes == 1: # if default
             asf_conf = conf.get('asf_search', {})
             processes = asf_conf.get('parallel_downloads', 1)
        
        print(f"Using {processes} parallel processes.")
        asfQuery.download_files(base_dir='data/sar/bursts', processes=processes)

    if inps.dlOrbs_flag:
        print("Downloading orbit files from ASF...")
        download_orbits(conf)

if __name__ == '__main__':
    inps = cmdLineParser()
    main(inps)
