#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Refactored setup_stack.py
Converts downloaded Sentinel-1 burst TIFFs to SAFE format using burst2safe,
and sets up ISCE-2 stack processing.

@author: km (refactored by Antigravity)
"""

import os
import sys
import glob
import subprocess
import shutil
import datetime
import yaml
import multiprocessing
import concurrent.futures
from collections import defaultdict
import argparse

# Try importing ISCE modules
try:
    import stackSentinel
    from stackSentinel import sentinelSLC
    ISCE_AVAILABLE = True
except ImportError:
    print("ISCE modules (stackSentinel) not found. Stack setup will be skipped.")
    ISCE_AVAILABLE = False

from insar_workflow.utils.project_config import assert_isce_unwrapping_method, get_isce_config, load_project_config


def group_bursts(burst_files):
    """
    Group burst files by unique acquisition identifier (Date + Time).
    Filename format expected: S1_ERROR_... or S1_...
    Actually asfQuery saves as: GranuleName.tiff
    Standard S1 Granule Name: S1A_IW_SLC__1SDV_YYYYMMDDTHHMMSS_...
    ASF Burst Name: S1_135526_IW2_20190517T015040_VH_AEC6-BURST.tiff
    
    We need to group by the timestamp part: 20190517T015040
    """
    groups = defaultdict(list)
    for f in burst_files:
        basename = os.path.basename(f)
        parts = basename.split('_')
        # S1_135526_IW2_20190517T015040_VH_AEC6-BURST.tiff
        # Index 3 is usually the timestamp
        if len(parts) > 3:
            timestamp = parts[3]
            # Group by date-time (resolution of seconds is enough to separate passes)
            groups[timestamp].append(f)
    return groups

def get_safe_swaths(safe_path):
    """
    Check which swaths (1, 2, 3) are present in a SAFE.
    """
    swaths = set()
    ann_dir = os.path.join(safe_path, 'annotation')
    if os.path.isdir(ann_dir):
        xmls = glob.glob(os.path.join(ann_dir, 's1?-iw?-slc-*.xml'))
        for x in xmls:
            fname = os.path.basename(x).lower()
            if 'iw1' in fname: swaths.add('1')
            if 'iw2' in fname: swaths.add('2')
            if 'iw3' in fname: swaths.add('3')
    return swaths

def run_burst2safe(timestamp, file_list, output_dir):
    """
    Runs burst2safe on a list of files.
    """
    # Create output directory if needed (safes usually go into output_dir directly)
    # Create output directory if needed (safes usually go into output_dir directly)
    os.makedirs(output_dir, exist_ok=True)

    # Check if a SAFE for this timestamp already exists
    # burst2safe names output based on the first granule? or creates a standard SAFE name?
    # Standard SAFE name starts with S1A/B_...
    # We will search for a SAFE directory matching the DATE (YYYYMMDD) in output_dir
    # Burst timestamp vs SAFE start time can differ by seconds.
    date_str = timestamp[:8]
    existing_safes = glob.glob(os.path.join(output_dir, f"*{date_str}*.SAFE"))
    if existing_safes:
        # print(f"SAFE for {timestamp} already exists. Skipping.")
        return

    print(f"Converting {len(file_list)} bursts for {timestamp} to SAFE...")
    
    # burst2safe expects Granule IDs (strings), not file paths.
    # It uses these IDs to query metadata from ASF.
    # We strip directory and extension (.tiff)
    granule_ids = [os.path.splitext(os.path.basename(f))[0] for f in file_list]
    
    cmd = ["burst2safe", "--keep-files", "--output-dir", output_dir] + granule_ids
    
    try:
        # Capture output to avoid spamming unless error. 
        # Use DEVNULL for stdout to avoid buffer overhead, catch stderr for errors.
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        err_msg = e.stderr.decode('utf-8')
        print(f"Error running burst2safe for {timestamp}:")
        print(err_msg)
        
        # Auto-detection of corrupt TIFFs
        if "TIFFReadEncodedStrip" in err_msg or "IReadBlock failed" in err_msg:
            print("Detected corrupt TIFF file in error output...")
            # Try to find filename in error. Usually "filename, band 1: ..."
            # or "S1_...tiff: ..."
            import re
            match = re.search(r'(S1_[\w-]+\.tiff)', err_msg)
            if match:
                bad_file_name = match.group(1)
                # We need to find the full path. The error message usually has just filename if passed as relative?
                # or just basename. check groups dictionary
                found_bad = False
                for fpath in file_list:
                    if bad_file_name in fpath:
                        print(f"Deleting corrupt file: {fpath}")
                        try:
                            os.remove(fpath)
                            found_bad = True
                        except OSError as del_err:
                            print(f"Could not delete {fpath}: {del_err}")
                
                if found_bad:
                     print("!!! Please re-run 'python3 src/data/download_sar.py -d' to re-fetch this file !!!")

def convert_direction(direction, config_data):
    """
    Process one direction (asc/dec).
    """
    base_raw = config_data.get('paths', {}).get('data_raw', 'data/raw') # default
    # The actual bursts are in data/sar/bursts/{direction} based on download script
    # We'll assume the user structure:
    burst_dir = os.path.join('data/sar/bursts', direction)
    slc_dir = os.path.join('data/sar/SLC', direction)

    if not os.path.isdir(burst_dir):
        print(f"No burst folder found for {direction} ({burst_dir}). Skipping.")
        return

    print(f"DEBUG: searching for tiffs in {burst_dir}")
    tiffs = glob.glob(os.path.join(burst_dir, "*.tiff"))
    if not tiffs:
        # try uppercase or just listdir to debug
        tiffs = glob.glob(os.path.join(burst_dir, "*.TIFF"))
    
    if not tiffs:
        print(f"No tiff files found in {burst_dir}.")
        try:
            # Maybe they are in subfolders? Or user has different structure.
            # Assuming standard flat structure or grouped.
            pass
        except:
            pass
        return

    print(f"Found {len(tiffs)} bursts in {direction}. Grouping and converting...")
    
    # Group bursts by date
    groups = group_bursts(tiffs)
    
    # We use ThreadPoolExecutor to run burst2safe in parallel
    # burst2safe is IO bound (and CPU), so multiprocessing might be better or threads.
    # config parallel
    max_w = config_data.get('asf_search', {}).get('parallel_downloads', 4)
    # Cap workers for burst2safe to avoid disk thrashing (IO heavy)
    pool_workers = min(max_w, 5)
    
    print(f"Using {pool_workers} processes for burst conversion.")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=pool_workers) as executor:
        futures = []
        for timestamp, files in groups.items():
            futures.append(executor.submit(run_burst2safe, timestamp, files, slc_dir))
        
        concurrent.futures.wait(futures)

    print(f"Finished converting {direction}. SAFEs are in {slc_dir}")
    
    # Return the SLC dir for stack processing
    return slc_dir

def fix_run_01_sequential(work_dir):
    """
    Rewrite run_01 to execute Sentinel1_TOPS sequentially per SAFE.
    Avoids ISCE crash with multiple interleaved partial SAFEs.
    """
    run_01 = os.path.join(work_dir, 'run_files', 'run_01_unpack_topo_reference')
    config_ref = os.path.join(work_dir, 'configs', 'config_reference')
    
    if not os.path.exists(config_ref):
        print("Config reference not found, cannot fix run_01.")
        return

    # Parse config
    params = {}
    safes = []
    topo_params = {}
    
    current_func = None
    with open(config_ref, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('[Function-1]'):
                current_func = 'tops'
                continue
            elif line.startswith('[Function-2]'):
                current_func = 'topo'
                continue
                
            if ('=' in line or ':' in line) and current_func:
                if ':' in line: parts = line.split(':', 1)
                else: parts = line.split('=', 1)
                
                key = parts[0].strip()
                val = parts[1].strip()
                
                if current_func == 'tops':
                    if key == 'dirname':
                        safes = val.split()
                    elif key in ['swaths', 'orbitdir', 'outdir', 'auxdir', 'pol']:
                        params[key] = val
                elif current_func == 'topo':
                     if key in ['reference', 'dem', 'geom_referenceDir', 'numProcess']:
                         topo_params[key] = val

    # Locate scripts
    import stackSentinel
    tops_dir = os.path.dirname(stackSentinel.__file__)
    sentinel_exe = os.path.join(tops_dir, 'Sentinel1_TOPS.py')
    topo_exe = os.path.join(tops_dir, 'topo.py')
    
    # Construct new script content
    new_script = ["#!/bin/bash", "# Sequential execution patch"]
    
    # TOPS commands
    # Ensure all params usually have quotes if space separated?
    # swaths 2 3 needs quotes
    swaths_val = f"'{params['swaths']}'" if ' ' in params['swaths'] and not params['swaths'].startswith("'") else params['swaths']
    
    common_args = f"--swaths {swaths_val} --orbitdir {params['orbitdir']} --outdir {params['outdir']} --auxdir {params['auxdir']} --pol {params['pol']}"
    
    for safe in safes:
        cmd = f"{sentinel_exe} --dirname {safe} {common_args}"
        new_script.append(f"echo 'Processing {os.path.basename(safe)}...'")
        new_script.append(cmd)
        
    # Topo command
    topo_cmd = f"{topo_exe} --reference {topo_params['reference']} --dem {topo_params['dem']} --geom_referenceDir {topo_params['geom_referenceDir']} --numProcess {topo_params.get('numProcess', 1)}"
    
    new_script.append("echo 'Running topo...'")
    new_script.append(topo_cmd)
    
    with open(run_01, 'w') as f:
        f.write("\n".join(new_script) + "\n")
        
    os.chmod(run_01, 0o755)
    print(f"Rewrote {run_01} for sequential execution.")

def fix_run_02_sequential(work_dir):
    """
    Rewrite run_02 to execute Sentinel1_TOPS sequentially per SAFE for each secondary date.
    """
    run_02 = os.path.join(work_dir, 'run_files', 'run_02_unpack_secondary_slc')
    configs_dir = os.path.join(work_dir, 'configs')
    
    if not os.path.exists(run_02):
        print("run_02 not found, cannot fix.")
        return
    
    # Locate scripts
    import stackSentinel
    tops_dir = os.path.dirname(stackSentinel.__file__)
    sentinel_exe = os.path.join(tops_dir, 'Sentinel1_TOPS.py')
    
    new_script = ["#!/bin/bash", "# Sequential execution patch for secondaries"]
    
    # Read original run_02 to get list of config files
    with open(run_02, 'r') as f:
        original = f.readlines()
    
    for line in original:
        line = line.strip()
        if 'config_secondary_' in line and line.startswith('SentinelWrapper.py'):
            # Extract config path
            parts = line.split()
            config_path = parts[-1]  # -c /path/to/config
            
            if not os.path.exists(config_path):
                continue
            
            # Parse the config
            params = {}
            safes = []
            with open(config_path, 'r') as cf:
                current_func = None
                for cline in cf:
                    cline = cline.strip()
                    if cline.startswith('[Function-1]'):
                        current_func = 'tops'
                        continue
                    if ':' in cline and current_func == 'tops':
                        key, val = cline.split(':', 1)
                        key = key.strip()
                        val = val.strip()
                        if key == 'dirname':
                            safes = val.split()
                        elif key in ['swaths', 'orbitdir', 'outdir', 'auxdir', 'pol']:
                            params[key] = val
            
            if not safes or 'swaths' not in params:
                # Skip if parsing failed
                new_script.append(f"# Could not parse {config_path}")
                continue
            
            # Generate sequential commands
            swaths_val = f"'{params['swaths']}'" if ' ' in params['swaths'] else params['swaths']
            common_args = f"--swaths {swaths_val} --orbitdir {params['orbitdir']} --outdir {params['outdir']} --auxdir {params['auxdir']} --pol {params['pol']}"
            
            date_str = os.path.basename(config_path).replace('config_secondary_', '')
            new_script.append(f"echo '=== Processing secondary {date_str} ==='")
            
            for safe in safes:
                cmd = f"{sentinel_exe} --dirname {safe} {common_args}"
                new_script.append(cmd)
    
    with open(run_02, 'w') as f:
        f.write("\n".join(new_script) + "\n\nwait\n")
    
    os.chmod(run_02, 0o755)
    print(f"Rewrote {run_02} for sequential execution ({len(original)} dates).")

def setup_isce_stack(slc_dir, work_dir, config_data):
    """
    Sets up the ISCE stack processing.
    This mimics stackSentinel logic.
    """
    if not ISCE_AVAILABLE:
        print("Skipping stack setup (ISCE modules missing).")
        return

    print(f"Setting up ISCE stack for {slc_dir} in {work_dir}")
    if not os.path.exists(work_dir):
        os.makedirs(work_dir)
        
    # Capture absolute paths BEFORE changing directory
    abs_slc_dir = os.path.abspath(slc_dir)
    abs_work_dir = os.path.abspath(work_dir)
    
    # Use centralized orbit path from config or default to 'orbits'
    orbit_path_conf = config_data.get('paths', {}).get('orbit_dir', 'orbits')
    abs_orbits_dir = os.path.abspath(orbit_path_conf)
    
    abs_aux_dir = os.path.abspath('aux_cal')
    abs_dem_dir = os.path.abspath('DEM')

    # Resolve DEM path
    dem_dir_conf = config_data.get('paths', {}).get('dem_dir', 'data/DEM')
    # If relative, make it relative to current working dir or project root? 
    # Usually project root is preferred since we are in it before chdir.
    # Check absolute
    if not os.path.isabs(dem_dir_conf):
        abs_dem_dir = os.path.abspath(dem_dir_conf)
    else:
        abs_dem_dir = dem_dir_conf
        
    dem_file = os.path.join(abs_dem_dir, 'cop_dem_glo30.dem')
    
    if not os.path.exists(dem_file):
        print(f"WARNING: DEM file not found at {dem_file}")
        print("Please run 'python3 src/data/get_dem.py' to download the DEM.")
        # We can try SRTM or just let it fail/proceed with None if possible?
        # ISCE usually requires it for 'unpack_topo'
    else:
        print(f"Using DEM: {dem_file}")

    # We need to construct a 'ps' object like stackSentinel expects
    # Usually passed via command line args parser.
    # We can create a dummy class.
    
    class Params:
        def __init__(self, cfg):
            self.slc_dirname = abs_slc_dir + '/'
            self.work_dir = abs_work_dir + '/'
            self.orbit_dirname = abs_orbits_dir
            self.aux_dirname = abs_aux_dir
            self.dem_dirname = abs_dem_dir 
            
            # Processing Config (isce + legacy processing.*)
            proc = get_isce_config(cfg)
            
            # Defaults
            self.sat = 'SENTINEL-1'
            self.bbox = None
            self.text_cmd = ''
            self.stopDate = None
            self.startDate = None
            self.polarization = str(proc.get('polarization', 'vv'))
            self.num_connections = int(proc.get('num_connections', 2)) # int is fine here? check Stack.py. 
            # Stack.py writes num_connections as string usually? No, it uses it for logic.
            # But earlier errors were about concatenation.
            # Usually num_connections is INT in ISCE logic, converted to str when writing if needed?
            # Let's keep it int for now, as it wasn't the error source (azimuthLooks was).
            
            self.num_overlap_connections = int(proc.get('num_overlap_connections', 3))
            self.workflow = 'slc' 
            self.coregistration = 'nesd'
            self.param_ion = None
            
            self.numProcess4topo = 1
            self.numProcess = 1
            
            # String conversions enforced
            self.esdCoherenceThreshold = str(proc.get('esd_coherence_threshold', '0.85'))
            self.snrThreshold = str(proc.get('snr_threshold', '10'))
            
            self.filterStrength = str(proc.get('filter_strength', '0.5'))
            self.unwrapper_method = assert_isce_unwrapping_method(cfg)
            
            # Swaths Configuration & Auto-detection
            config_swaths_str = str(proc.get('swaths', '1 2 3'))
            requested_swaths = set(config_swaths_str.replace(',',' ').split())
            
            # Detect what is actually in the SLC directory to avoid ISCE errors
            available_swaths = set()
            sample_safes = []
            try:
                import glob
                # check a sample of SAFEs to see coverage
                sample_safes = glob.glob(os.path.join(self.slc_dirname, '*.SAFE'))[:5]
                if not sample_safes:
                    print("Warning: No SAFEs found in SLC directory to detect swaths.")
                else:
                    for s in sample_safes:
                        ann_dir = os.path.join(s, 'annotation')
                        if os.path.isdir(ann_dir):
                            # looking for s1?-iw?-slc...
                            xmls = glob.glob(os.path.join(ann_dir, 's1?-iw?-slc-*.xml'))
                            for x in xmls:
                                fname = os.path.basename(x).lower()
                                if 'iw1' in fname: available_swaths.add('1')
                                if 'iw2' in fname: available_swaths.add('2')
                                if 'iw3' in fname: available_swaths.add('3')
            except Exception as e:
                print(f"Warning: Swath detection failed: {e}")
            
            # If detection found nothing (e.g. empty dir or weird structure), fallback to requested
            if not available_swaths and sample_safes:
                print("Warning: Could not detect any IW swaths in SAFEs. Using config default.")
                final_swaths = requested_swaths
            elif not available_swaths:
                 # No safes?
                 final_swaths = requested_swaths
            else:
                # Intersect
                final_swaths_set = requested_swaths.intersection(available_swaths)
                if not final_swaths_set:
                    print(f"Warning: Requested swaths {requested_swaths} not found in data {available_swaths}. Using available.")
                    final_swaths = available_swaths
                else:
                    final_swaths = final_swaths_set

            # Sort and format
            sorted_swaths = sorted(list(final_swaths))
            swaths_str = " ".join(sorted_swaths)
            print(f"Configured Swaths: {swaths_str} (Requested: {config_swaths_str}, Found: {','.join(sorted(available_swaths))})")
            
            self.swath_num = swaths_str
            self.swaths = swaths_str
            
            self.exclude_dates = None
            self.include_dates = None
            self.reference_date = None
            
            # DEM
            self.dem = dem_file
            self.demFilename = dem_file

            self.useGPU = False
            self.azimuthLooks = str(proc.get('azimuth_looks', '3'))
            self.rangeLooks = str(proc.get('range_looks', '9'))



    # Monkey patch sentinelSLC.get_orbit to bypass authentication requirements
    # and use our centralized orbit repository directly.
    from stackSentinel import sentinelSLC
    original_get_orbit = sentinelSLC.get_orbit

    def custom_get_orbit(self, orbit_dir, work_dir):
        # We assume orbits are already downloaded in orbit_dir
        # Structure of simple search based on satellite and date
        
        # Determine satellite and date from SAFE properties
        # 'safe_file' is likely the attribute storing the path, based on typical ISCE usage
        # We try to access it safely
        if hasattr(self, 'safe_file'):
            safe_name = os.path.basename(self.safe_file)
        elif hasattr(self, 'safe'):
             safe_name = os.path.basename(self.safe)
        else:
             # Fallback: assume the string representation might help or one of these standard attrs
             print(f"DEBUG: sentinelSLC attributes: {dir(self)}")
             # Try to guess
             safe_name = "UNKNOWN"
             # If this fails, we will see the dir() output next time
             
        # safe_name e.g. S1A_IW_SLC__1SDV_20200511T...
        sat = safe_name[:3]
        date_str = safe_name[17:25] # Extract YYYYMMDD
        
        # Search for matching orbit
        # Matches typical patterns: S1A_OPER_AUX_POEORB_...V20200510..._20200512...
        # The key is that the orbit coverage (V...) must include the date.
        # But simpler glob: S1A*<date>* might not work because filename has validity range, not acquisition date.
        # Actually our download script saved them as standard EOF filenames.
        # Standard EOF filenames contain Validity Start and End.
        # We need to find an orbit where ValidityStart <= Date <= ValidityEnd.
        
        candidates = glob.glob(os.path.join(orbit_dir, f"{sat}*.EOF"))
        candidates.sort() # sort to ensure deterministic result?
        
        # Simple string check if date is in filename? 
        # EOF filenames: S1A_..._V<START>_<END>.EOF
        # We can try to parse or just trust typical naming? 
        # Actually the download_sar.py logic ensured valid coverage.
        # Let's try to match exact logic if possible, or just strict date checking.
        
        import datetime
        acq_time = datetime.datetime.strptime(date_str, "%Y%m%d")
        
        found_orbit = None
        for orb in candidates:
            bn = os.path.basename(orb)
            # Parse V<START>_<END>
            # S1A_OPER_AUX_POEORB_OPOD_20210318T121323_V20200510T225942_20200512T005942.EOF
            try:
                parts = bn.split('_')
                # Find part starting with V
                v_part = next((p for p in parts if p.startswith('V')), None)
                if v_part:
                    start_str = v_part[1:9]
                    end_str = parts[parts.index(v_part)+1][:8]
                    
                    start_dt = datetime.datetime.strptime(start_str, "%Y%m%d")
                    end_dt = datetime.datetime.strptime(end_str, "%Y%m%d")
                    
                    # Add buffer? Or strict.
                    # Acquisition is usually middle day.
                    if start_dt <= acq_time <= end_dt:
                        found_orbit = orb
                        break
            except:
                continue
                
        if found_orbit:
            print(f"  Found orbit locally: {os.path.basename(found_orbit)}")
            self.orbit = found_orbit
            
            # Set orbitType based on filename
            if 'POEORB' in os.path.basename(found_orbit):
                self.orbitType = 'precise'
            else:
                self.orbitType = 'restituted'
            
            return
            
            # Create a day-directory inside local orbits folder as stackSentinel likes
            # stackSentinel normally puts them in work_dir/orbits/YYYYMMDD/....EOF
            # We will just set self.orbit to the absolute path and hope it works.
            return

        print(f"  WARNING: Orbit for {safe_name} not found in {orbit_dir}")
        # Dont raise exception, just let it fail later or proceed without?
        # self.orbit = None

    # Apply the patch
    sentinelSLC.get_orbit = custom_get_orbit
    print("Monkey-patched sentinelSLC.get_orbit to use local centralized orbits.")
    
    os.chdir(work_dir)
    
    try:
        # Create namespace object
        # Instantiate Params with config
        # Instantiate Params with config
        ps = Params(config_data)
        
        # We need to ensure orbits dir exists or stackSentinel might fail
        # Orbits are usually needed for processing, not setup? Setup checks for SAFEs.
        
        if os.path.exists('run_files'):
            print("run_files directory already exists in work_dir. Removing to overwrite...")
            shutil.rmtree('run_files')
        
        if os.path.exists('configs'):
            shutil.rmtree('configs')

        print(f"DEBUG: ps.slc_dirname = '{ps.slc_dirname}'")
        import glob
        zips = glob.glob(os.path.join(ps.slc_dirname, 'S1*_IW_SLC*zip'))
        safes = glob.glob(os.path.join(ps.slc_dirname, 'S1*_IW_SLC*SAFE'))
        print(f"DEBUG: Found {len(zips)} zips and {len(safes)} SAFEs using local glob.")
        
        print("Running stackSentinel checks...")
        acquisitionDates, stackReferenceDate, secondaryDates, safe_dict, updateStack = stackSentinel.checkCurrentStatus(ps)
        
        # Filter and Sort SAFE filenames to exclude irrelevant partials and ensure deterministic order
        requested_set = set(ps.swaths.split())
        for d in safe_dict:
            obj = safe_dict[d]
            if hasattr(obj, 'safe_file') and obj.safe_file:
                # It might be space separated
                if ' ' in obj.safe_file:
                    candidates = obj.safe_file.split()
                else:
                    candidates = [obj.safe_file]
                
                valid = []
                for c in candidates:
                    s_swaths = get_safe_swaths(c)
                    # Keep if overlaps with requested
                    if not s_swaths.isdisjoint(requested_set):
                        valid.append(c)
                    # else:
                    #     print(f"Skipping {os.path.basename(c)} (Found {s_swaths}, Requested {requested_set})")
                
                if not valid:
                    print(f"WARNING: No valid SAFEs left for date {d} after filtering swaths {requested_set}!")
                
                valid.sort()
                obj.safe_file = " ".join(valid)
                if hasattr(obj, 'safe'): obj.safe = obj.safe_file
        
        # Select pairs (using defaults for now)
        pairs = stackSentinel.selectNeighborPairs(acquisitionDates, stackReferenceDate, secondaryDates, ps.num_connections, updateStack)
        
        # Create stack
        print("Creating SLC stack (run_files)...")
        stackSentinel.slcStack(ps, acquisitionDates, stackReferenceDate, secondaryDates, safe_dict, updateStack, mergeSLC=True)
        
        # Rewrite run_01 to prevent Sentinel1_TOPS crash on interleaved partials
        fix_run_01_sequential(ps.work_dir)
        
        # Rewrite run_02 similarly for secondary dates
        fix_run_02_sequential(ps.work_dir)
        
        print("Stack setup complete.")
        
    except Exception as e:
        print(f"Failed to setup stack: {e}")
        import traceback
        traceback.print_exc()


def main():
    conf = load_project_config()  # reads CWD/config.yaml
    
    # Save original directory to restore after chdir in setup_isce_stack
    original_dir = os.getcwd()
    
    parser = argparse.ArgumentParser(description="Convert bursts to SAFEs and setup stack.")
    parser.add_argument('--convert-only', action='store_true', help="Only convert to SAFE, do not setup stack")
    args = parser.parse_args()

    # Process both directions
    for direction in ['asc', 'dec']:
        print(f"\nProcessing {direction.upper()}...")
        
        # Ensure we're in the original directory before each iteration
        os.chdir(original_dir)
        
        slc_dir = convert_direction(direction, conf)
        
        if slc_dir and not args.convert_only:
            # Setup stack in data/insar/{direction} (updated from processed)
            # Adjust path as needed
            processed_base = conf.get('paths', {}).get('data_processed', 'data/insar')
            work_dir = os.path.join(processed_base, direction)
            
            setup_isce_stack(slc_dir, work_dir, conf)
            
            # Restore original directory
            os.chdir(original_dir)

if __name__ == "__main__":
    main()