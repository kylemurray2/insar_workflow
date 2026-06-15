"""
Created on Tue Jun 14 11:26:10 2022

asfQuery.py

path: str '64'
frame: best to leave this as None unless there's a specific frame you exclusively want
start: str '2010-05-01T00:00:00Z'
end: str '2010-05-01T00:00:00Z'

You can give a wkt polygon, bounds, or a point. It will prefer them in that order.
polygon: Must be in WKT format already: 'POLYGON((-160.1985 21.7373,-159.2377 21.8944,-159.2195 22.1633,-159.3706 22.2807,-159.7513 22.2192,-160.2711 21.9392,-160.2952 21.8046,-160.1985 21.7373))'
bounds: 'S, N, W, E'
point: 'lon, lat'

Ideally, you should put the polygon and the bounds in localParams.  This script
will use the polygon to search for only the intersecting frames, and then isce
stack processor will use the bounds to only process the bursts intersecting
those bounds.

@author: km
"""
import requests, pandas as pd
from lxml import html
import shapely, shapely.geometry, shapely.wkt
import sys
import time

def getGran(path, start, end, sat, bounds, poly):

    # path=ps.path
    # start=ps.start
    # end=ps.end
    # sat=ps.sat
    # bounds=ps.bounds
    # point=ps.point
    # poly=ps.poly

    import os
    import yaml
    
    # Load config
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, '../../config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    asf_conf = config.get('asf_search', {})

    # Use config values if arguments are not provided
    start = start if start else asf_conf.get('start')
    end = end if end else asf_conf.get('end')
    sat = sat if sat else asf_conf.get('platform')
    
    # Logic for polygon/bounds
    if not poly and not bounds:
        poly = asf_conf.get('polygon')

    flightDirection = asf_conf.get('flightDirection')
    processingLevel = asf_conf.get('processingLevel', 'SLC')
    beamMode = asf_conf.get('beamMode')
    
    # Path/Track filtering
    paths_conf = asf_conf.get('paths')
    target_paths = None
    if paths_conf:
        # Convert to list of ints
        if isinstance(paths_conf, str):
            target_paths = [int(p.strip()) for p in paths_conf.split(',')]
        elif isinstance(paths_conf, int):
             target_paths = [paths_conf]
        elif isinstance(paths_conf, list):
             target_paths = [int(p) for p in paths_conf]
        print(f"Server-side filtering for paths/relativeOrbits: {target_paths}")

    import asf_search as asf

    opts = {
        'platform': sat,
        'processingLevel': processingLevel,
        'start': start,
        'end': end,
        'intersectsWith': poly
    }
    
    if target_paths:
        opts['relativeOrbit'] = target_paths
    
    if beamMode:
        opts['beamMode'] = beamMode
    if flightDirection:
        opts['flightDirection'] = flightDirection
    if path:
        opts['relativeOrbit'] = path

    if sat=='ALOS':
        opts['beamMode'] = 'FBS,FBD'
        opts['processingLevel'] = 'L1.0'
        
    print('Searching for data using asf_search...')
    try:
        results = asf.search(**opts)
    except Exception as e:
        print(f"Error during search: {e}")
        sys.exit(1)

    print(f'Found {len(results)} results')
    
    data_list = []
    for p in results:
        props = p.properties
        # Map properties to resemble CSV output keys
        # 'bytes' is returned as a string, e.g. '131209056'
        size_bytes = float(props.get('bytes', 0))
        size_mb = size_bytes / (1024 * 1024)
        
        data_list.append({
            'URL': props.get('url'),
            'Granule Name': props.get('sceneName') or props.get('fileID'), 
            'Acquisition Date': props.get('startTime'),
            'Size (MB)': size_mb,
            'Flight Direction': props.get('flightDirection')
        })
        
    df = pd.DataFrame(data_list)
    
    if df.empty:
        print("No results found.")
        return (pd.Series(dtype='float64'), pd.Series(dtype='float64'), pd.Series(dtype='float64'), results)

    
    # Save to out.csv to maintain side-effect behavior
    df.to_csv('out.csv', index=False)

    slcUrls = df['URL']
    sizesMB = df['Size (MB)']
    dates = df['Acquisition Date']
    gran = df['Granule Name']
    
    print('Found ' + str(round((sum(sizesMB)/1000),2)) + ' Gb of data')
    
    return (slcUrls, gran, dates, results)


def get_with_retry(url, max_retries=3):
    retries = 0
    while retries < max_retries:
        response = requests.get(url, stream=True)
        if response.status_code != 429:
            return response
        wait_time = (2 ** retries)
        print(f"Rate limited! Waiting for {wait_time} seconds before retrying...")
        time.sleep(wait_time)
        retries += 1
    response.raise_for_status()


def get_orbit_url(granuleNames):
    """Retrieve precise orbit file for a specific Sentinel-1 granule.
    Precise orbits available ~3 weeks after aquisition.
    Parameters
    ----------
    granuleName : str
        ASF granule name, e.g.:
        S1B_IW_SLC__1SDV_20171117T015310_20171117T015337_008315_00EB6C_40CA
    url : str
        website with simple list of orbit file links
    Returns
    -------
    orbitUrl :  str
        url pointing to matched orbit file
    """

    urlPrecise='https://s1qc.asf.alaska.edu/aux_poeorb'
    urlResorb='https://s1qc.asf.alaska.edu/aux_resorb'
    
    r = get_with_retry(urlPrecise)
    webpage = html.fromstring(r.content)
    orbits = webpage.xpath('//a/@href')
    df = pd.DataFrame(dict(orbit=orbits))

    rr = get_with_retry(urlResorb)
    webpager = html.fromstring(rr.content)
    orbitsr = webpager.xpath('//a/@href')
    dfr = pd.DataFrame(dict(orbit=orbitsr))

    orbitUrls=[]
    for granuleName in granuleNames:
        sat = granuleName[:3]
        date = granuleName[3:]
        print('.',end="")
        try:
            dfSat = df[df.orbit.str.startswith(sat)].copy()
            dayBefore = pd.to_datetime(date) - pd.to_timedelta(1, unit='d')
            dayBeforeStr = dayBefore.strftime('%Y%m%d')
            dfSat.loc[:, 'startTime'] = dfSat.orbit.str[42:50]
            match = dfSat.loc[(dfSat.startTime == dayBeforeStr, 'orbit')].values[0]
            orbitUrl = f"{urlPrecise}/{match}"
            # print(f"Found precise orbit URL for {sat}, {date}")
        except:
            dfSat = dfr[dfr.orbit.str.startswith(sat)].copy()
            dayBefore = pd.to_datetime(date) - pd.to_timedelta(1, unit='d')
            dayBeforeStr = dayBefore.strftime('%Y%m%d')
            dfSat.loc[:, 'startTime'] = dfSat.orbit.str[42:50]
            match = dfSat.loc[(dfSat.startTime == dayBeforeStr, 'orbit')].values[0]
            orbitUrl = f"{urlResorb}/{match}"
            print('using resorb for ' + granuleName +' (it is probably too recent)')
        
        orbitUrls.append(orbitUrl)
def download_task(args):
    url, folder, filename, session = args
    from asf_search.download import download_url
    import time
    import random
    
    max_retries = 5
    base_wait = 2 # seconds

    for attempt in range(max_retries):
        try:
            download_url(url=url, path=folder, filename=filename, session=session)
            return # Success
        except Exception as e:
            # Check for generic network/connection errors
            is_network_error = any(x in str(e) for x in ['NameResolutionError', 'Temporary failure', 'Network is unreachable', 'RemoteDisconnected', 'Connection aborted'])
            
            if attempt < max_retries - 1:
                wait_time = (base_wait * (2 ** attempt)) + random.uniform(0, 1)
                if is_network_error:
                    print(f"Network error downloading {filename}: {e}. Retrying in {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})")
                else:
                    print(f"Error downloading {filename}: {e}. Retrying in {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})")
                
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_retries} attempts. Last error: {e}")

def download_files(base_dir='data/sar/bursts', processes=1):
    """Downloads files listed in out.csv to asc/dec subdirectories with proper naming."""
    import pandas as pd
    import asf_search as asf
    import os
    import concurrent.futures

    if not os.path.exists('out.csv'):
        print("Error: out.csv not found. Run in search mode first.")
        return

    print(f"Reading URLs from out.csv...")
    df = pd.read_csv('out.csv')
    if 'URL' not in df.columns:
        print("Error: 'URL' column not found in out.csv")
        return
    
    # Create directories
    asc_dir = os.path.join(base_dir, 'asc')
    dec_dir = os.path.join(base_dir, 'dec')
    for d in [base_dir, asc_dir, dec_dir]:
        if not os.path.exists(d):
            os.makedirs(d)

    # Prepare download tasks
    tasks = []
    # Initialize session to handle auth/cookies efficiently
    session = asf.ASFSession()
    
    # Explicitly try to load credentials from .netrc to ensure session is authenticated
    import netrc
    try:
        info = netrc.netrc().authenticators('urs.earthdata.nasa.gov')
        if info:
            login, _, password = info
            # Manually set auth to bypass potential library-specific validation issues
            # We verified these credentials work with standard requests
            session.auth = (login, password)
            print("Loaded Earthdata credentials from .netrc.")
        else:
            print("Warning: No credentials found for urs.earthdata.nasa.gov in ~/.netrc")
    except Exception as e:
        print(f"Warning: Authentication setup failed: {e}")

    print(f"Preparing {len(df)} download tasks...")
    
    for _, row in df.iterrows():
        url = row['URL']
        granule = row['Granule Name']
        
        # Determine directory
        flight_dir = row.get('Flight Direction')
        if flight_dir == 'ASCENDING':
            folder = asc_dir
        elif flight_dir == 'DESCENDING':
            folder = dec_dir
        else:
            folder = base_dir # Fallback
            
        # Determine filename
        # Infer extension from URL, default to .tiff if not found but typical bursts are .tiff
        ext = os.path.splitext(url)[1] 
        if not ext:
            ext = '.tiff'
        
        # Ensure filename is the granule name + extension
        # If granule already has extension, don't double it (though Granule Name usually doesn't)
        if granule.endswith(ext):
            filename = granule
        else:
            filename = f"{granule}{ext}"
            
        target_path = os.path.join(folder, filename)
        if os.path.exists(target_path) and os.path.getsize(target_path) > 0:
            # print(f"Skipping {filename}, already exists.")
            continue
            
        tasks.append((url, folder, filename, session))
    
    # Execute in parallel
    print(f"Starting downloads with {processes} processes...")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=processes) as executor:
            executor.map(download_task, tasks)
    except KeyboardInterrupt:
        print("\nDownload interrupted by user.")
        return
    except Exception as e:
        print(f"An error occurred during bulk download: {e}")

    print("Download process complete.")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ASF Search and Download Query Tool")
    parser.add_argument('--mode', choices=['search', 'download'], default='search', help="Operation mode: 'search' to find data, 'download' to download files from out.csv")
    parser.add_argument('--download-dir', default='data/sar/bursts', help="Base directory for downloads (default: data/sar/bursts)")
    parser.add_argument('--processes', type=int, default=1, help="Number of parallel download processes (default: 1)")
    
    args = parser.parse_args()
    
    if args.mode == 'search':
        # arguments are ignored inside getGran as they are loaded from config
        getGran(None, None, None, None, None, None)
    elif args.mode == 'download':
        download_files(args.download_dir, processes=args.processes)


