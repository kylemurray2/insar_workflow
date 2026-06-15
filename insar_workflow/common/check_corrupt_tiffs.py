#!/usr/bin/env python3
import os
import glob
import sys
from osgeo import gdal
gdal.UseExceptions()

def check_tiff(path):
    try:
        ds = gdal.Open(path)
        if ds is None:
            return False
        # Try reading to verify integrity
        ds.GetRasterBand(1).Checksum()
        return True
    except Exception as e:
        print(f"Corrupt: {path} ({e})")
        return False

def main():
    base_dir = 'data/sar/bursts'
    tiffs = glob.glob(os.path.join(base_dir, '*', '*.tiff')) + glob.glob(os.path.join(base_dir, '*', '*.TIFF'))
    
    print(f"Checking {len(tiffs)} TIFF files for corruption...")
    
    bad_files = []
    import concurrent.futures
    
    # Use config parallel download count if possible, else 10
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
        future_to_tiff = {executor.submit(check_tiff, t): t for t in tiffs}
        for future in concurrent.futures.as_completed(future_to_tiff):
            tiff = future_to_tiff[future]
            if not future.result():
                bad_files.append(tiff)
    
    print(f"\nFound {len(bad_files)} corrupt files.")
    
    if bad_files:
        print("Deleting corrupt files...")
        for f in bad_files:
            try:
                os.remove(f)
                print(f"Deleted: {f}")
            except OSError as e:
                print(f"Error deleting {f}: {e}")
        
        print("\nPlease re-run 'python3 src/data/download_sar.py -d' to re-download the missing files.")
    else:
        print("No corrupt files found.")

if __name__ == '__main__':
    main()
