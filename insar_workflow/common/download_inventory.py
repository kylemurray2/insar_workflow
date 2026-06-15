import sys
from pathlib import Path

# Add src to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import project_config as config

def check_ridgecrest_data():
    """Checks for Ridgecrest inventory files or provides download instructions."""
    ridgecrest_dir = config.RAW_DATA_DIR / "ridgecrest_2019"
    ridgecrest_dir.mkdir(exist_ok=True)
    
    # Expected file patterns (approximate, user might need to rename or extract)
    expected_files = ["Ridgecrest_2019_Ground_Failure.shp", "Ridgecrest_Fractures.shp"] 
    # Note: These are placeholder names. The actual zip content names will vary.
    
    found = any(ridgecrest_dir.glob("*.shp"))
    
    if found:
        print(f"[OK] Ridgecrest data found in {ridgecrest_dir}")
        return True
    else:
        print(f"[MISSING] Ridgecrest 2019 Ground Failure data not found.")
        print(f"Please download the data from USGS ScienceBase: {config.RIDGECREST_SB_URL}")
        print(f"DOI: {config.RIDGECREST_DOI}")
        print(f"Action: Download the Shapefile/Zip, extract it to: {ridgecrest_dir}")
        return False

def check_bay_area_data():
    """Checks for Bay Area inventory files or provides download instructions."""
    bay_area_dir = config.RAW_DATA_DIR / "bay_area_liquefaction"
    bay_area_dir.mkdir(exist_ok=True)
    
    found = any(bay_area_dir.glob("*.shp"))
    
    if found:
        print(f"[OK] Bay Area data found in {bay_area_dir}")
        return True
    else:
        print(f"[MISSING] Bay Area Liquefaction data not found.")
        print(f"Please acquire the Treasure Island/Marina District liquefaction maps (e.g. USGS Open-File Report 00-444).")
        print(f"Action: Place the shapefiles in: {bay_area_dir}")
        return False

def main():
    print("Checking for Ground Truth Inventories...")
    r_ok = check_ridgecrest_data()
    b_ok = check_bay_area_data()
    
    if r_ok and b_ok:
        print("\nAll required data sources appear to be present.")
    else:
        print("\nPlease download the missing datasets to proceed with standardization.")

if __name__ == "__main__":
    main()
