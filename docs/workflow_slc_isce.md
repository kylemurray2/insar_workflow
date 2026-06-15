# Workflow 1: SLC Stack (ISCE2)

**Best for:** Full control over InSAR processing, custom baseline networks, compatibility with legacy ISCE2 workflows. Requires raw Sentinel-1 burst TIFFs.

## Prerequisites
- ISCE2 installed and on PATH (`stackSentinel.py` accessible)
- `burst2safe` installed (converts ASF burst TIFFs to SAFE format)
- Sentinel-1 precise orbit files (`.EOF`) in `data/orbits/`

## Configuration

Use the `config.yaml` from `config_cslc_dolphin.yaml` template (the `isce:` block applies here).

**Key `isce` block fields:**
- `swaths` — IW sub-swaths to include (e.g. `"2 3"`)
- `azimuth_looks` / `range_looks` — multi-looking factors
- `filter_strength` — Goldstein filter strength (0–1)
- `esd_coherence_threshold` — Enhanced Spectral Diversity coherence floor
- `snr_threshold` — PS SNR threshold
- `polarization` — `vv` (standard) or `vh`
- `unwrapper_method` — `snaphu` or `icu`

## Step-by-Step

### 0. Get DEM
```bash
python3 -m insar_workflow.common.get_dem
```

### 1. Download Sentinel-1 Bursts from ASF
```bash
python3 -m insar_workflow.workflows.slc_isce.download_sar
# Saves burst TIFFs to data/sar/bursts/{asc,dec}/
# Saves orbits to data/orbits/
```

Add `-s` flag for search-only (no download):
```bash
python3 -m insar_workflow.workflows.slc_isce.download_sar -s
```

### 2. Convert Bursts to SAFE + Setup ISCE2 Stack
```bash
python3 -m insar_workflow.workflows.slc_isce.setup_stack
# 1. Runs burst2safe per date group → data/sar/SLC/{asc,dec}/*.SAFE
# 2. Calls stackSentinel to generate run_files/ and configs/
```

### 3. Run ISCE2 Stack Processing
```bash
python3 -m insar_workflow.workflows.slc_isce.run_isce [asc|dec|all]
# Executes ISCE2 run_files sequentially
```

## Notes

- **Orbit files**: the downloader saves precise (`POEORB`) orbits when available, restituted (`RESORB`) otherwise. ISCE2 is patched to read from `data/orbits/` directly.
- **Swath auto-detection**: `setup_stack.py` checks which IW swaths are present in the SAFEs and intersects with your `isce.swaths` setting to avoid ISCE errors on partial-coverage acquisitions.
- **run_01/run_02 patches**: the setup script rewrites these ISCE run files for sequential execution to prevent crash on interleaved SAFEs.
