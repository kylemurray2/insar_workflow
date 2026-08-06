# insar_workflow

A generalized Sentinel-1 InSAR time-series processing library. Supports three processing
pathways, selectable per project via `config.yaml`.

## Installation

```bash
pip install -e ~/Software/insar_workflow
```

Install once. Use from any project directory.

## 🚀 Workflows

| # | Pathway | Input | Tools | Best For |
|---|---------|-------|-------|----------|
| **1** | **SLC Stack** | Raw Sentinel-1 L0/L1 (SLC) | ISCE2 + SNAPHU | Full control, custom baselines, legacy compatibility |
| **2** | **CSLC / Dolphin** | OPERA CSLC (L2) | Dolphin + MintPy | High-resolution phase linking, modern cloud-native approach |
| **3** | **OPERA DISP** | OPERA DISP-S1 (L3) | Post-processing only | Instant time-series, low compute, analyzing finished products |
| **4** | **ALOS-1 stripmap** | ALOS PALSAR L1.0 (ASF) | ISCE2 stackStripMap + MintPy | L-band legacy stacks (~2007–2011), complements Sentinel-1 |

---

## Project Layout (recommended)

```
my_project/
├── config.yaml          # Workflows 1 & 2 parameters (polygon, paths, dates)
├── config_disp.yaml     # Workflow 3 parameters (OPERA DISP)
├── data/
│   ├── raw/             # Read-only original downloads
│   ├── sar/             # SAR granules (CSLC .h5, bursts .tiff)
│   │   └── opera_cslc/
│   ├── DEM/             # COP-DEM GLO-30
│   ├── orbits/          # Sentinel-1 .EOF precise orbits
│   └── temp/            # Intermediate cache (Zarr stacks, dolphin phase configs, etc.)
├── results/
│   ├── configs/         # Generated Dolphin + MintPy config files
│   ├── dolphin_T0XX/    # Dolphin output per track
│   ├── mintpy_T0XX/     # MintPy output per track
│   └── figures/
└── src/                 # Project-specific analysis scripts (optional)
    └── analysis/
```

---

## Common Utilities

Shared across all workflows.

**Download DEM** (COP-DEM GLO-30, covering your config polygon):
```bash
python3 -m insar_workflow.common.get_dem
```

**Check corrupt TIFFs** in any output directory:
```bash
python3 -m insar_workflow.common.check_corrupt_tiffs [dir]
```

---

## Workflow 1: SLC Stack (ISCE2)

Traditional stack processing using raw Sentinel-1 bursts.

### 1. Data Acquisition
```bash
python3 -m insar_workflow.workflows.slc_isce.download_sar
```

### 2. Stack Setup
Converts bursts to SAFE format and prepares the ISCE project.
```bash
python3 -m insar_workflow.workflows.slc_isce.setup_stack
```

### 3. Execution
Runs ISCE stack processing steps sequentially.
```bash
python3 -m insar_workflow.workflows.slc_isce.run_isce [asc|dec|all]
```

---

## Workflow 2: CSLC Analysis (Dolphin + MintPy)

Advanced phase linking on OPERA pre-processed Single Look Complex images.

### 1. Data Acquisition
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.download_cslc_stack
```

### 2. Setup Configuration
Generates `results/configs/dolphin_config_T0XX.yaml` and `mintpy_config_T0XX.txt`
for each track defined in `config.yaml`.
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.setup_dolphin
```

### 3. Run Pipeline (Phase Linking + Unwrapping)
```bash
bash ~/Software/insar_workflow/insar_workflow/workflows/cslc_dolphin/run_pipeline.sh
```

This script reads tracks from `config.yaml → dolphin.paths`, assigns the best available
GPU, and calls `run_dolphin_track.py` for each track. See **Two-phase Dolphin run** below.

### 4. MintPy Integration

**Sync MintPy template** from `config.yaml → mintpy` block (network dates, coherence thresholds,
workers) before running `smallbaselineApp.py`:
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.sync_mintpy_from_config
```

**Prepare metadata** — writes DATE12 into GeoTIFF headers, creates ROI_PAC-style `.tif.rsc`
files, symlinks, and **automatically creates the geometry file** (DEM warped to interferogram
grid) at `results/dolphin_T0XX/geometry/geometryGeo.h5`. DEM is discovered from
`config.yaml → paths.dem_dir`:
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T0XX
# Pass --skip-geometry to suppress geometry creation if you manage it manually.
```

**Run MintPy time-series inversion:**
```bash
smallbaselineApp.py results/configs/mintpy_config_T0XX.txt --work-dir results/mintpy_T0XX

```

> **Note on `.int.tif` files:** Dolphin interferograms are **complex64** (wrapped phasor).
> MintPy's `view.py` plots band 1 as real-valued, which produces garbage (±1e38 scale,
> overflow warnings). For quick visual inspection use coherence (`*.int.cor.tif`) or
> unwrapped phase (`*.unw.tif`) instead.

### Two-phase Dolphin run (split-GPU mode)

`run_pipeline.sh` → `run_dolphin_track.py` splits each track into two dolphin subprocesses
when `dolphin.release_gpu_after_phase_linking: true` (the default), to free VRAM between
the GPU-heavy phase-linking step and CPU-based SNAPHU unwrapping:

| Phase | Temp config | GPU | Does |
|---|---|---|---|
| 1 — Phase linking | `data/temp/dolphin/dolphin_config_T0XX_phase_linking.yaml` | ✅ enabled | Wrapped-phase estimation + burst stitching (`run_unwrap: false`) |
| 2 — Unwrap | `data/temp/dolphin/dolphin_config_T0XX_unwrap.yaml` | ❌ disabled | SNAPHU unwrapping + timeseries inversion (`run_unwrap: true`) |

If Phase 1 completes but Phase 2 never runs (pipeline interrupted, or `dolphin run` called
directly on the main config), **no `.unw.tif` files are produced** and MintPy will fail with
`FileNotFoundError: ifgramStack.h5`.

**To resume from Phase 2 only:**
```bash
# Dolphin's resume logic skips existing phase-link products automatically.
dolphin run data/temp/dolphin/dolphin_config_T0XX_unwrap.yaml
```

After Phase 2 completes, re-run prep and MintPy:
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T0XX
smallbaselineApp.py results/configs/mintpy_config_T0XX.txt --work-dir results/mintpy_T0XX
```

---

## Workflow 3: OPERA Displacement (L3)

Analysis of **OPERA L3 DISP-S1** displacement granules (NetCDF on a regular grid), with
optional **L4 TROPO-ZENITH** products for tropospheric delay correction. Skips all
SLC/CSLC processing — you ingest finished displacement stacks directly from ASF.

**Configuration:** Use `config_disp.yaml` exclusively for this workflow (AOI, path numbers,
download dirs, processing, plotting). Keep it separate from `config.yaml` (Workflows 1–2)
so each pipeline stays portable and explicit.

### 0. Optional: Frame Coverage Map

Maps ascending and descending footprints separately. Writes `frames_map_asc.png` and
`frames_map_desc.png`:
```bash
mkdir -p results/figures/disp_opera
python3 -m insar_workflow.workflows.disp_opera.map_opera_frames \
    --config config_disp.yaml \
    --output results/figures/disp_opera/frames_map.png
```

Use the maps to pick burst/frame IDs. Set `processing.frame` in `config_disp.yaml` to a
YAML list (e.g. `[F09157, F11115]`), a comma-separated string, or `all` for every frame
in the AOI.

### 1. Data Acquisition

Search ASF, download by relative-orbit folder, verify NetCDFs, and optionally pull
TROPO-ZENITH for matching dates. Resume is automatic — files that already exist are skipped;
corrupt DISP NetCDFs are deleted so they can be re-fetched.

**Dry run** (count granules, no downloads, TROPO skipped):
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml --dry-run
```

**Full download:**
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml
```

**TROPO only** (after DISP is on disk):
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml --tropo-only
```

Requires Earthdata / ASF credentials (typically `~/.netrc` for `urs.earthdata.nasa.gov`).

### 2. Processing (Stack Pipeline)

Stitch frames per date, build a cached Zarr stack, compute velocity / seasonal metrics
and output maps:
```bash
python3 -m insar_workflow.workflows.disp_opera.process_opera_disp_stack \
    --config config_disp.yaml
```

**Outputs:**

| Kind | Location |
|------|----------|
| Zarr stack cache | `data/temp/opera_disp/<run>/stack_<path>.zarr` |
| Figures (PNG) | `results/figures/disp_opera/<run>/` |
| Point time-series plots | `results/figures/disp_opera/<run>/time_series/` |
| NetCDF + CSV | `results/outputs/disp_opera/<run>/` (`seasonal_analysis_*.nc`, `model_params_*.nc`, `time_series/*.csv`) |

**Tests:**
```bash
python3 -m unittest tests.test_opera_disp_paths
```

### 2b. Quick Point Time-Series

Extract a displacement time-series at a single lon/lat without rerunning the full pipeline:
```bash
python3 -m insar_workflow.workflows.disp_opera.qgis_point_timeseries
# Set LON / LAT and run/path constants at the bottom of the script first.
# Outputs: one CSV + one PNG.
```

For **interactive click → popup plot in QGIS**, run in the QGIS Python Console:
```python
exec(open("/path/to/project/src/workflows/disp_opera/qgis_click_timeseries_tool.py").read())
```
Then click the map canvas. Set `PYTHON_EXE` in that script to your analysis environment
(e.g. `.../envs/isce/bin/python3`) since QGIS' built-in Python may not include
`xarray`/`pandas`.

### 2c. Alternative: Per-Granule Remote Extraction (No Download)

If you only need a time series at a handful of points (GNSS validation, a few wells), skip
steps 1-2 entirely — no download, no Zarr stack. Each granule is opened with a bearer-token
HTTP range-reader, so only the pixels under your points are ever pulled over the wire:
```bash
python3 -m insar_workflow.workflows.disp_opera.extract_points_remote \
    --config config_disp.yaml --points-csv points.csv --window 8
```
`points.csv`: `name,lon,lat` (+ optional `reference_vel_mm_yr` for automatic validation).
Use `--window N` (default 8, a coherence-masked robust-median box) rather than `--window 0`
(nearest pixel) — see `docs/workflow_disp_opera.md` for a validated before/after and why
this still isn't a substitute for a proper InSAR time-series pipeline when you need
absolute-velocity accuracy. Resumable via a checkpoint CSV; needs `earthaccess` + the same
`~/.netrc` credentials as step 1. Full detail: `docs/workflow_disp_opera.md`.

---

## Key Design Decisions

- **CWD-first config**: all scripts read `./config.yaml` (or `./config_disp.yaml`) from
  wherever you `cd` to. No hard-coded paths.
- **No monolithic scripts**: each step is independently importable and testable.
- **Unwrapping is a config choice**: set `unwrapping.unwrapper_method: snaphu | pdcnf | icu | none`
  once in `config.yaml`; all downstream scripts respect it.
- **Split-GPU by default**: phase linking (GPU) and SNAPHU unwrapping (CPU) run as separate
  subprocesses so VRAM is released between steps.

---

## Workflow 4: ALOS-1 stripmap (ISCE2 + MintPy)

L-band ALOS PALSAR L1.0 from ASF → ISCE2 `stackStripMap` → MintPy. See
`docs/workflow_alos_stripmap.md` and `templates/config_alos_stripmap.yaml`.

```bash
insar-get-dem
insar-search-alos          # CMR bbox search → data/raw/alos_inventory.csv
insar-download-alos
insar-setup-alos --unpack
bash results/configs/run_alos_isce.sh
insar-prep-mintpy-alos
cd results/mintpy_ALOS && smallbaselineApp.py ../configs/mintpy_config_ALOS.txt -r -d
```

Set `alos.paths` to a single relative orbit and `alos.beam_modes: FBD` (or FBS) for one
coherent stack. ASF param-API search often times out; use `search_use_cmr: true` (default).

---

## Dependencies

See `pyproject.toml`. Core: `dolphin`, `mintpy`, `gdal`, `rasterio`, `asf_search`,
`xarray`, `zarr`.  
Optional GPU unwrapping: `cupy`.  
Requires: ISCE2 (Workflow 1), Dolphin ≥ 0.40 (Workflow 2), MintPy ≥ 1.4 (Workflow 2).

---

## Troubleshooting

### MintPy: `FileNotFoundError: ifgramStack.h5`

MintPy's `load_data` step requires unwrapped interferograms (`*.unw.tif`). If absent,
the most likely cause is that **dolphin's Phase 2 (unwrap) never ran**.

Check the dolphin log:
```bash
grep -i "skip\|unwrap" results/dolphin_T0XX/dolphin.log
# "Skipping unwrap step" → Phase 1 ran but Phase 2 did not
```

Resume Phase 2:
```bash
dolphin run data/temp/dolphin/dolphin_config_T0XX_unwrap.yaml
```

### MintPy: `ValueError: required dataset "height" is missing`

`prep_for_mintpy` creates `results/dolphin_T0XX/geometry/geometryGeo.h5` automatically.
If it's missing or only has `waterMask`, re-run `prep_for_mintpy` (it skips the geometry
step if the file already exists, so delete the file first if you need to regenerate):
```bash
rm -f results/dolphin_T0XX/geometry/geometryGeo.h5
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T0XX
```
Or run `create_geometry` directly:
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.create_geometry \
    --dem data/DEM/cop_dem_glo30.tif \
    --template results/dolphin_T0XX/unwrapped \
    --output results/dolphin_T0XX/geometry/geometryGeo.h5
```
Then clear stale MintPy inputs and restart from `load_data`:
```bash
rm -f results/mintpy_T0XX/inputs/geometryGeo.h5 results/mintpy_T0XX/inputs/ifgramStack.h5
smallbaselineApp.py results/configs/mintpy_config_T0XX.txt --work-dir results/mintpy_T0XX --start load_data
```

### MintPy: `No data files found for unwrapPhase` / `No required height data files found`

These warnings in `load_data` mean the glob patterns in `mintpy_config_T0XX.txt` don't
match any files. Verify:
- `results/dolphin_T0XX/unwrapped/*.unw.tif` files exist (Phase 2 must have completed)
- `results/dolphin_T0XX/geometry/geometryGeo.h5` exists and has a `height` dataset
  (run `create_geometry` above if missing)

### `prep_for_mintpy`: `No *.unw.tif … skipping MintPy water mask`

This warning means no unwrapped files were found at prep time — a leading indicator of the
`ifgramStack.h5` failure above. Run Phase 2 first, then re-run `prep_for_mintpy`.

### Corrupt TIFFs / stalled downloads

```bash
python3 -m insar_workflow.common.check_corrupt_tiffs results/dolphin_T0XX/interferograms
```

Corrupt files are reported with their paths; delete and re-run the relevant step.
