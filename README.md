# insar_workflow

A generalized Sentinel-1 InSAR time-series processing library. Supports three processing pathways, selectable per project via `config.yaml`.

## Installation

```bash
pip install -e ~/Software/insar_workflow
```

Install once. Use from any project directory.

## Workflows

| # | Pathway | Input | Tools | Config template |
|---|---------|-------|-------|----------------|
| 1 | **SLC Stack** | Raw S1 bursts | ISCE2 + SNAPHU | `config_cslc_dolphin.yaml` |
| 2 | **CSLC / Dolphin** | OPERA CSLC (L2) | Dolphin + MintPy | `config_cslc_dolphin.yaml` |
| 3 | **OPERA DISP** | OPERA DISP-S1 (L3) | Post-processing only | `config_disp_opera.yaml` |

Full workflow docs: [`docs/`](docs/)

## Quick Start (any new project)

```bash
mkdir ~/projects/my_insar_site && cd ~/projects/my_insar_site

# Copy the appropriate config template
cp ~/Software/insar_workflow/templates/config_cslc_dolphin.yaml config.yaml
# Edit config.yaml: fill in polygon, paths, dates, utm_epsg

# Get a DEM
python3 -m insar_workflow.common.get_dem

# Workflow 2: CSLC / Dolphin
python3 -m insar_workflow.workflows.cslc_dolphin.download_cslc_stack
python3 -m insar_workflow.workflows.cslc_dolphin.setup_dolphin
bash ~/Software/insar_workflow/insar_workflow/workflows/cslc_dolphin/run_pipeline.sh
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T0XX
smallbaselineApp.py results/configs/mintpy_config_T0XX.txt --work-dir results/mintpy_T0XX
```

## Project Layout (recommended)

```
my_project/
├── config.yaml          # Project-specific parameters
├── config_disp.yaml     # (Workflow 3 only)
├── data/
│   ├── raw/             # Read-only original downloads
│   ├── sar/             # SAR granules (CSLC .h5, bursts .tiff)
│   │   └── opera_cslc/
│   ├── DEM/             # COP-DEM GLO-30
│   ├── orbits/          # Sentinel-1 .EOF precise orbits
│   └── temp/            # Intermediate cache (Zarr stacks, etc.)
├── results/
│   ├── configs/         # Generated Dolphin + MintPy config files
│   ├── dolphin_T0XX/    # Dolphin output per track
│   ├── mintpy_T0XX/     # MintPy output per track
│   └── figures/
└── src/                 # Project-specific analysis scripts (optional)
    └── analysis/
```

## Key Design Decisions

- **CWD-first config**: all scripts read `./config.yaml` from wherever you `cd` to. No hard-coded paths.
- **No monolithic scripts**: each step is independently importable and testable.
- **Unwrapping is a config choice**: set `unwrapping.method: snaphu | pdcnf | icu | none` once; all downstream scripts respect it.

## Dependencies

See `pyproject.toml`. Core: `dolphin`, `mintpy`, `gdal`, `rasterio`, `asf_search`, `xarray`, `zarr`.  
Optional GPU unwrapping: `cupy`.
