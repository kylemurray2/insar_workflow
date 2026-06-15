# Workflow 2: CSLC / Dolphin + MintPy

**Best for:** High-resolution phase-linking on OPERA CSLC (L2) granules. Modern approach, GPU-accelerated, cloud-native.

## Prerequisites
- OPERA CSLC access (Earthdata account, `~/.netrc`)
- Dolphin installed in active Python environment
- MintPy installed
- GPU recommended (CUDA) for PD-CNF unwrapping

## Configuration

Copy `~/Software/insar_workflow/templates/config_cslc_dolphin.yaml` to your project root as `config.yaml`.

**Required fields:**
- `asf_search.polygon` — WKT bounding box (lon lat)
- `asf_search.start` / `end` — date range
- `dolphin.paths` — relative orbit numbers (e.g. `"64, 71"`)
- `dolphin.polygon` — processing subset polygon
- `dolphin.utm_epsg` — UTM EPSG code for your AOI
- `unwrapping.method` — `snaphu` (default) or `pdcnf`

## Step-by-Step

### 0. Get DEM (once per project)
```bash
python3 -m insar_workflow.common.get_dem
# Writes data/DEM/cop_dem_glo30.dem
```

### 1. Download OPERA CSLCs
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.download_cslc_stack
# Saves to data/sar/opera_cslc/*.h5
# Resumes automatically if interrupted.
```

### 2. Generate Dolphin + MintPy Configs
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.setup_dolphin
# Writes results/configs/dolphin_config_T0XX.yaml  (per track)
# Writes results/configs/mintpy_config_T0XX.txt    (per track)
```
Re-run whenever you change `config.yaml`.

### 3. (Optional) Build Water Masks
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.build_water_masks
```

### 4. Run Dolphin Phase-Linking
```bash
# For each track:
python3 -m insar_workflow.workflows.cslc_dolphin.run_dolphin_track --track T064
python3 -m insar_workflow.workflows.cslc_dolphin.run_dolphin_track --track T071

# Or via the shell pipeline wrapper:
bash ~/Software/insar_workflow/insar_workflow/workflows/cslc_dolphin/run_pipeline.sh
```
Outputs: `results/dolphin_T0XX/{interferograms,unwrapped,PS}/`

### 4b. (PD-CNF path only) GPU Unwrapping
```bash
# Only when unwrapping.method: pdcnf in config.yaml
python3 -m insar_workflow.workflows.cslc_dolphin.pdcnf_unwrap_dolphin_track --track T064
```
Writes `results/dolphin_T064/unwrapped/*.unw.tif`.

### 4c. (Optional) Clean Interferogram Seams
```bash
python3 -m insar_workflow.workflows.cslc_dolphin.clean_interferogram_seams
```

### 5. Prepare for MintPy
```bash
# Add DATE12 headers and .rsc sidecars to GeoTIFFs
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T064
python3 -m insar_workflow.workflows.cslc_dolphin.prep_for_mintpy results/dolphin_T071

# Build geometryGeo.h5 (DEM + inc/az angles) for each track
python3 -m insar_workflow.workflows.cslc_dolphin.create_geometry \
    --dem data/DEM/cop_dem_glo30.dem \
    --template results/dolphin_T064/unwrapped \
    --output results/mintpy_T064/inputs/geometryGeo.h5
```

### 6. Sync MintPy Config from config.yaml
```bash
# Push mintpy.* keys into the template files:
python3 -m insar_workflow.workflows.cslc_dolphin.sync_mintpy_from_config
```
Run this after any edit to the `mintpy:` block in `config.yaml`.

### 7. Run MintPy Time-Series
```bash
smallbaselineApp.py results/configs/mintpy_config_T064.txt --work-dir results/mintpy_T064
smallbaselineApp.py results/configs/mintpy_config_T071.txt --work-dir results/mintpy_T071
```

## Outputs

| Path | Content |
|------|---------|
| `results/dolphin_T0XX/interferograms/*.int.tif` | Wrapped interferograms (complex64) |
| `results/dolphin_T0XX/interferograms/*.int.cor.tif` | Coherence |
| `results/dolphin_T0XX/unwrapped/*.unw.tif` | Unwrapped phase (rad) |
| `results/mintpy_T0XX/timeseries.h5` | Displacement time-series (m) |
| `results/mintpy_T0XX/velocity.h5` | LOS velocity (m/yr) |

## Troubleshooting

**`view.py` on `*.int.tif` looks wrong** — those files are complex64 (wrapped phasor). Use `*.int.cor.tif` or `*.unw.tif` with `view.py`.

**MintPy loads blank stack** — check that `prep_for_mintpy.py` completed without errors and that `.rsc` sidecar files exist next to each `.unw.tif`.

**Seam artifacts in interferograms** — run `clean_interferogram_seams.py` before MintPy prep.
