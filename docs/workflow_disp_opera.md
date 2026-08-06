# Workflow 3: OPERA DISP-S1 (L3)

**Best for:** Rapid analysis of finished displacement stacks. No SAR processing required. Ideal for regional studies where native 30-day, ~90m DISP products are sufficient.

## Prerequisites
- Earthdata account + `~/.netrc` configured for `urs.earthdata.nasa.gov`
- Python environment with `xarray`, `zarr`, `netCDF4`, `asf_search`, `matplotlib`

## Configuration

Copy `~/Software/insar_workflow/templates/config_disp_opera.yaml` to your project root as `config_disp.yaml`.

**Required fields:**
- `search.polygon` — WKT bounding box
- `search.paths` — relative orbit numbers
- `search.start_time` / `end_time` — date range
- `download.output_directory` — local storage path

## Step-by-Step

### 0. (Optional) Map Frame Coverage
```bash
mkdir -p results/figures/disp_opera
python3 -m insar_workflow.workflows.disp_opera.map_opera_frames \
    --config config_disp.yaml \
    --output results/figures/disp_opera/frames_map.png
```
Use the output maps to identify frame IDs. Set `search.frame` and `processing.frame` accordingly (or leave `all`).

### 1. Preview Granule Count (No Downloads)
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml --dry-run
```

### 2. Download DISP-S1 Granules
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml
# Resumes: existing NetCDF files are skipped automatically.
```

**TROPO-ZENITH (optional, for delay correction):**
```bash
python3 -m insar_workflow.workflows.disp_opera.download_opera_disp \
    --config config_disp.yaml --tropo-only
```

### 3. Build Stack and Run Analysis
```bash
python3 -m insar_workflow.workflows.disp_opera.process_opera_disp_stack \
    --config config_disp.yaml
```

This builds a cached Zarr stack (in `data/temp/opera_disp/`) and computes:
- LOS velocity (mm/yr)
- Seasonal amplitude (mm)
- Phase offset (day-of-year at max displacement)

**Outputs:**

| Path | Content |
|------|---------|
| `data/temp/opera_disp/<run>/stack_<path>.zarr` | Cached displacement stack |
| `results/outputs/disp_opera/<run>/seasonal_analysis_*.nc` | Seasonal fit parameters |
| `results/outputs/disp_opera/<run>/model_params_*.nc` | Velocity + seasonal model |
| `results/outputs/disp_opera/<run>/time_series/*.csv` | Point time-series |
| `results/figures/disp_opera/<run>/` | PNG maps |

### 4. (Optional) Point Time-Series Extraction
```bash
# Edit LON/LAT constants in the script, then:
python3 -m insar_workflow.workflows.disp_opera.qgis_point_timeseries
```

For interactive extraction in QGIS Python console:
```python
exec(open("/path/to/qgis_click_timeseries_tool.py").read())
```

### 5. (Alternative) Per-Granule Remote Extraction — No Download, No Zarr

Steps 1-4 above assume you want the full displacement field: download every granule
(~300-400 MB each), stitch, and build a Zarr stack. If you only need a time series at a
handful of points — GNSS validation, a few wells, a subsidence bowl — skip local storage
entirely and read each granule's points directly over HTTP:

```bash
python3 -m insar_workflow.workflows.disp_opera.extract_points_remote \
    --config config_disp.yaml --points-csv points.csv --window 8
```

`points.csv` needs `name,lon,lat` columns and an optional `reference_vel_mm_yr` column
(e.g. GNSS/MIDAS vertical rates) to get automatic RMSE/bias validation. Each granule is
opened with a bearer-token HTTP range-reader (`RangeReader`/`open_remote_dataset`), so
h5netcdf only pulls the chunks under your points — nothing is written to disk per granule.
`--window N` (default 8, i.e. a 17x17-pixel/~510 m box) takes a `recommended_mask`-filtered
robust median instead of the nearest single pixel; **use a window** — nearest-pixel
extraction is dominated by per-pixel decorrelation/unwrapping noise (see the module
docstring for a real validated before/after: 7.4 mm/yr RMSE at window=0 vs 5.7-6.9 mm/yr
windowed, against GNSS truth of ~1 mm/yr — better, but still not a substitute for a proper
reference-point tie, tropospheric correction, and SBAS/MintPy time-series inversion if you
need InSAR-grade absolute velocities).

Requires the same `~/.netrc` credentials as step 1, plus `earthaccess` (an additional
dependency of this module only — the bulk-download path uses `asf_search.ASFSession`
instead, which has not been verified against manual byte-range requests).

Resumable: interrupted runs pick back up from `remote_checkpoint.csv` in the output
directory. Outputs land in `<processing.output_dir>/remote_extraction/` by default
(override with `--out-dir`): `remote_checkpoint.csv` (raw per-granule rows),
`remote_points.csv` (reference-chained cumulative LOS per point), `remote_results.json`
(velocities + optional validation).

## Notes

- **Temporal reference**: DISP granules store cumulative displacement relative to their own reference date. `process_opera_disp_stack.py` re-references to `processing.reference_date`.
- **Frame stitching**: multiple frames per date are stitched spatially before stacking.
- **Zarr cache**: subsequent runs load from Zarr (fast). Delete `data/temp/opera_disp/` to force reprocessing from NetCDF.
- **TROPO correction**: only applied if TROPO-ZENITH NetCDFs exist alongside DISP files.
