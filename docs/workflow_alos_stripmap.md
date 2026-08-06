# ALOS-1 stripmap stack (Workflow 4)

ALOS-1 PALSAR L1.0 from ASF → ISCE2 `stackStripMap` → MintPy.

## Prerequisites

- ISCE2 with stripmap stack on `$PATH` (`prepRawALOS.py`, `stackStripMap.py`)
- MintPy (`smallbaselineApp.py`)
- Earthdata login in `~/.netrc` for ASF downloads
- Project DEM in `data/DEM/` (`insar-get-dem`)

## Config

Add an `alos:` block to `config.yaml` (see `templates/config_alos_stripmap.yaml`).
Set `unwrapping.method` to `snaphu` or `icu`.

## Steps (from project root)

```bash
insar-get-dem
insar-search-alos          # writes data/raw/alos_inventory.csv
insar-download-alos          # downloads to data/sar/alos/
insar-setup-alos --unpack  # prepRawALOS + stackStripMap run_files
bash results/configs/run_alos_isce.sh
insar-prep-mintpy-alos
cd results/mintpy_ALOS && smallbaselineApp.py ../configs/mintpy_config_ALOS.txt
```

Or run the full orchestrator:

```bash
bash ~/Software/insar_workflow/insar_workflow/workflows/alos_stripmap/run_pipeline.sh
```

## Notes

- ALOS repeat cycle is ~46 days (much sparser than Sentinel-1).
- L-band (~24 cm) penetrates vegetation better than C-band; pier/harbor targets are still the best comparison points with Sentinel-1.
- ISCE2 `stackStripMap.py -S ALOS` multiplies the `-a` argument by 4 to keep
  ALOS pixels closer to square. The workflow config value `alos.azimuth_looks`
  is treated as the final effective azimuth looks; `azimuth_looks: 4` and
  `range_looks: 1` are the highest practical ALOS settings with the stock ISCE
  planner.
- Beam modes FBS and FBD are searched separately (ASF CMR limitation).
- CMR bbox search (`search_use_cmr: true`) is preferred when the ASF param API times out.
- Some acquisitions lack `.raw` files (PRF change) and must be skipped per ISCE docs.
- MintPy inputs must use the multilooked `geom_reference/` geometry, not the
  full-resolution `merged/geom_reference/`, so `geometryRadar.h5`,
  `ifgramStack.h5`, and velocity products share the same grid.
- Set `alos.mintpy_bbox` as a padded SNWE box around the actual AOI to subset
  MintPy and geocoded outputs. `insar-prep-mintpy-alos` converts this to
  `mintpy.subset.yx` from the lat/lon geometry grid (more reliable than
  `mintpy.subset.lalo` for ISCE stripmap) and runs `prep_isce.py` so geometry
  sidecars include `EARTH_RADIUS`.
- After changing `azimuth_looks` / `range_looks`, rerun the full ISCE stack so
  `geom_reference/` and `Igrams/` share the same grid before MintPy.
- ISCE SWBD `createWaterMask` is skipped by default (`skip_isce_water_mask: true`);
  the workflow builds `geom_reference/waterMask.rdr` from land cover immediately
  after `run_02_reference` (before interferograms). Configure
  `dolphin.water_mask.landcover_file` and `water_classes` in project config.
  After GDAL multilook, `run_alos_isce.sh` syncs ISCE `.xml` sidecars, then runs
  `build_alos_water_mask`. MintPy loads the same mask via `mintpy.load.waterMaskFile`.
- Rebuild the mask alone: `insar-build-alos-water-mask` (or `--force` to overwrite).
- Inspect `geo/geo_velocity.h5` or a lat/lon subset for map validation.
  `velocity.h5` is radar-coordinate output, is not north-up, and its row/column
  orientation should not be interpreted as geographic north/south.
