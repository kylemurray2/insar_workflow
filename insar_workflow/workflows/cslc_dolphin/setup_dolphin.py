import yaml
import os
import sys
from pathlib import Path


from insar_workflow.utils.project_config import (
    DEFAULT_CONFIG_PATH,
    filter_paths_by_dolphin_dates,
    get_dolphin_config,
    get_dolphin_tracks,
    get_unwrapping_method,
    load_project_config,
    sync_mintpy_template_configs,
    validate_unwrapping_method,
    write_mintpy_track_configs,
)


def setup_dolphin_config():
    import shapely.wkt
    from pyproj import Transformer
    from shapely.ops import transform

    proj_conf = load_project_config()

    # Active project root = directory containing the resolved config.yaml (CWD-first).
    active_root = DEFAULT_CONFIG_PATH.parent

    dolphin_cfg = get_dolphin_config(proj_conf)

    # --- Paths from config ---
    data_dir   = active_root / dolphin_cfg.get("data_dir",   "data/sar/opera_cslc")
    config_dir = active_root / dolphin_cfg.get("configs_dir","results/configs")
    work_dir   = active_root / dolphin_cfg.get("work_dir",   "results/dolphin")
    config_dir.mkdir(parents=True, exist_ok=True)

    # --- Unwrapping ---
    uw_method = validate_unwrapping_method(get_unwrapping_method(proj_conf))
    run_dolphin_snaphu = uw_method == "snaphu"
    print(f"Unwrapping method: {uw_method} → Dolphin run_unwrap={run_dolphin_snaphu}")

    # --- Polygon → UTM bounds ---
    utm_epsg = int(dolphin_cfg.get("utm_epsg", 32611))
    wkt_str  = dolphin_cfg["polygon"]
    poly     = shapely.wkt.loads(wkt_str)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    poly_utm = transform(transformer.transform, poly)
    minx, miny, maxx, maxy = poly_utm.bounds
    minx = round(minx / 20) * 20
    maxx = round(maxx / 20) * 20
    miny = round(miny / 20) * 20
    maxy = round(maxy / 20) * 20
    print(f"Project polygon (EPSG:{utm_epsg}): [{minx}, {miny}, {maxx}, {maxy}]")

    # --- Discover CSLC files ---
    exclude_tracks = dolphin_cfg.get("exclude_tracks") or []
    cslc_files = sorted(data_dir.glob("*.h5"))
    if exclude_tracks:
        cslc_files = [p for p in cslc_files if not any(ex in p.name for ex in exclude_tracks)]
        print(f"Found {len(cslc_files)} CSLC granules under {data_dir} (excluded: {exclude_tracks}).")
    else:
        print(f"Found {len(cslc_files)} CSLC granules under {data_dir}.")

    # Date filter (filename only — avoids opening thousands of HDF5 files)
    n_before = len(cslc_files)
    cslc_files = filter_paths_by_dolphin_dates(
        cslc_files, dolphin_cfg.get("date_start"), dolphin_cfg.get("date_end")
    )
    if dolphin_cfg.get("date_start") or dolphin_cfg.get("date_end"):
        print(
            f"Date filter ({dolphin_cfg.get('date_start')} .. {dolphin_cfg.get('date_end')}): "
            f"{n_before} → {len(cslc_files)} files"
        )

    # Spatial filter (one HDF5 open per file)
    import h5py
    print(f"Spatial filter: checking {len(cslc_files)} files against project polygon...")
    valid: list[Path] = []
    n = len(cslc_files)
    step = max(1, min(100, n // 20 or 1))
    for i, p in enumerate(cslc_files, start=1):
        try:
            with h5py.File(p, "r") as h5:
                burst_poly = shapely.wkt.loads(
                    h5["identification/bounding_polygon"][()].decode("utf-8")
                )
                if poly.intersects(burst_poly):
                    valid.append(p)
        except Exception as e:
            print(f"  Warning: could not check {p.name}: {e}")
        if i == 1 or i == n or i % step == 0:
            print(f"  {i}/{n}", flush=True)
    cslc_files = valid
    print(f"After spatial filter: {len(cslc_files)} files.")

    if not cslc_files:
        print(f"No .h5 files passed filters in {data_dir}. Exiting.")
        return

    # --- Worker settings from config ---
    gpu_enabled       = bool(dolphin_cfg.get("gpu_enabled", True))
    n_parallel_bursts = int(dolphin_cfg.get("n_parallel_bursts", 1))
    block_shape       = list(dolphin_cfg.get("block_shape", [256, 256]))
    threads_per_worker= int(dolphin_cfg.get("threads_per_worker", 1))
    dolphin_strides   = dolphin_cfg.get("strides") or {"x": 6, "y": 3}

    # --- Phase linking from config ---
    pl_cfg = dolphin_cfg.get("phase_linking") or {}
    phase_linking_options = {
        "ministack_size":           int(pl_cfg.get("ministack_size", 15)),
        "max_num_compressed":       int(pl_cfg.get("max_num_compressed", 10)),
        "half_window": {
            "y": int((pl_cfg.get("half_window") or {}).get("y", 7)),
            "x": int((pl_cfg.get("half_window") or {}).get("x", 14)),
        },
        "use_evd":                  bool(pl_cfg.get("use_evd", False)),
        "beta":                     float(pl_cfg.get("beta", 0.0)),
        "zero_correlation_threshold": float(pl_cfg.get("zero_correlation_threshold", 0.0)),
        "shp_method":               str(pl_cfg.get("shp_method", "glrt")),
        "shp_alpha":                float(pl_cfg.get("shp_alpha", 0.001)),
    }

    amp_dispersion_threshold = float(dolphin_cfg.get("amp_dispersion_threshold", 0.25))

    ts_block_shape     = list(dolphin_cfg.get("timeseries_block_shape", [256, 256]))
    ts_num_par_blocks  = int(dolphin_cfg.get("timeseries_num_parallel_blocks", 4))
    ts_corr_threshold  = float(dolphin_cfg.get("timeseries_correlation_threshold", 0.2))

    hdf5_creation_options = {
        "chunks": [128, 128],
        "compression": "gzip",
        "compression_opts": 4,
        "shuffle": True,
    }
    gtiff_creation_options = [
        "COMPRESS=lzw", "ZLEVEL=4", "BIGTIFF=yes", "TILED=yes",
        "INTERLEAVE=band", "BLOCKXSIZE=128", "BLOCKYSIZE=128",
    ]

    # --- Build one Dolphin config per track ---
    tracks = get_dolphin_tracks(proj_conf)
    if not tracks:
        print("No tracks derived from dolphin.paths — cannot generate configs.")
        return

    print(f"Tracks from config: {tracks}")

    for track_label in tracks:
        # Match orbit in OPERA filename only (e.g. T115-), not timestamps like ...T115407Z
        track_files = [str(f) for f in cslc_files if f"{track_label}-" in f.name]
        if not track_files:
            print(f"  {track_label}: no files matched, skipping.")
            continue

        out_dir = active_root / f"results/dolphin_{track_label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  {track_label}: {len(track_files)} files → {out_dir}")

        dolphin_config = {
            "input_options": {
                "subdataset": "/data/VV",
                "cslc_date_fmt": "%Y%m%d",
                "wavelength": None,
            },
            "output_options": {
                "strides": dolphin_strides,
                "bounds": [minx, miny, maxx, maxy],
                "bounds_epsg": utm_epsg,
                "hdf5_creation_options": hdf5_creation_options,
                "gtiff_creation_options": gtiff_creation_options,
            },
            "work_directory": str(out_dir),
            "worker_settings": {
                "gpu_enabled": gpu_enabled,
                "threads_per_worker": threads_per_worker,
                "n_parallel_bursts": n_parallel_bursts,
                "block_shape": block_shape,
            },
            "cslc_file_list": track_files,
            "ps_options": {
                "amp_dispersion_threshold": amp_dispersion_threshold,
            },
            "phase_linking": phase_linking_options,
            "unwrap_options": {
                "run_unwrap": run_dolphin_snaphu,
                "n_parallel_jobs": 1,
                "snaphu_options": {
                    "ntiles": [1, 1],
                    "tile_overlap": [0, 0],
                    "n_parallel_tiles": 1,
                },
            },
            "timeseries_options": {
                "run_velocity": True,
                "correlation_threshold": ts_corr_threshold,
                "block_shape": ts_block_shape,
                "num_parallel_blocks": ts_num_par_blocks,
            },
        }

        config_name = f"dolphin_config_{track_label}.yaml"
        out_path = config_dir / config_name
        with open(out_path, "w") as f:
            yaml.safe_dump(dolphin_config, f)
        print(f"  Wrote {out_path}")

    mintpy_written = write_mintpy_track_configs(proj_conf, config_dir)
    if mintpy_written:
        print("MintPy configs:", ", ".join(mintpy_written))
    synced = sync_mintpy_template_configs(proj_conf, config_dir)
    if synced:
        print("MintPy config sync:", ", ".join(synced))

    print("Configuration complete.")


if __name__ == "__main__":
    setup_dolphin_config()
