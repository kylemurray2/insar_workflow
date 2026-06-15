#!/usr/bin/env python3
"""
Extract a point time series from an OPERA DISP stack for QGIS-picked coordinates.

Usage pattern:
1) In QGIS, click a point and read lon/lat (WGS84).
2) Set LON/LAT and paths below (or call extract_point_timeseries() from Python).
3) Run this script to generate CSV + PNG quickly from the cached Zarr stack.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import xarray as xr


def _get_crs_wkt(ds: xr.Dataset) -> str:
    # Prefer attrs on displacement, then spatial_ref variable.
    if "displacement" in ds and "crs_wkt" in ds["displacement"].attrs:
        return ds["displacement"].attrs["crs_wkt"]
    if "spatial_ref" in ds:
        attrs = ds["spatial_ref"].attrs
        if "crs_wkt" in attrs:
            return attrs["crs_wkt"]
        if "spatial_ref" in attrs:
            return attrs["spatial_ref"]
    raise ValueError("Could not find CRS WKT in stack dataset.")


def _get_crs_wkt_from_netcdf(nc_path: Path) -> str | None:
    if not nc_path.exists():
        return None
    with xr.open_dataset(nc_path) as ds:
        if "spatial_ref" in ds:
            attrs = ds["spatial_ref"].attrs
            if "crs_wkt" in attrs:
                return attrs["crs_wkt"]
            if "spatial_ref" in attrs:
                return attrs["spatial_ref"]
    return None


def _looks_like_lonlat_grid(ds: xr.Dataset) -> bool:
    if "x" not in ds.coords or "y" not in ds.coords:
        return False
    try:
        xmin = float(ds["x"].min().values)
        xmax = float(ds["x"].max().values)
        ymin = float(ds["y"].min().values)
        ymax = float(ds["y"].max().values)
    except Exception:
        return False
    return -180.0 <= xmin <= 180.0 and -180.0 <= xmax <= 180.0 and -90.0 <= ymin <= 90.0 and -90.0 <= ymax <= 90.0


def _project_lonlat_to_xy(lon: float, lat: float, crs_wkt: str) -> tuple[float, float]:
    proj_ll = pyproj.CRS("EPSG:4326")
    proj_data = pyproj.CRS(crs_wkt)
    transformer = pyproj.Transformer.from_crs(proj_ll, proj_data, always_xy=True)
    return transformer.transform(lon, lat)


def _load_model_series(
    model_params_path: Path,
    x_data: float,
    y_data: float,
    dates: pd.DatetimeIndex,
) -> tuple[np.ndarray | None, float | None]:
    if not model_params_path.exists():
        return None, None

    with xr.open_dataset(model_params_path) as ds_params:
        if "params_disp" not in ds_params:
            return None, None
        params = ds_params["params_disp"].sel(x=x_data, y=y_data, method="nearest").values

    if params is None or len(params) < 6 or np.isnan(params).all():
        return None, None

    vel, const, s1, c1, s2, c2 = params[:6]
    t_yrs = (dates - dates[0]).days / 365.25
    model_vals = (
        vel * t_yrs
        + const
        + s1 * np.sin(2 * np.pi * t_yrs)
        + c1 * np.cos(2 * np.pi * t_yrs)
        + s2 * np.sin(4 * np.pi * t_yrs)
        + c2 * np.cos(4 * np.pi * t_yrs)
    )
    return model_vals * 1000.0, float(vel * 1000.0)  # mm and mm/yr


def extract_point_timeseries(
    stack_zarr_path: Path | str,
    lon: float,
    lat: float,
    output_csv_path: Path | str,
    output_png_path: Path | str,
    model_params_path: Path | str | None = None,
    stack_crs: str | None = None,
) -> dict:
    """
    Extract nearest-pixel time series and write CSV/PNG.
    """
    stack_zarr_path = Path(stack_zarr_path)
    output_csv_path = Path(output_csv_path)
    output_png_path = Path(output_png_path)
    model_params_path = Path(model_params_path) if model_params_path else None

    if not stack_zarr_path.exists():
        raise FileNotFoundError(f"Stack not found: {stack_zarr_path}")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    output_png_path.parent.mkdir(parents=True, exist_ok=True)

    with xr.open_zarr(stack_zarr_path, consolidated=True) as ds:
        if "displacement" not in ds:
            raise ValueError("Stack does not contain 'displacement'.")

        disp = ds["displacement"]
        coh = ds["coherence"] if "coherence" in ds else None
        crs_wkt = stack_crs
        try:
            if crs_wkt is None:
                crs_wkt = _get_crs_wkt(ds)
        except ValueError:
            if model_params_path is not None:
                crs_wkt = _get_crs_wkt_from_netcdf(model_params_path)

        if crs_wkt is not None:
            x_query, y_query = _project_lonlat_to_xy(lon, lat, crs_wkt)
        elif _looks_like_lonlat_grid(ds):
            # Fallback for lon/lat stacks lacking CRS metadata.
            x_query, y_query = lon, lat
        else:
            raise ValueError(
                "Could not determine stack CRS from Zarr or model params. "
                "Provide model_params_path with spatial_ref metadata or regenerate the stack."
            )

        disp_ts = disp.sel(x=x_query, y=y_query, method="nearest").load()
        coh_ts = coh.sel(x=x_query, y=y_query, method="nearest").load() if coh is not None else None

        x_sel = float(disp_ts["x"].values)
        y_sel = float(disp_ts["y"].values)
        dates = pd.to_datetime(disp_ts["time"].values)
        disp_mm = disp_ts.values * 1000.0
        coh_vals = coh_ts.values if coh_ts is not None else None

    model_mm = None
    rate_mm_yr = None
    if model_params_path is not None:
        model_mm, rate_mm_yr = _load_model_series(model_params_path, x_sel, y_sel, dates)

    df = pd.DataFrame(
        {
            "date": dates,
            "displacement_mm": disp_mm,
            "coherence": coh_vals if coh_vals is not None else np.nan,
        }
    )
    if model_mm is not None:
        df["model_mm"] = model_mm
    df.to_csv(output_csv_path, index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, disp_mm, "o", color="black", ms=3, alpha=0.7, label="Displacement")
    if model_mm is not None:
        ax.plot(dates, model_mm, "-", color="red", lw=1.5, alpha=0.9, label="Model fit")
    ax.set_ylabel("Displacement (mm)")
    ax.set_title(f"Point time series @ lon={lon:.5f}, lat={lat:.5f}")
    ax.grid(True, alpha=0.3)
    subtitle = f"Nearest pixel x={x_sel:.2f}, y={y_sel:.2f}"
    if rate_mm_yr is not None:
        subtitle += f" | model rate={rate_mm_yr:.2f} mm/yr"
    ax.text(0.01, 0.98, subtitle, transform=ax.transAxes, va="top", fontsize=10)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(output_png_path, dpi=150)
    plt.close(fig)

    return {
        "csv": str(output_csv_path),
        "png": str(output_png_path),
        "x": x_sel,
        "y": y_sel,
        "n_samples": int(len(df)),
    }


def _build_parser():
    parser = argparse.ArgumentParser(description="Extract one OPERA DISP point time series from stack Zarr.")
    parser.add_argument("--stack-zarr", default="data/temp/opera_disp/asc_35/20160729_20251221/F09157_F11115/stack_35.zarr")
    parser.add_argument("--model-params", default="results/outputs/disp_opera/asc_35/20160729_20251221/F09157_F11115/model_params_35.nc")
    parser.add_argument("--stack-crs", default="EPSG:32610", help='Optional CRS override (e.g. "EPSG:32610"). Use "" to disable.')
    parser.add_argument("--lon", type=float, required=True, help="WGS84 longitude")
    parser.add_argument("--lat", type=float, required=True, help="WGS84 latitude")
    parser.add_argument("--output-csv", default="results/outputs/disp_opera/asc_35/20160729_20251221/F09157_F11115/time_series/qgis_point.csv")
    parser.add_argument("--output-png", default="results/figures/disp_opera/asc_35/20160729_20251221/F09157_F11115/time_series/qgis_point.png")
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    model_params = None if str(args.model_params).strip() == "" else args.model_params
    stack_crs = None if str(args.stack_crs).strip() == "" else args.stack_crs
    result = extract_point_timeseries(
        stack_zarr_path=args.stack_zarr,
        lon=args.lon,
        lat=args.lat,
        output_csv_path=args.output_csv,
        output_png_path=args.output_png,
        model_params_path=model_params,
        stack_crs=stack_crs,
    )
    print("Saved point time series:")
    for k, v in result.items():
        print(f"{k}={v}")
