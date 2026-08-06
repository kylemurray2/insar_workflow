#!/usr/bin/env python3
"""
Per-granule REMOTE point/window extraction for OPERA DISP-S1 — no bulk download.

Why this exists next to ``download_opera_disp.py`` + ``process_opera_disp_stack.py``:
those two assume you want the full displacement field and are willing to pay for
~300-400 MB/granule (and 10s-100s of GB/frame) of local storage and a Zarr build.
If you only need a displacement time series at a handful of points (GNSS
validation, a few wells, a subsidence bowl), you can skip local storage almost
entirely: each granule is opened directly over HTTP with ranged reads, so
h5netcdf only pulls the chunks under your points/windows, and disk usage stays
proportional to the checkpoint CSV, not to frame size or granule count.

Two extraction modes, both windowed-capable via ``--window``:
  * ``--window 0``   nearest single pixel (fast, but noisy — see below).
  * ``--window N>0`` an odd (2N+1)x(2N+1)-pixel box per granule per point, kept to
    ``recommended_mask == 1`` pixels and reduced with a robust median (falls back
    to all-finite pixels if too few pass the mask).

Use a window. This module started as a single-pixel extraction and was
generalized after that version failed validation against GNSS on a real
project (Salinas Valley coastal groundwater pilot, frame F09156): nearest-pixel
scored 7.4 mm/yr RMSE against MIDAS GNSS truth of ~1 mm/yr. A 17x17-pixel
(window=8, ~510 m), coherence-masked median dropped that to 5.7-6.9 mm/yr
depending on what per-epoch correction was layered on top — better, but still
short of a 2 mm/yr gate in that case. In other words: windowing helps
meaningfully but is not on its own a substitute for a proper reference-point
tie, tropospheric correction, and full SBAS/time-series inversion (e.g.
MintPy) if you need InSAR-grade absolute velocities. Treat this module's
output as a fast, honest screening estimate, not a finished VLM product —
always validate against independent truth (GNSS, leveling) before trusting it.

Auth
----
Byte-range GETs need a bearer token good against the ASF/Earthdata data pool.
This module gets one via ``earthaccess.login(strategy="netrc")`` (same
``~/.netrc`` credentials asf_search already needs). ``asf_search.ASFSession``
(used for bulk downloads elsewhere in this workflow) has not been verified
against manual ``Range:`` headers, so this pulls in ``earthaccess`` as a
narrowly-scoped extra dependency just for the token — it is not used for
search or download here.

Points file
-----------
CSV with columns ``name,lon,lat`` and an optional ``reference_vel_mm_yr`` column
(e.g. GNSS/MIDAS vertical rates) — if present, extracted velocities are scored
against it (RMSE, bias) after a LOS->vertical conversion.

Usage
-----
    python3 -m insar_workflow.workflows.disp_opera.extract_points_remote \\
        --config config_disp.yaml --points-csv points.csv --window 8

Outputs (under ``remote_extraction.output_dir`` / ``processing.output_dir``):
    <run>/remote_checkpoint.csv   per-granule, per-point raw LOS values (resumable)
    <run>/remote_points.csv       reference-chained cumulative LOS per point
    <run>/remote_results.json     velocities, optional validation, run metadata
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyproj
import requests
import xarray as xr
from scipy import stats

from insar_workflow.utils.opera_disp_paths import (
    normalize_processing_frames,
    parse_opera_disp_filename,
    resolve_under_base,
)
from insar_workflow.workflows.disp_opera.download_opera_disp import (
    load_config,
    search_disp_products,
)

DEFAULT_WINDOW_PX = 8          # half-width; (2*8+1)^2 = 17x17 px window
DEFAULT_MIN_GOOD_PX = 5
DEFAULT_MASK_VAR = "recommended_mask"
DEFAULT_INCIDENCE_DEG = 37.0   # Sentinel-1 IW mid-swath approximation; override if you
                                # have a per-pixel local_incidence_angle layer for the frame.
DEFAULT_REFRESH_EVERY = 25     # re-login this often; URS bearer tokens last ~1 hr


class RangeReader(io.RawIOBase):
    """Seekable file-like object backed by HTTP range GETs with an Earthdata bearer token."""

    def __init__(self, url: str, token: str, timeout: int = 180):
        self.url = url
        self._headers = {"Authorization": f"Bearer {token}"}
        self._timeout = timeout
        self.pos = 0
        self.session = requests.Session()
        head = self.session.get(
            url, headers={**self._headers, "Range": "bytes=0-0"},
            timeout=60, allow_redirects=True,
        )
        head.raise_for_status()
        self.size = int(head.headers["Content-Range"].split("/")[1])

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        r = self.session.get(
            self.url,
            headers={**self._headers, "Range": f"bytes={self.pos}-{self.pos + n - 1}"},
            timeout=self._timeout, allow_redirects=True,
        )
        r.raise_for_status()
        data = r.content
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_dataset(url: str, token: str, buffer_size: int = 4 * 1024 * 1024) -> xr.Dataset:
    """Open a DISP-S1 NetCDF granule over HTTP without downloading it."""
    return xr.open_dataset(
        io.BufferedReader(RangeReader(url, token), buffer_size=buffer_size),
        engine="h5netcdf",
    )


def get_bearer_token() -> str:
    import earthaccess

    auth = earthaccess.login(strategy="netrc")
    return auth.token["access_token"]


def load_points(points_csv) -> pd.DataFrame:
    df = pd.read_csv(points_csv)
    missing = {"name", "lon", "lat"} - set(df.columns)
    if missing:
        raise ValueError(f"points CSV missing required column(s): {sorted(missing)}")
    return df


def window_extract(
    ds: xr.Dataset,
    disp: xr.DataArray,
    xs: np.ndarray,
    ys: np.ndarray,
    px: float,
    py: float,
    window: int,
    min_good: int,
    mask_var: Optional[str],
) -> tuple[float, int]:
    """
    Robust-median displacement in a (2*window+1)^2-pixel box around (px, py), in the
    granule's native projected coordinates. ``window=0`` -> nearest single pixel.
    Returns (value, n_pixels_used); value is NaN if the point is off-grid or no
    pixel survives the coherence mask / finite check.
    """
    if not (xs.min() <= px <= xs.max() and ys.min() <= py <= ys.max()):
        return np.nan, 0
    ix = int(np.argmin(np.abs(xs - px)))
    iy = int(np.argmin(np.abs(ys - py)))
    if window <= 0:
        v = float(disp.isel(y=iy, x=ix).values)
        if mask_var is not None and mask_var in ds:
            if float(ds[mask_var].isel(y=iy, x=ix).values) == 0:
                return np.nan, 0
        return v, 1

    y0, y1 = max(0, iy - window), min(len(ys), iy + window + 1)
    x0, x1 = max(0, ix - window), min(len(xs), ix + window + 1)
    d = disp.isel(y=slice(y0, y1), x=slice(x0, x1)).values.astype(float)
    good = np.isfinite(d)
    if mask_var is not None and mask_var in ds:
        m = ds[mask_var].isel(y=slice(y0, y1), x=slice(x0, x1)).values
        masked = good & (m == 1)
        if masked.sum() >= min_good:
            good = masked
        # else: fall back to the plain finite mask (coherence layer too sparse here)
    if good.sum() < min_good:
        return np.nan, int(good.sum())
    return float(np.median(d[good])), int(good.sum())


def _dataset_crs_wkt(ds: xr.Dataset) -> str:
    """CRS WKT lookup, same priority order as qgis_point_timeseries._get_crs_wkt."""
    if "displacement" in ds and "crs_wkt" in ds["displacement"].attrs:
        return ds["displacement"].attrs["crs_wkt"]
    if "spatial_ref" in ds:
        attrs = ds["spatial_ref"].attrs
        if "crs_wkt" in attrs:
            return attrs["crs_wkt"]
        if "spatial_ref" in attrs:
            return attrs["spatial_ref"]
    raise ValueError("Could not find CRS WKT in DISP-S1 granule.")


def _granule_urls(config: dict, frame: Optional[str], max_granules: Optional[int]) -> list[str]:
    products = search_disp_products(config)
    frame_ids = normalize_processing_frames(frame) if frame else None
    if frame_ids:
        products = [
            p for p in products
            if any(f"_{fid}_" in (p.properties.get("url") or "") for fid in frame_ids)
        ]
    urls = [p.properties["url"] for p in products if p.properties.get("url")]

    def _sec_date(u):
        try:
            return parse_opera_disp_filename(u)[2]
        except ValueError:
            return ""

    urls = sorted(urls, key=_sec_date)
    if max_granules:
        urls = urls[:max_granules]
    return urls


def extract(
    config: dict,
    points_csv,
    out_dir,
    window: int = DEFAULT_WINDOW_PX,
    min_good: int = DEFAULT_MIN_GOOD_PX,
    mask_var: str = DEFAULT_MASK_VAR,
    frame: Optional[str] = None,
    max_granules: Optional[int] = None,
    refresh_every: int = DEFAULT_REFRESH_EVERY,
) -> Path:
    """Run the resumable per-granule extraction loop; returns the checkpoint CSV path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "remote_checkpoint.csv"

    pts = load_points(points_csv)
    names = list(pts["name"])
    fieldnames = ["url", "ref", "sec"] + names

    print("Searching ASF for DISP-S1 granules...")
    urls = _granule_urls(config, frame, max_granules)
    print(f"{len(urls)} granule(s) to extract.")

    done_urls = set()
    if ckpt_path.exists():
        done_urls = set(pd.read_csv(ckpt_path)["url"])
        print(f"resuming: {len(done_urls)} granule(s) already checkpointed", flush=True)
    else:
        pd.DataFrame(columns=fieldnames).to_csv(ckpt_path, index=False)

    token = get_bearer_token()
    n_since_refresh = 0
    for i, url in enumerate(urls):
        if url in done_urls:
            continue
        if n_since_refresh >= refresh_every:
            try:
                token = get_bearer_token()
                print(f"  [refreshed bearer token at granule {i}]", flush=True)
            except Exception:
                print("  [token refresh failed, continuing with existing token]", flush=True)
            n_since_refresh = 0
        try:
            ds = open_remote_dataset(url, token)
            xs = ds["x"].values
            ys = ds["y"].values
            crs_wkt = _dataset_crs_wkt(ds)
            transformer = pyproj.Transformer.from_crs("EPSG:4326", crs_wkt, always_xy=True)
            sec = pd.to_datetime(ds["time"].values[0])
            ref = pd.to_datetime(ds["reference_time"].values[0]) if "reference_time" in ds else pd.NaT
            disp = ds["displacement"]
            rec = {"url": url, "ref": ref, "sec": sec}
            for row in pts.itertuples():
                px, py = transformer.transform(row.lon, row.lat)
                v, _ = window_extract(ds, disp, xs, ys, px, py, window, min_good, mask_var)
                rec[row.name] = v
            ds.close()
            pd.DataFrame([rec]).to_csv(ckpt_path, mode="a", header=False, index=False)
            n_since_refresh += 1
            if i % 10 == 0:
                print(f"  granule {i}/{len(urls)} sec={sec.date() if pd.notna(sec) else '?'}", flush=True)
        except Exception:
            print(f"  skip granule {i} ({url.split('/')[-1][:50]}):", flush=True)
            traceback.print_exc()

    return ckpt_path


def chain_reference_resets(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """
    DISP-S1 mini-stacks reset their reference epoch periodically; carry a per-point
    cumulative offset forward across resets so the series is continuous rather than
    discontinuous at each reset.
    """
    for name in names:
        cum, offset, cur_ref, last = [], 0.0, None, 0.0
        for _, r in df.iterrows():
            val = r[name]
            if cur_ref is None:
                cur_ref = r["ref"]
            elif r["ref"] != cur_ref:
                offset = last
                cur_ref = r["ref"]
            last = offset + (val if pd.notna(val) else last - offset)
            cum.append(last if pd.notna(val) else np.nan)
        df[name + "_cum"] = cum
    return df


def fit_velocities(df: pd.DataFrame, names: list[str], incidence_deg: float) -> dict:
    """Robust (Theil-Sen) LOS velocity per point, plus a fixed-incidence LOS->vertical."""
    t0 = df["sec"].min()
    t_yr = (df["sec"] - t0).dt.days.values / 365.25
    los_up = float(np.cos(np.radians(incidence_deg)))
    out = {}
    for name in names:
        y = df[name + "_cum"].values.astype(float)
        m = np.isfinite(y)
        if m.sum() < 10:
            continue
        slope = stats.theilslopes(y[m], t_yr[m])[0]
        los_vel_mm_yr = slope * 1000.0
        out[name] = {
            "los_vel_mm_yr": round(los_vel_mm_yr, 2),
            "incidence_deg": incidence_deg,
            "vertical_vel_mm_yr": round(los_vel_mm_yr / los_up, 2),
            "n_epochs": int(m.sum()),
        }
    return out


def validate_against_reference(pts: pd.DataFrame, velocities: dict) -> Optional[dict]:
    if "reference_vel_mm_yr" not in pts.columns:
        return None
    rows = []
    for row in pts.itertuples():
        name = getattr(row, "name")
        ref_v = getattr(row, "reference_vel_mm_yr")
        if name in velocities and pd.notna(ref_v):
            rows.append({
                "name": name,
                "extracted_vertical_vel_mm_yr": velocities[name]["vertical_vel_mm_yr"],
                "reference_vel_mm_yr": ref_v,
            })
    if len(rows) < 2:
        return None
    vdf = pd.DataFrame(rows)
    resid = vdf["extracted_vertical_vel_mm_yr"] - vdf["reference_vel_mm_yr"]
    return {
        "n": int(len(vdf)),
        "rmse_mm_yr": round(float(np.sqrt((resid**2).mean())), 2),
        "bias_mm_yr": round(float(resid.mean()), 2),
        "pairs": vdf.to_dict("records"),
    }


def process(ckpt_path: Path, points_csv, out_dir, incidence_deg: float) -> dict:
    """Reference-chain the checkpoint, fit velocities, optionally validate. Writes outputs."""
    out_dir = Path(out_dir)
    pts = load_points(points_csv)
    names = list(pts["name"])

    ck = pd.read_csv(ckpt_path, parse_dates=["ref", "sec"])
    df = ck.drop(columns=["url"]).dropna(subset=["sec"]).sort_values("sec").reset_index(drop=True)
    df = chain_reference_resets(df, names)
    df.to_csv(out_dir / "remote_points.csv", index=False)

    velocities = fit_velocities(df, names, incidence_deg)
    validation = validate_against_reference(pts, velocities)

    result = {
        "n_granules": int(len(df)),
        "period": [str(df["sec"].min().date()), str(df["sec"].max().date())] if len(df) else None,
        "points": velocities,
    }
    if validation is not None:
        result["validation"] = validation

    with open(out_dir / "remote_results.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


def _build_parser():
    p = argparse.ArgumentParser(
        description="Per-granule remote point/window extraction for OPERA DISP-S1 (no bulk download)."
    )
    p.add_argument("--config", default="config_disp.yaml", help="Path to config_disp.yaml")
    p.add_argument("--points-csv", required=True, help="CSV with name,lon,lat[,reference_vel_mm_yr]")
    p.add_argument("--out-dir", default=None,
                   help="Output dir (default: <processing.output_dir>/remote_extraction)")
    p.add_argument("--window", type=int, default=DEFAULT_WINDOW_PX,
                   help="Half-width in pixels of the extraction window (0 = nearest single pixel)")
    p.add_argument("--min-good", type=int, default=DEFAULT_MIN_GOOD_PX,
                   help="Minimum coherent pixels required in a window before falling back/failing")
    p.add_argument("--mask-var", default=DEFAULT_MASK_VAR,
                   help='DISP-S1 quality-mask variable to apply (set "" to disable masking)')
    p.add_argument("--incidence-deg", type=float, default=DEFAULT_INCIDENCE_DEG,
                   help="Fixed incidence angle (deg) for LOS->vertical; override per-frame as needed")
    p.add_argument("--frame", default=None, help="Restrict to one or more Fxxxxx frame ids")
    p.add_argument("--max-granules", type=int, default=None, help="Cap granule count (speed testing)")
    p.add_argument("--refresh-every", type=int, default=DEFAULT_REFRESH_EVERY,
                   help="Re-login (refresh bearer token) after this many granules")
    return p


def main():
    args = _build_parser().parse_args()
    config = load_config(args.config)

    out_dir = args.out_dir
    if out_dir is None:
        base = (config.get("processing") or {}).get("output_dir", "results/outputs/disp_opera")
        out_dir = resolve_under_base(base) / "remote_extraction"
    out_dir = Path(out_dir)

    mask_var = args.mask_var if args.mask_var else None

    try:
        ckpt_path = extract(
            config, args.points_csv, out_dir,
            window=args.window, min_good=args.min_good, mask_var=mask_var,
            frame=args.frame, max_granules=args.max_granules,
            refresh_every=args.refresh_every,
        )
        result = process(ckpt_path, args.points_csv, out_dir, args.incidence_deg)
        print(json.dumps(result, indent=2))
        print(f"\nWrote {out_dir}/remote_points.csv and {out_dir}/remote_results.json")
    except Exception:
        print("FATAL — top-level exception:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
