"""ASF search and download helpers for ALOS-1 PALSAR L1.0 granules."""
from __future__ import annotations

import io
import netrc
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

import asf_search as asf
import asf_search.constants as asf_constants
import pandas as pd
import requests
import shapely.wkt

from insar_workflow.utils.project_config import (
    get_active_project_root,
    load_project_config,
    parse_config_date,
)

ALOS_L10_CMR_COLLECTION = "C1206485320-ASF"  # ALOS_PSR_L1.0 @ ASF DAAC
CMR_GRANULE_URL = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"


def get_alos_search_opts(config: Optional[dict] = None) -> dict:
    """Build asf_search options for ALOS-1 from project config."""
    cfg = config or load_project_config()
    alos = cfg.get("alos") or {}
    asf_conf = cfg.get("asf_search_alos") or cfg.get("asf_search", {})

    opts = {
        "platform": "ALOS",
        "processingLevel": alos.get("processing_level", "L1.0"),
        "start": alos.get("date_start") or asf_conf.get("start", "2006-01-01T00:00:00Z"),
        "end": alos.get("date_end") or asf_conf.get("end", "2011-12-31T23:59:59Z"),
        "intersectsWith": alos.get("polygon") or asf_conf.get("polygon"),
    }
    if not opts["intersectsWith"]:
        raise ValueError("ALOS search requires alos.polygon or asf_search_alos.polygon")

    flight = alos.get("flight_direction") or asf_conf.get("flightDirection")
    if flight:
        opts["flightDirection"] = flight

    paths = alos.get("paths")
    if paths:
        if isinstance(paths, str):
            opts["relativeOrbit"] = [int(p.strip()) for p in paths.split(",") if p.strip()]
        elif isinstance(paths, int):
            opts["relativeOrbit"] = [paths]
        else:
            opts["relativeOrbit"] = [int(p) for p in paths]

    return opts


def _beam_modes(config: Optional[dict] = None) -> list[str]:
    cfg = config or load_project_config()
    alos = cfg.get("alos") or {}
    raw = alos.get("beam_modes", ["FBS", "FBD"])
    if isinstance(raw, str):
        return [b.strip() for b in raw.split(",") if b.strip()]
    return list(raw)


def _wkt_bbox(wkt: str) -> str:
    """Return CMR ``bounding_box`` string (W,S,E,N) from a WKT polygon."""
    poly = shapely.wkt.loads(wkt)
    minx, miny, maxx, maxy = poly.bounds
    return "%f,%f,%f,%f" % (minx, miny, maxx, maxy)


def _cmr_spatial_params(opts: dict) -> dict:
    """Build CMR spatial filter — bbox is faster and more reliable than polygon."""
    wkt = opts.get("intersectsWith", "")
    if wkt.upper().startswith("POLYGON"):
        return {"bounding_box": _wkt_bbox(wkt)}
    if wkt.upper().startswith("POINT"):
        coords = wkt[wkt.index("(") + 1 : wkt.index(")")].strip().split()
        lon, lat = coords[0].split()
        return {"point": "%s,%s" % (lon, lat)}
    return {"polygon": wkt}


def _attr_map(umm: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in umm.get("AdditionalAttributes") or []:
        vals = item.get("Values") or []
        if vals:
            out[item["Name"]] = str(vals[0])
    return out


def _search_via_cmr(opts: dict, beam: str, *, page_size: int = 2000) -> list[dict]:
    """Query CMR directly for ALOS-1 L1.0 (works when ASF param API times out)."""
    params = {
        "collection_concept_id": ALOS_L10_CMR_COLLECTION,
        "temporal": "%s,%s" % (opts["start"][:10], opts["end"][:10]),
        "page_size": page_size,
    }
    params.update(_cmr_spatial_params(opts))

    rows: list[dict] = []
    page = 1
    while True:
        params["page_num"] = page
        resp = requests.get(CMR_GRANULE_URL, params=params, timeout=180)
        resp.raise_for_status()
        items = resp.json().get("items") or []
        if not items:
            break
        for item in items:
            umm = item["umm"]
            attrs = _attr_map(umm)
            bm = attrs.get("BEAM_MODE_TYPE") or attrs.get("BEAM_MODE", "")
            if bm and bm != beam:
                continue
            path = attrs.get("PATH_NUMBER")
            rel_orbit = opts.get("relativeOrbit")
            if rel_orbit and path:
                wanted = rel_orbit if isinstance(rel_orbit, list) else [rel_orbit]
                if int(path) not in [int(p) for p in wanted]:
                    continue
            flight = opts.get("flightDirection")
            if flight:
                asc_desc = attrs.get("ASCENDING_DESCENDING", "")
                if asc_desc and flight.upper() not in asc_desc.upper():
                    continue
            url = None
            for link in umm.get("RelatedUrls") or []:
                if link.get("Type") == "GET DATA" and "datapool.asf.alaska.edu" in link.get("URL", ""):
                    url = link["URL"]
                    break
            if not url:
                continue
            native = item["meta"]["native-id"]
            t0 = umm["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"]
            size_mb = 0.0
            dg = umm.get("DataGranule") or {}
            for info in dg.get("ArchiveAndDistributionInformation") or []:
                if info.get("SizeUnit") == "MB":
                    size_mb = float(info.get("Size", 0))
            rows.append({
                "sceneName": native,
                "startTime": t0,
                "pathNumber": int(path) if path else None,
                "flightDirection": attrs.get("ASCENDING_DESCENDING"),
                "beamModeType": bm,
                "bytes": size_mb * 1024 * 1024,
                "url": url,
                "fileName": native + ".zip",
            })
        if len(items) < page_size:
            break
        page += 1
    return rows


def _search_via_rest(opts: dict, beam: str, max_retries: int = 3) -> list[dict]:
    """Fallback when CMR/asf_search times out — ASF param API (CSV)."""
    params = {
        "platform": opts.get("platform", "ALOS"),
        "processingLevel": opts.get("processingLevel", "L1.0"),
        "beamMode": beam,
        "start": opts["start"][:10],
        "end": opts["end"][:10],
        "intersectsWith": opts["intersectsWith"],
        "output": "csv",
    }
    if opts.get("flightDirection"):
        params["flightDirection"] = opts["flightDirection"]
    if opts.get("relativeOrbit"):
        ro = opts["relativeOrbit"]
        params["relativeOrbit"] = ro[0] if isinstance(ro, list) else ro
    url = "https://api.daac.asf.alaska.edu/services/search/param?" + urlencode(params)
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=90)
            resp.raise_for_status()
            if resp.text.strip().startswith("{"):
                raise RuntimeError(resp.text[:200])
            df = pd.read_csv(io.StringIO(resp.text))
            if df.empty:
                return []
            rows = []
            for _, row in df.iterrows():
                rows.append({
                    "sceneName": row.get("Granule Name") or row.get("Scene Name"),
                    "startTime": row.get("Acquisition Date") or row.get("Start Time"),
                    "pathNumber": row.get("Path Number") or row.get("Path"),
                    "flightDirection": row.get("Flight Direction"),
                    "beamModeType": row.get("Beam Mode") or row.get("Beam Mode Type"),
                    "bytes": float(row.get("Size (MB)", 0)) * 1024 * 1024,
                    "url": row.get("URL") or row.get("Download URL"),
                    "fileName": (row.get("Granule Name") or "") + ".zip",
                })
            return rows
        except Exception as exc:
            if attempt >= max_retries - 1:
                raise
            wait = 5 * (attempt + 1)
            print("ASF REST search retry in %ds: %s" % (wait, exc))
            time.sleep(wait)
    return []


def search_alos(config: Optional[dict] = None, cmr_timeout: int = 180) -> list:
    """Search ASF for ALOS-1 L1.0; queries each beam mode separately (CMR constraint)."""
    cfg = config or load_project_config()
    alos = cfg.get("alos") or {}
    prefer_cmr = bool(alos.get("search_use_cmr", True))
    prefer_rest = bool(alos.get("search_use_rest_api", False))
    asf_constants.INTERNAL.CMR_TIMEOUT = cmr_timeout
    base = get_alos_search_opts(config)
    seen: set[str] = set()
    out: list = []

    for beam in _beam_modes(config):
        opts = dict(base)
        opts["beamMode"] = beam
        results = []
        if prefer_cmr:
            try:
                print("CMR search (%s, path=%s) ..." % (
                    beam, opts.get("relativeOrbit", "any")), flush=True)
                results = [_PropsProduct(p) for p in _search_via_cmr(opts, beam)]
            except Exception as exc:
                print("CMR search failed (%s)" % exc, flush=True)
        if not results and prefer_rest:
            try:
                results = [_PropsProduct(p) for p in _search_via_rest(opts, beam)]
            except Exception as exc:
                print("REST search failed (%s); trying asf_search" % exc, flush=True)
        if not results:
            try:
                results = asf.search(**opts)
            except Exception as exc:
                print("asf_search failed (%s); retrying REST" % exc, flush=True)
                results = [_PropsProduct(p) for p in _search_via_rest(opts, beam)]
        for r in results:
            p = r.properties if hasattr(r, "properties") else r
            sn = p.get("sceneName") or p.get("fileID")
            if sn in seen:
                continue
            seen.add(sn)
            out.append(r if hasattr(r, "properties") else _PropsProduct(p))
    out.sort(key=lambda r: r.properties.get("startTime", ""))
    return out


class _PropsProduct:
    """Minimal stand-in for asf_search.ASFProduct."""

    def __init__(self, props: dict):
        self.properties = props


def results_to_dataframe(results: list) -> pd.DataFrame:
    rows = []
    for r in results:
        p = r.properties
        rows.append({
            "Granule Name": p.get("sceneName") or p.get("fileID"),
            "Acquisition Date": p.get("startTime"),
            "Path": p.get("pathNumber"),
            "Flight Direction": p.get("flightDirection"),
            "Beam Mode": p.get("beamModeType"),
            "Size (MB)": float(p.get("bytes", 0)) / (1024 * 1024),
            "URL": p.get("url"),
        })
    return pd.DataFrame(rows)


def write_inventory(results: list, path: Path) -> pd.DataFrame:
    df = results_to_dataframe(results)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _earthdata_session() -> asf.ASFSession:
    session = asf.ASFSession()
    try:
        info = netrc.netrc().authenticators("urs.earthdata.nasa.gov")
        if info:
            session.auth = (info[0], info[2])
    except Exception:
        pass
    return session


def _download_one(url: str, folder: Path, filename: str, session: asf.ASFSession,
                  max_retries: int = 5) -> None:
    from asf_search.download import download_url
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / filename
    if target.is_file() and target.stat().st_size > 0:
        return
    for attempt in range(max_retries):
        try:
            download_url(url=url, path=str(folder), filename=filename, session=session)
            return
        except Exception as exc:
            if attempt >= max_retries - 1:
                raise
            wait = (2 ** attempt) + random.uniform(0, 1)
            print("Retry %s in %.1fs: %s" % (filename, wait, exc))
            time.sleep(wait)


def _download_from_inventory(path: Path, download_dir: Path, n_workers: int,
                             date_start: Any, date_end: Any) -> list[Path]:
    df = pd.read_csv(path)
    session = _earthdata_session()
    download_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for _, row in df.iterrows():
        url = row["URL"]
        name = row.get("Granule Name") or row.get("fileName")
        if not str(name).endswith(".zip"):
            name = str(name) + ".zip"
        gd = parse_config_date(str(row["Acquisition Date"])[:10])
        ds, de = parse_config_date(date_start), parse_config_date(date_end)
        if gd and ds and gd < ds:
            continue
        if gd and de and gd > de:
            continue
        tasks.append((url, download_dir, name, session))
    print("Downloading %d granules from inventory ..." % len(tasks))
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futures = [pool.submit(_download_one, u, d, n, s) for u, d, n, s in tasks]
        for fut in futures:
            fut.result()
    return sorted(download_dir.glob("*.zip"))
