"""
Shared reads from project config.yaml (paths, unwrapping, etc.).

Config resolution order (for all functions that accept an optional `path`):
  1. Explicit `path` argument.
  2. CWD / config.yaml  (run scripts from your project directory).
  3. FileNotFoundError  (no fallback to the library source tree).
"""

from __future__ import annotations

import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Union

import yaml

# Module-level resolved path to CWD/config.yaml.
# All workflow scripts import this to find the active project root without
# hard-coding directory names.  Evaluated once at import time (CWD is the
# project root when you run `python3 -m insar_workflow.workflows.*`).
DEFAULT_CONFIG_PATH: Path = Path(os.getcwd()) / "config.yaml"


def _find_cwd_config() -> Optional[Path]:
    """Return CWD/config.yaml if it exists, else None."""
    p = Path(os.getcwd()) / "config.yaml"
    return p if p.exists() else None


def _require_cwd_config() -> Path:
    """Return CWD/config.yaml or raise a clear FileNotFoundError."""
    p = _find_cwd_config()
    if p is None:
        raise FileNotFoundError(
            "No config.yaml found in the current working directory: "
            f"{os.getcwd()}\n"
            "Run your script from the project root that contains config.yaml, "
            "or pass an explicit path to load_project_config(path=...)."
        )
    return p

_DOLPHIN_LEGACY_KEYS = frozenset({"polygon", "paths", "dolphin_strides"})

# icu = ISCE ICU unwrapper (CSLC/Dolphin configs ignore it; unwrap stays off unless method is snaphu).
ALLOWED_UNWRAPPING_METHODS = frozenset({"snaphu", "pdcnf", "none", "icu"})
ISCE_UNWRAPPING_METHODS = frozenset({"snaphu", "icu"})


def load_project_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and return the project config.yaml as a dict.

    Parameters
    ----------
    path:
        Explicit path to a config.yaml.  If omitted, uses CWD/config.yaml.
    """
    p = Path(path) if path is not None else _require_cwd_config()
    with open(p, "r") as f:
        return yaml.safe_load(f)


def get_active_project_root(path: Optional[Path] = None) -> Path:
    """Directory containing the resolved config.yaml.

    Parameters
    ----------
    path:
        Explicit config path.  If omitted, uses CWD/config.yaml.
    """
    if path is not None:
        return Path(path).resolve().parent
    return _require_cwd_config().parent


def resolve_project_path(rel: Union[str, Path]) -> Path:
    """Resolve a path from the active project root (config.yaml uses relative paths)."""
    return (get_active_project_root() / Path(rel)).resolve()


def get_dolphin_config(config_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dolphin section merged with legacy `processing` dolphin-only keys."""
    cfg = config_dict if config_dict is not None else load_project_config()
    dolph = dict(cfg.get("dolphin") or {})
    legacy = cfg.get("processing") or {}
    for k in _DOLPHIN_LEGACY_KEYS:
        if k not in dolph and k in legacy and legacy[k] is not None:
            dolph[k] = legacy[k]
    if "strides" not in dolph:
        dolph["strides"] = dolph.get("dolphin_strides") or legacy.get("dolphin_strides") or {"x": 10, "y": 2}
    dolph.setdefault("date_start", None)
    dolph.setdefault("date_end", None)
    dolph.setdefault("timeseries_correlation_threshold", 0.2)
    return dolph


def get_dolphin_tracks(config_dict: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Derive track labels from dolphin.paths (e.g. '35,42,115' → ['T035', 'T042', 'T115']).
    Used by setup_dolphin.py to split the CSLC file list by track without hardcoding names.
    """
    dolph = get_dolphin_config(config_dict)
    raw = dolph.get("paths")
    if not raw:
        return []
    if isinstance(raw, str):
        nums = [int(p.strip()) for p in raw.split(",") if p.strip()]
    elif isinstance(raw, int):
        nums = [raw]
    else:
        nums = [int(x) for x in raw]
    return [f"T{n:03d}" for n in nums]


def get_dolphin_pdcnf_unwrap_tracks(config_dict: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Relative-orbit labels (e.g. T064) for results/dolphin_{label}/ to receive PD-CNF unwrapped/*.unw.tif
    before MintPy. From dolphin.pdcnf_unwrap_tracks: comma-separated string or YAML list.
    Default: all tracks derived from dolphin.paths.
    """
    dolph = get_dolphin_config(config_dict)
    raw = dolph.get("pdcnf_unwrap_tracks")
    if not raw:
        # Fall back to all configured tracks
        return get_dolphin_tracks(config_dict)
    if isinstance(raw, str):
        return [x.strip() for x in raw.split(",") if x.strip()]
    return [str(x).strip() for x in raw if str(x).strip()]


def get_dolphin_seam_interferogram_dirs(config_dict: Optional[Dict[str, Any]] = None) -> List[Path]:
    """
    Directories containing Dolphin *.int.tif for clean_interferogram_seams.py.
    From dolphin.seam_clean_interferogram_dirs in config; each path is relative to project root.
    """
    dolph = get_dolphin_config(config_dict)
    raw = dolph.get("seam_clean_interferogram_dirs")
    if not raw:
        return [resolve_project_path("results/dolphin_T064/interferograms")]
    out: List[Path] = []
    for item in raw:
        out.append(resolve_project_path(item))
    return out


def get_dolphin_linked_phase_results_parent(config_dict: Optional[Dict[str, Any]] = None) -> Path:
    """Parent of results/dolphin_T* trees for harmonize_linked_phase_grid.py (dolphin.linked_phase_results_parent)."""
    dolph = get_dolphin_config(config_dict)
    rel = dolph.get("linked_phase_results_parent") or "results"
    return resolve_project_path(rel)


def get_dolphin_seam_clean_dry_run(config_dict: Optional[Dict[str, Any]] = None) -> bool:
    """
    If True, clean_interferogram_seams.py only prints stats and does not write GeoTIFFs.
    """
    dolph = get_dolphin_config(config_dict)
    v = dolph.get("seam_clean_dry_run")
    if v is None:
        return True
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("false", "0", "no", "off"):
        return False
    if s in ("true", "1", "yes", "on"):
        return True
    return bool(v)


def get_dolphin_seam_mask_max_ifgs(config_dict: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """
    Max IFGs to read when building seam mask (clean_interferogram_seams.py).
    None = use full stack. Set small (e.g. 24) for fast mask iteration.
    """
    dolph = get_dolphin_config(config_dict)
    v = dolph.get("seam_clean_mask_max_ifgs")
    if v is None or v == "":
        return None
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def get_mintpy_config(config_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return dict((config_dict or load_project_config()).get("mintpy") or {})


def get_alos_config(config_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """ALOS-1 stripmap stack options from ``alos:`` block in config.yaml."""
    cfg = config_dict if config_dict is not None else load_project_config()
    alos = dict(cfg.get("alos") or {})
    alos.setdefault("data_dir", "data/sar/alos")
    alos.setdefault("slc_dir", "data/sar/alos_slc")
    alos.setdefault("work_dir", "results/alos_stack")
    alos.setdefault("mintpy_dir", "results/mintpy_ALOS")
    alos.setdefault("configs_dir", "results/configs")
    alos.setdefault("inventory_csv", "data/raw/alos_inventory.csv")
    alos.setdefault("beam_modes", ["FBS", "FBD"])
    alos.setdefault("parallel_downloads", 2)
    return alos


def get_isce_config(config_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """ISCE stack options: `isce` block plus any non-Dolphin keys from legacy `processing`."""
    cfg = config_dict if config_dict is not None else load_project_config()
    ice = dict(cfg.get("isce") or {})
    legacy = cfg.get("processing") or {}
    for k, v in legacy.items():
        if k in _DOLPHIN_LEGACY_KEYS:
            continue
        ice.setdefault(k, v)
    return ice


def parse_config_date(value: Any) -> Optional[date]:
    """Parse YAML date / ISO string; None if unset."""
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    s = str(value).strip()
    if not s or s.lower() in ("null", "none", "~", ""):
        return None
    try:
        from dateutil.parser import parse as du_parse

        return du_parse(s).date()
    except Exception:
        pass
    for fmt, n in (("%Y-%m-%d", 10), ("%Y%m%d", 8)):
        try:
            return datetime.strptime(s[:n], fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Could not parse config date: {value!r}")


def format_mintpy_network_date(value: Any) -> str:
    """MintPy mintpy.network.startDate / endDate: YYYYMMDD or no."""
    d = parse_config_date(value)
    if d is None:
        return "no"
    return d.strftime("%Y%m%d")


def _granule_date_from_name(path: Union[str, Path]) -> Optional[date]:
    name = Path(path).name
    m = re.search(r"(20\d{2})(\d{2})(\d{2})T", name)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m2 = re.search(r"(20\d{2})(\d{2})(\d{2})", name)
    if m2:
        return date(int(m2.group(1)), int(m2.group(2)), int(m2.group(3)))
    return None


def filter_paths_by_dolphin_dates(
    paths: List[Path],
    date_start: Any,
    date_end: Any,
) -> List[Path]:
    """Keep paths whose granule date (from filename) lies within [start, end] if bounds are set."""
    ds = parse_config_date(date_start)
    de = parse_config_date(date_end)
    if ds is None and de is None:
        return list(paths)
    out: List[Path] = []
    for p in paths:
        gd = _granule_date_from_name(p)
        if gd is None:
            out.append(p)
            continue
        if ds is not None and gd < ds:
            continue
        if de is not None and gd > de:
            continue
        out.append(p)
    return out


def get_dolphin_water_mask_config(config_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """``dolphin.water_mask`` block from project config."""
    return dict(get_dolphin_config(config_dict).get("water_mask") or {})


def sync_mintpy_water_mask_path(
    track_label: str,
    water_mask_h5: Path,
    *,
    config_dict: Optional[Dict[str, Any]] = None,
    configs_dir: Optional[Path] = None,
) -> Optional[str]:
    """
    Set mintpy.load.waterMaskFile (and networkInversion) in mintpy_config_{track}.txt.
    Returns path if updated.
    """
    cdir = configs_dir
    if cdir is None:
        cdir = get_active_project_root() / "results" / "configs"
    cfg_path = cdir / f"mintpy_config_{track_label}.txt"
    if not cfg_path.is_file():
        return None

    replacements = {
        "mintpy.load.waterMaskFile": str(water_mask_h5.resolve()),
        "mintpy.networkInversion.waterMaskFile": str(water_mask_h5.resolve()),
        "mintpy.network.maskFile": str(water_mask_h5.resolve()),
        "mintpy.unwrapError.waterMaskFile": str(water_mask_h5.resolve()),
    }
    lines = cfg_path.read_text().splitlines()
    new_lines: List[str] = []
    seen: set = set()
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else None
        if key and key in replacements:
            new_lines.append(f"{key} = {replacements[key]}")
            seen.add(key)
        else:
            new_lines.append(line)
    for key, val in replacements.items():
        if key not in seen:
            new_lines.append(f"{key} = {val}")
    cfg_path.write_text("\n".join(new_lines) + "\n")
    return str(cfg_path)


def write_mintpy_track_configs(
    config_dict: Optional[Dict[str, Any]] = None,
    configs_dir: Optional[Path] = None,
) -> List[str]:
    """
    Create mintpy_config_{track}.txt for each track in dolphin.paths under the active project.

    GeoTIFF stack: *.unw.tif + .rsc sidecars; geometryGeo.h5 in results/mintpy_{track}/inputs/.
    """
    cfg = config_dict if config_dict is not None else load_project_config()
    root = get_active_project_root()
    dolphin_cfg = get_dolphin_config(cfg)
    mint = get_mintpy_config(cfg)
    wm_cfg = get_dolphin_water_mask_config(cfg)
    cdir = configs_dir or (root / dolphin_cfg.get("configs_dir", "results/configs"))
    cdir.mkdir(parents=True, exist_ok=True)

    def _yes_no(v: Any, default: str) -> str:
        if v is None:
            return default
        if isinstance(v, bool):
            return "yes" if v else "no"
        s = str(v).strip().lower()
        return s if s in ("yes", "no", "auto") else default

    tracks = get_dolphin_tracks(cfg)
    if not tracks:
        return []

    mask_subdir = wm_cfg.get("mintpy_mask_subdir", "mask")
    date_start = mint.get("date_start", dolphin_cfg.get("date_start"))
    date_end = mint.get("date_end", dolphin_cfg.get("date_end"))
    written: List[str] = []

    for track in tracks:
        ddir = (root / f"results/dolphin_{track}").resolve()
        # DEM source for MintPy. Must NOT be <work_dir>/inputs/geometryGeo.h5:
        # MintPy load_data writes its own geometry stack to that exact path (w mode),
        # so a colliding demFile gets truncated before it can be read.
        geo_h5 = ddir / "geometry" / "geometryGeo.h5"
        wm_h5 = ddir / mask_subdir / "waterMask.h5"

        lines = [
            "# Generated by setup_dolphin.py — geocoded Dolphin GeoTIFF stack",
            "mintpy.load.processor = isce",
            f"mintpy.load.unwFile = {ddir}/unwrapped/*.unw.tif",
            f"mintpy.load.corFile = {ddir}/interferograms/*.int.cor.tif",
            f"mintpy.load.connCompFile = {ddir}/unwrapped/*.unw.conncomp.tif",
            f"mintpy.compute.cluster = {mint.get('compute_cluster', 'local')}",
            f"mintpy.compute.numWorker = {mint.get('num_worker', 8)}",
            "mintpy.compute.wetDelay = no",
            f"mintpy.network.coherenceBased = {_yes_no(mint.get('network_coherence_based'), 'no')}",
            f"mintpy.network.minCoherence = {mint.get('network_min_coherence', 0.4)}",
            "mintpy.troposphericDelay.method = no",
            "mintpy.reference.lalo = auto",
            f"mintpy.load.demFile = {geo_h5}",
            "mintpy.load.lookupYFile = auto",
            "mintpy.load.lookupXFile = auto",
            "mintpy.load.incAngleFile = auto",
            "mintpy.load.shadowMaskFile = auto",
        ]
        if wm_h5.is_file():
            lines.extend(
                [
                    f"mintpy.load.waterMaskFile = {wm_h5}",
                    f"mintpy.networkInversion.waterMaskFile = {wm_h5}",
                    f"mintpy.network.maskFile = {wm_h5}",
                    f"mintpy.unwrapError.waterMaskFile = {wm_h5}",
                ]
            )
        else:
            lines.append("mintpy.load.waterMaskFile = auto")

        lines.extend(
            [
                "mintpy.networkInversion.maskDataset = connectComponent",
                "mintpy.networkInversion.minRedundancy = 0.0",
                "mintpy.networkInversion.minTempCoh = 0.0",
                "mintpy.networkInversion.shadowMask = no",
                "mintpy.topographicResidual = no",
                "mintpy.save.kmz = no",
                "mintpy.geocode = no",
                f"mintpy.network.startDate = {format_mintpy_network_date(date_start)}",
                f"mintpy.network.endDate = {format_mintpy_network_date(date_end)}",
                "mintpy.reference.minCoherence = 0.4",
            ]
        )

        out = cdir / f"mintpy_config_{track}.txt"
        out.write_text("\n".join(lines) + "\n")
        written.append(str(out))

    return written


def sync_mintpy_template_configs(
    config_dict: Optional[Dict[str, Any]] = None,
    configs_dir: Optional[Path] = None,
) -> List[str]:
    """
    Update results/configs/mintpy_config_T*.txt from mintpy.* keys (network dates, coherence, compute).
    Returns list of files touched.
    """
    cfg = config_dict if config_dict is not None else load_project_config()
    mint = get_mintpy_config(cfg)
    dolphin_cfg = get_dolphin_config(cfg)
    cdir = configs_dir or (
        get_active_project_root() / dolphin_cfg.get("configs_dir", "results/configs")
    )
    if not cdir.is_dir():
        return []
    touched: List[str] = []
    def _yes_no(v: Any, default: str) -> str:
        if v is None:
            return default
        if isinstance(v, bool):
            return "yes" if v else "no"
        s = str(v).strip().lower()
        return s if s in ("yes", "no", "auto") else default

    replacements = {
        "mintpy.network.startDate": format_mintpy_network_date(mint.get("date_start")),
        "mintpy.network.endDate": format_mintpy_network_date(mint.get("date_end")),
        "mintpy.network.minCoherence": mint.get("network_min_coherence", 0.4),
        "mintpy.network.coherenceBased": _yes_no(mint.get("network_coherence_based"), "no"),
        "mintpy.compute.cluster": str(mint.get("compute_cluster", "local")),
        "mintpy.compute.numWorker": mint.get("num_worker", 8),
    }
    for path in sorted(cdir.glob("mintpy_config_T*.txt")):
        lines = path.read_text().splitlines()
        new_lines: List[str] = []
        seen: set = set()
        for line in lines:
            key = line.split("=", 1)[0].strip() if "=" in line else None
            if key and key in replacements:
                val = replacements[key]
                new_lines.append(f"{key} = {val}")
                seen.add(key)
            else:
                new_lines.append(line)
        for key, val in replacements.items():
            if key not in seen:
                new_lines.append(f"{key} = {val}")
        path.write_text("\n".join(new_lines) + "\n")
        touched.append(str(path))
    return touched


def get_unwrapping_method(config_dict: Optional[Dict[str, Any]] = None) -> str:
    """
    Resolved unwrapping backend: unwrapping.method, then isce/dolphin/processing unwrapper_method.
    Returns lowercase string (not yet validated against ALLOWED_UNWRAPPING_METHODS).
    """
    if config_dict is None:
        config_dict = load_project_config()
    uw = config_dict.get("unwrapping") or {}
    m = uw.get("method")
    if m is not None and str(m).strip() != "":
        return str(m).strip().lower()
    isce = config_dict.get("isce") or {}
    if isce.get("unwrapper_method") is not None and str(isce.get("unwrapper_method")).strip() != "":
        return str(isce["unwrapper_method"]).strip().lower()
    dolph = config_dict.get("dolphin") or {}
    if dolph.get("unwrapper_method") is not None and str(dolph.get("unwrapper_method")).strip() != "":
        return str(dolph["unwrapper_method"]).strip().lower()
    proc = config_dict.get("processing") or {}
    legacy = proc.get("unwrapper_method")
    if legacy is not None and str(legacy).strip() != "":
        return str(legacy).strip().lower()
    return "snaphu"


def validate_unwrapping_method(method: str) -> str:
    m = str(method).strip().lower()
    if m not in ALLOWED_UNWRAPPING_METHODS:
        raise ValueError(
            f"Invalid unwrapping method {method!r}. "
            f"Use one of: {', '.join(sorted(ALLOWED_UNWRAPPING_METHODS))}"
        )
    return m


def require_unwrapping_method(
    allowed: FrozenSet[str],
    *,
    config_dict: Optional[Dict[str, Any]] = None,
    purpose: str = "",
) -> str:
    """
    Call before running an unwrap step. Raises RuntimeError if config method ∉ allowed.
    """
    cfg = config_dict if config_dict is not None else load_project_config()
    m = validate_unwrapping_method(get_unwrapping_method(cfg))
    if m not in allowed:
        msg = (
            f"config.yaml unwrapping.method is {m!r}; this step allows only "
            f"{', '.join(sorted(allowed))}."
        )
        if purpose:
            msg += f" ({purpose})"
        raise RuntimeError(msg)
    return m


def assert_isce_unwrapping_method(config_dict: Optional[Dict[str, Any]] = None) -> str:
    """ISCE stack supports a subset of phase unwrappers; PD-CNF is not one of them."""
    cfg = config_dict if config_dict is not None else load_project_config()
    m = validate_unwrapping_method(get_unwrapping_method(cfg))
    if m not in ISCE_UNWRAPPING_METHODS:
        raise ValueError(
            f"ISCE stack requires unwrapping.method in {sorted(ISCE_UNWRAPPING_METHODS)}; "
            f"got {m!r}. Use CSLC/Dolphin workflow with method pdcnf or snaphu, "
            "or set unwrapping.method to snaphu or icu for ISCE."
        )
    return m
