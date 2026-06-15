"""Path and filename helpers for OPERA DISP-S1 (L3) workflows."""
from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

PathLike = Union[str, os.PathLike[str]]


def parse_opera_disp_filename(filepath: PathLike) -> Tuple[str, str, str]:
    """
    Parse OPERA L3 DISP-S1 NetCDF filename for frame id and reference/secondary timestamps.

    Example:
        OPERA_L3_DISP-S1_IW_F16941_VV_20191225T014950Z_20200417T015031Z_v1.0_20250620T025406Z.nc
    """
    fname = os.path.basename(os.fspath(filepath))
    parts = fname.split("_")
    frame_candidates = [p for p in parts if p.startswith("F") and len(p) == 6]
    if not frame_candidates:
        raise ValueError(f"No frame id (Fxxxxx) in filename: {fname}")
    frame_id = frame_candidates[0]
    dates = [p for p in parts if len(p) == 16 and "T" in p and "Z" in p]
    if len(dates) < 2:
        raise ValueError(f"Could not parse reference/secondary dates in: {fname}")
    return frame_id, dates[0], dates[1]


def pass_direction_from_opera_disp_path(filepath: PathLike) -> Optional[str]:
    """
    Ascending vs descending from secondary acquisition time in the filename (UTC).

    Matches ``process_opera_disp_stack``: **asc** if secondary hour < 12 UTC, else **desc**.
    """
    try:
        _, _, sec = parse_opera_disp_filename(filepath)
        sec_dt = datetime.strptime(sec, "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None
    return "asc" if sec_dt.hour < 12 else "desc"


def normalize_processing_frames(raw: Union[str, Sequence[str], None]) -> Optional[Tuple[str, ...]]:
    """
    Parse ``processing.frame`` (or same-shaped values).

    Returns ``None`` to include **all** burst frames in the AOI.
    Returns a sorted tuple of one or more ``Fxxxxx`` ids when restricting processing/downloads.

    Accepts: ``all``, ``"F09157"``, ``"F09157,F11115"``, YAML list ``[F09157, F11115]``, or a single-element list.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() == "all":
            return None
        if "," in s:
            ids = tuple(sorted({p.strip() for p in s.split(",") if p.strip()}))
            return ids if ids else None
        return (s,)
    if isinstance(raw, (list, tuple, set)):
        ids = tuple(sorted({str(x).strip() for x in raw if str(x).strip()}))
        if not ids:
            return None
        return ids
    return None


def frame_dir_suffix(frames: Optional[Tuple[str, ...]]) -> str:
    """
    Directory segment under each run: ``all`` (no restriction, omit extra folder in path), or
    ``F09157``, or ``F09157_F11115`` for multi-frame runs.
    """
    if frames is None:
        return "all"
    if len(frames) == 1:
        return frames[0]
    return "_".join(frames)


def run_subpath(
    flight_dir: str,
    path_id: str,
    proc_start: date,
    proc_end: date,
    frame_suffix: str,
) -> Path:
    """
    Relative path segment for one stack run (orbit, path, date span, optional frame subset).

    ``frame_suffix`` is from :func:`frame_dir_suffix` (``all`` or ``F09157`` or ``F09157_F11115``).
    """
    seg = f"{flight_dir}_{path_id}"
    dated = f"{proc_start.strftime('%Y%m%d')}_{proc_end.strftime('%Y%m%d')}"
    parts = [seg, dated]
    if frame_suffix != "all":
        parts.append(frame_suffix)
    return Path(*parts)


def resolve_under_base(path_str: str, base: Path | None = None) -> Path:
    """Resolve a config path: absolute paths unchanged; relative paths use *base* (default cwd)."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    base = base or Path.cwd()
    return (base / p).resolve()
