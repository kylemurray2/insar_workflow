"""
I/O helpers for Dolphin-format interferograms and coherence maps.

Reads .int.tif (complex64), .int.cor.tif (float16 coherence), .unw.tif (float32)
from Dolphin track directories.  Writes unwrapped GeoTIFFs in MintPy-compatible
format (float32, tiled, LZW-compressed).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import from_bounds


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class IfgPair:
    """Metadata for a single interferogram pair."""
    name: str               # e.g. "20190610_20190716"
    int_path: str            # path to .int.tif  (complex64 wrapped)
    cor_path: str            # path to .int.cor.tif  (float16 coherence)
    snaphu_path: Optional[str] = None  # path to SNAPHU .unw.tif if available


# ---------------------------------------------------------------------------
# Pair discovery
# ---------------------------------------------------------------------------

def discover_pairs(
    dolphin_dir: str,
    snaphu_dir: Optional[str] = None,
) -> List[IfgPair]:
    """
    Discover interferogram pairs from a Dolphin results directory.

    Parameters
    ----------
    dolphin_dir : str
        Path to the Dolphin track directory (contains interferograms/).
    snaphu_dir : str, optional
        Path to a directory with SNAPHU .unw.tif files for comparison.

    Returns
    -------
    list of IfgPair
    """
    ifg_dir = os.path.join(dolphin_dir, "interferograms")
    if not os.path.isdir(ifg_dir):
        raise FileNotFoundError(f"Interferogram directory not found: {ifg_dir}")

    # Collect unique pair names from .int.tif files
    int_files = sorted(f for f in os.listdir(ifg_dir) if f.endswith(".int.tif"))
    pairs = []
    for int_file in int_files:
        name = int_file.replace(".int.tif", "")
        int_path = os.path.join(ifg_dir, int_file)
        cor_path = os.path.join(ifg_dir, f"{name}.int.cor.tif")
        if not os.path.isfile(cor_path):
            continue

        snaphu_path = None
        if snaphu_dir:
            sp = os.path.join(snaphu_dir, f"{name}.unw.tif")
            if os.path.isfile(sp):
                snaphu_path = sp

        pairs.append(IfgPair(
            name=name,
            int_path=int_path,
            cor_path=cor_path,
            snaphu_path=snaphu_path,
        ))

    return pairs


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_wrapped_phase(path: str) -> np.ndarray:
    """
    Load wrapped phase from a Dolphin .int.tif (complex64 → angle).

    Returns
    -------
    phase : ndarray (M, N) float32, values in [-pi, pi]
    """
    with rasterio.open(path) as ds:
        cpx = ds.read(1)  # complex64
    return np.angle(cpx).astype(np.float32)


def load_coherence(path: str) -> np.ndarray:
    """
    Load coherence from a Dolphin .int.cor.tif.

    Returns
    -------
    coherence : ndarray (M, N) float32, values in [0, 1]
    """
    with rasterio.open(path) as ds:
        coh = ds.read(1).astype(np.float32)
    return np.clip(coh, 0.0, 1.0)


def load_snaphu_unwrapped(path: str) -> np.ndarray:
    """
    Load SNAPHU unwrapped phase from .unw.tif.

    Returns
    -------
    unwrapped : ndarray (M, N) float32
    """
    with rasterio.open(path) as ds:
        return ds.read(1).astype(np.float32)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def save_unwrapped(
    path: str,
    unwrapped: np.ndarray,
    meta: Optional[dict] = None,
) -> None:
    """
    Save unwrapped phase as a GeoTIFF compatible with MintPy/Dolphin.

    Parameters
    ----------
    path : str
        Output file path (.unw.tif).
    unwrapped : ndarray (M, N) float32
        Unwrapped phase in radians.
    meta : dict, optional
        Rasterio profile overrides (crs, transform, etc.).
    """
    M, N = unwrapped.shape
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": N,
        "height": M,
        "count": 1,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    if meta:
        profile.update(meta)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(unwrapped.astype(np.float32), 1)
