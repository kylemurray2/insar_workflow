"""Helpers for ISCE stripmap ALOS geometry consistency."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from osgeo import gdal

from insar_workflow.processing.landcover_water_mask import (
    parse_water_classes,
    write_radar_geometry_landcover_water_mask,
)
from insar_workflow.utils.project_config import get_dolphin_water_mask_config


def _gdal_open_path(path: Path) -> Path:
    """Prefer ``*.vrt`` when present — raw ENVI may have stale ``.rsc`` dimensions."""
    vrt = Path(str(path) + ".vrt")
    return vrt if vrt.is_file() else path


def _gdal_size(path: Path) -> tuple[int, int] | None:
    ds = gdal.Open(str(_gdal_open_path(path)))
    if ds is None:
        return None
    return ds.RasterYSize, ds.RasterXSize


def _xml_size(path: Path) -> tuple[int, int] | None:
    xml = Path(str(path) + ".xml")
    if not xml.is_file():
        return None
    text = xml.read_text()
    length = re.search(r"<property name=\"length\">\s*<value>(\d+)</value>", text)
    width = re.search(r"<property name=\"width\">\s*<value>(\d+)</value>", text)
    if not length or not width:
        return None
    return int(length.group(1)), int(width.group(1))


def sync_geom_isce_xml(geom_dir: Path) -> None:
    """Regenerate ISCE .xml sidecars when GDAL raster size != metadata size."""
    from isce.applications.gdal2isce_xml import gdal2isce_xml

    bases = ["hgt", "incLocal", "lat", "lon", "los", "shadowMask", "waterMask"]
    for base in bases:
        rdr = geom_dir / ("%s.rdr" % base)
        if not rdr.is_file():
            continue
        gdal_shape = _gdal_size(rdr)
        xml_shape = _xml_size(rdr)
        if gdal_shape is None:
            continue
        if xml_shape == gdal_shape:
            continue
        vrt = Path(str(rdr) + ".vrt")
        if not vrt.is_file() or _gdal_size(vrt) != gdal_shape:
            ds = gdal.Open(str(rdr))
            gdal.Translate(str(vrt), ds, format="VRT")
        gdal2isce_xml(str(vrt))
        print("Synced ISCE xml for %s (%s -> xml %s)" % (rdr.name, gdal_shape, gdal_shape))


def strip_create_water_mask(config_path: Path) -> bool:
    """Remove createWaterMask from an ISCE stripmap config file."""
    if not config_path.is_file():
        return False
    lines = config_path.read_text().splitlines()
    out: list[str] = []
    skip = False
    changed = False
    for line in lines:
        if line.strip().startswith("createWaterMask"):
            skip = True
            changed = True
            continue
        if skip:
            if line.startswith("[Function-"):
                skip = False
                out.append(line)
            continue
        out.append(line)
    if changed:
        config_path.write_text("\n".join(out) + "\n")
        print("Removed createWaterMask from %s" % config_path)
    return changed


def strip_create_water_mask_in_configs(configs_dir: Path) -> None:
    for cfg in sorted(configs_dir.glob("config_reference_*")):
        strip_create_water_mask(cfg)


def sync_geom_roipac_rsc(geom_dir: Path, *, names: Sequence[str] | None = None) -> None:
    """Ensure geometry .rsc LENGTH/WIDTH match the actual raster size."""
    from mintpy.utils import readfile

    template = None
    for name in ("hgt.rdr", "lat.rdr"):
        rsc = geom_dir / (name + ".rsc")
        if rsc.is_file():
            template = readfile.read_roipac_rsc(str(rsc))
            break
    if template is None:
        return

    if names is None:
        names = (
            "hgt.rdr", "lat.rdr", "lon.rdr", "los.rdr",
            "waterMask.rdr", "waterMask_mintpy.rdr",
        )
    for name in names:
        path = geom_dir / name
        if not path.is_file():
            continue
        ds = gdal.Open(str(_gdal_open_path(path)))
        if ds is None:
            continue
        length, width = ds.RasterYSize, ds.RasterXSize
        rsc = path.with_name(path.name + ".rsc")
        atr = readfile.read_roipac_rsc(str(rsc)) if rsc.is_file() else dict(template)
        atr["LENGTH"] = str(length)
        atr["WIDTH"] = str(width)
        atr["FILE_LENGTH"] = str(length)
        rsc.write_text("\n".join("%s    %s" % (k, v) for k, v in atr.items()) + "\n")


def _copy_grid_keys(atr: dict, template: dict) -> None:
    """Copy radar-grid metadata from geometry onto ifgram sidecars."""
    for key in (
        "ALOOKS", "RLOOKS", "AZIMUTH_PIXEL_SIZE", "RANGE_PIXEL_SIZE",
        "EARTH_RADIUS", "HEADING", "HEIGHT", "WAVELENGTH", "PLATFORM",
        "NCORRLOOKS", "CENTER_INCIDENCE_ANGLE", "STARTING_RANGE", "PRF",
        "LAT_REF1", "LAT_REF2", "LAT_REF3", "LAT_REF4",
        "LON_REF1", "LON_REF2", "LON_REF3", "LON_REF4",
    ):
        if key in template:
            atr[key] = template[key]
    for key in ("length", "width", "file_length"):
        if key in template:
            atr[key] = template[key]


def sync_ifgram_roipac_rsc(stack_dir: Path, geom_dir: Path) -> None:
    """Refresh ifgram ``.rsc`` LENGTH/WIDTH to match on-disk rasters (via VRT)."""
    from mintpy.utils import readfile

    geom_template = None
    for name in ("hgt.rdr", "lat.rdr"):
        rsc = geom_dir / (name + ".rsc")
        if rsc.is_file():
            geom_template = readfile.read_roipac_rsc(str(rsc))
            break
    if geom_template is None:
        return

    patterns = (
        "Igrams/*/filt*_snaphu.unw",
        "Igrams/*/filt*.cor",
        "Igrams/*/filt*_snaphu.unw.conncomp",
    )
    updated = 0
    for pattern in patterns:
        for path in sorted(stack_dir.glob(pattern)):
            shape = _gdal_size(path)
            if shape is None:
                continue
            length, width = shape
            rsc = path.with_name(path.name + ".rsc")
            atr = readfile.read_roipac_rsc(str(rsc)) if rsc.is_file() else {}
            atr["LENGTH"] = str(length)
            atr["WIDTH"] = str(width)
            atr["FILE_LENGTH"] = str(length)
            _copy_grid_keys(atr, geom_template)
            if "length" in atr:
                atr["length"] = str(length)
            if "width" in atr:
                atr["width"] = str(width)
            if "file_length" in atr:
                atr["file_length"] = str(length)
            rsc.write_text("\n".join("%s    %s" % (k, v) for k, v in atr.items()) + "\n")
            updated += 1
    if updated:
        print("Synced %d ifgram .rsc sidecars to %dx%d" % (updated, length, width))


def sync_alos_stack_metadata(stack_dir: Path) -> None:
    """Align geometry/ifgram ISCE sidecars with on-disk raster dimensions."""
    geom_dir = stack_dir / "geom_reference"
    if not geom_dir.is_dir():
        return
    sync_geom_isce_xml(geom_dir)
    sync_geom_roipac_rsc(geom_dir)
    sync_ifgram_roipac_rsc(stack_dir, geom_dir)


def build_alos_water_mask(
    geom_dir: Path,
    *,
    force: bool = False,
    config_dict: dict | None = None,
) -> Path | None:
    """
    Build geom_reference/waterMask.rdr from configured land-cover classes.

    Runs after reference geometry multilook so water pixels can be excluded
    before interferogram generation and MintPy inversion.
    """
    wm = get_dolphin_water_mask_config(config_dict)
    if not wm.get("enabled"):
        return None
    lc_path = wm.get("landcover_file")
    if not lc_path:
        return None

    lat_file = geom_dir / "lat.rdr"
    lon_file = geom_dir / "lon.rdr"
    if not lat_file.is_file() or not lon_file.is_file():
        print("Skipping ALOS water mask: geometry not ready in %s" % geom_dir)
        return None

    out = geom_dir / "waterMask.rdr"
    if out.is_file() and not force:
        print("Using existing %s" % out)
        return out

    water_classes = parse_water_classes(wm.get("water_classes"))
    extra = wm.get("extra_water_classes") or []
    if extra:
        water_classes = tuple(set(water_classes) | {int(c) for c in extra})
    # CCAP open water (class 20) is common in coastal Hawaii configs.
    water_classes = tuple(set(water_classes) | {20})

    print("Building ALOS water mask from %s -> %s" % (lc_path, out))
    write_radar_geometry_landcover_water_mask(
        lat_file,
        lon_file,
        Path(lc_path),
        out,
        water_classes,
    )
    sync_geom_isce_xml(geom_dir)
    sync_geom_roipac_rsc(geom_dir, names=("waterMask.rdr",))
    return out
