"""
Prepare Dolphin GeoTIFFs for MintPy: DATE12, ROI_PAC .rsc sidecars, symlinks, ISCE XML,
and geometry file (DEM warped to interferogram grid).

MintPy's read_gdal path does not expose GDAL tags as attributes, so DATE12 must come
from a ROI_PAC-style sidecar: pair.unw.tif.rsc (WIDTH/LENGTH/DATE12). See MintPy readfile.py.

Bottleneck was one gdal_edit.py subprocess per file; we use rasterio in-process
and optional parallelism. Default worker count: CPU core count. Override: PREP_FOR_MINTPY_JOBS

Geometry step (create_geometry) runs automatically at the end for each track, writing
``results/dolphin_T0XX/geometry/geometryGeo.h5``. DEM is discovered via config.yaml →
paths.dem_dir. Pass --skip-geometry to suppress this step.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import rasterio


from insar_workflow.processing.landcover_water_mask import (  # noqa: E402
    apply_dolphin_water_mask_to_geotiff,
    track_label_from_dolphin_dir,
    write_mintpy_water_mask_h5,
)
from insar_workflow.utils.project_config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    get_dolphin_config,
    get_dolphin_water_mask_config,
    get_active_project_root,
    load_project_config,
    sync_mintpy_water_mask_path,
)
from insar_workflow.workflows.cslc_dolphin.create_geometry import (
    resolve_template,
    build_geometry_h5,
)

# Parallel workers (I/O + GDAL). Default: logical CPUs from os.cpu_count().
_MAX_WORKERS = int(
    os.environ.get(
        "PREP_FOR_MINTPY_JOBS",
        str(max(1, os.cpu_count() or 1)),
    )
)

def _is_relevant_tif(name: str) -> bool:
    # Match original filters: IFG products (int, cor, unw, conncomp), not generic geometry tifs.
    return name.endswith((".unw.tif", ".int.tif", ".cor.tif", ".conncomp.tif"))


def _parse_date12_from_name(name: str) -> str | None:
    m = re.search(r"(\d{8})_(\d{8})", name)
    if not m:
        return None
    d1, d2 = m.groups()
    return f"{d1[2:]}-{d2[2:]}"


def add_date12_to_tif(tif_path: Path) -> bool:
    """
    Set DATE12 / baseline tags on GeoTIFF without gdal_edit subprocess.
    Returns True if tags were already OK or update succeeded.
    """
    date12 = _parse_date12_from_name(tif_path.name)
    if date12 is None:
        return False

    try:
        with rasterio.open(tif_path, "r+") as ds:
            tags = ds.tags()
            if tags.get("DATE12") == date12:
                return True
            ds.update_tags(
                DATE12=date12,
                P_BASELINE_TOP_HDR="0.0",
                P_BASELINE_BOTTOM_HDR="0.0",
            )
        return True
    except Exception:
        cmd = (
            f'gdal_edit.py -mo "DATE12={date12}" -mo "P_BASELINE_TOP_HDR=0.0" '
            f'-mo "P_BASELINE_BOTTOM_HDR=0.0" {tif_path}'
        )
        subprocess.run(cmd, shell=True, check=False, capture_output=True)
        return True


def write_mintpy_rsc_sidecar(tif_path: Path) -> None:
    """
    Write pair.tif.rsc beside each GeoTIFF so MintPy read_attribute() gets DATE12.

    Without this, mintpy.load.unwFile = *.unw.tif uses read_gdal only, which omits DATE12
    and load_data fails with KeyError: 'DATE12'.

    MintPy prefers fname.tif.rsc over reading the GeoTIFF. If the sidecar does not set
    PROCESSOR, readfile.py forces PROCESSOR=roipac and read_binary_file() uses np.fromfile
    on the raw path — wrong for compressed GeoTIFFs (load_data reshape errors on coherence,
    garbage in view.py on complex *.int.tif). We set PROCESSOR gdal in the .rsc so
    read_roipac_rsc() overrides that and GDAL reads the pixels.
    """
    date12 = _parse_date12_from_name(tif_path.name)
    if date12 is None:
        return
    try:
        with rasterio.open(tif_path) as ds:
            w, h = ds.width, ds.height
            t = ds.transform
            x_first, y_first = t.c, t.f
            x_step, y_step = t.a, t.e
            epsg = ds.crs.to_epsg() if (ds.crs and ds.crs.is_epsg_code) else "32611"
    except Exception:
        return
    # ROI_PAC / MintPy read_roipac_rsc: KEY value (space-separated). PROCESSOR gdal is required.
    rsc_path = Path(str(tif_path) + ".rsc")
    rsc_path.write_text(
        "\n".join(
            [
                "PROCESSOR gdal",
                f"WIDTH {w}",
                f"LENGTH {h}",
                f"DATE12 {date12}",
                f"X_FIRST {x_first}",
                f"Y_FIRST {y_first}",
                f"X_STEP {x_step}",
                f"Y_STEP {y_step}",
                f"EPSG {epsg}",
                "WAVELENGTH 0.05546576",
                "PLATFORM Sentinel-1",
                "ALOOKS 1",
                "RLOOKS 1",
            ]
        )
        + "\n"
    )


def _symlink_name(tif_name: str) -> str | None:
    if tif_name.endswith(".unw.tif"):
        return tif_name.replace(".unw.tif", ".unw")
    if tif_name.endswith(".int.cor.tif"):
        return tif_name.replace(".int.cor.tif", ".cor")
    if tif_name.endswith(".unw.conncomp.tif"):
        return tif_name.replace(".unw.conncomp.tif", ".conncomp")
    if tif_name.endswith(".int.tif"):
        return tif_name.replace(".int.tif", ".int")
    return None


def _run_gdal2isce(raster_path: Path) -> tuple[int, str]:
    """Return (exit_code, stderr+stdout). MintPy needs a sidecar .xml next to each .unw."""
    raster_path = raster_path.resolve()
    cmd = f"gdal2isce_xml.py -i {raster_path}"
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    out = (r.stderr or "") + (r.stdout or "")
    return r.returncode, out


def ensure_symlink_and_xml(tif: Path) -> bool:
    """
    Create .unw symlink and ISCE metadata XML MintPy reads via read_attribute().
    gdal2isce_xml on the symlink sometimes fails; fall back to the .unw.tif and copy XML.
    Returns True if .unw.xml exists when done.
    """
    new_name = _symlink_name(tif.name)
    if new_name is None:
        return True
    symlink = tif.parent / new_name
    if not symlink.exists():
        symlink.symlink_to(tif.name)

    unw_xml = symlink.parent / (symlink.name + ".xml")
    tif_xml = tif.parent / (tif.name + ".xml")

    if unw_xml.exists():
        add_date12_to_xml(unw_xml, symlink.name)
        return True

    _run_gdal2isce(symlink)
    if unw_xml.exists():
        add_date12_to_xml(unw_xml, symlink.name)
        return True

    _run_gdal2isce(tif)
    if tif_xml.exists() and not unw_xml.exists():
        shutil.copy2(tif_xml, unw_xml)
    if unw_xml.exists():
        add_date12_to_xml(unw_xml, symlink.name)
        return True

    return False


def count_missing_unw_xml(unwrapped_dir: Path) -> list[Path]:
    """Return .unw paths that have no sibling .unw.xml (only matters for legacy *.unw-only MintPy)."""
    missing: list[Path] = []
    if not unwrapped_dir.is_dir():
        return missing
    for tif in sorted(unwrapped_dir.rglob("*.unw.tif")):
        unw = tif.with_name(tif.name.replace(".unw.tif", ".unw"))
        xml = unw.parent / (unw.name + ".xml")
        if unw.is_file() and not xml.is_file():
            missing.append(unw)
    return missing


def add_date12_to_xml(xml_path: Path, filename: str) -> None:
    """Inject DATE12 into ISCE XML; fix image tag names."""
    match = re.search(r"(\d{8})_(\d{8})", filename)
    if not match:
        return

    d1, d2 = match.groups()
    date12 = f"{d1[2:]}-{d2[2:]}"

    if not xml_path.exists():
        return

    content = xml_path.read_text()
    content = content.replace("<image_name>", "<image>")
    content = content.replace("</image_name>", "</image>")

    if 'name="DATE12"' in content:
        xml_path.write_text(content)
        return

    new_property = f"""    <property name="DATE12">
        <value>{date12}</value>
    </property>
"""
    if "</image>" in content:
        content = content.replace("</image>", f"{new_property}</image>")

    xml_path.write_text(content)


def _process_one_tif(tif: Path, *, dolphin_mask: Path | None, aligned_mask: Path | None) -> bool:
    if dolphin_mask is not None and aligned_mask is not None:
        apply_dolphin_water_mask_to_geotiff(
            dolphin_mask, tif, aligned_mask_path=aligned_mask
        )
    add_date12_to_tif(tif)
    write_mintpy_rsc_sidecar(tif)
    return ensure_symlink_and_xml(tif)


def prepare_mintpy_water_mask(dolphin_dir: Path) -> Path | None:
    """
    Build waterMask.h5 on the unwrapped grid and sync mintpy_config_{track}.txt.

    Requires dolphin.water_mask.enabled and an existing *.unw.tif under dolphin_dir.
    """
    proj_conf = load_project_config()
    wm = get_dolphin_water_mask_config(proj_conf)
    if wm.get("enabled") is False:
        return None

    active_root = DEFAULT_CONFIG_PATH.parent
    dolphin_cfg = get_dolphin_config(proj_conf)
    utm_mask = active_root / wm.get(
        "cropped_landcover_dir", "data/temp/landcover"
    ) / "water_mask_utm.tif"
    if not utm_mask.is_file():
        print(f"WARNING: UTM water mask missing ({utm_mask}); run build_water_masks.py first.")
        return None

    unwrapped = sorted(dolphin_dir.rglob("*.unw.tif"))
    if not unwrapped:
        print(f"WARNING: No *.unw.tif under {dolphin_dir}; skipping MintPy water mask.")
        return None

    template = unwrapped[0]
    mask_subdir = wm.get("mintpy_mask_subdir", "mask")
    mask_dir = dolphin_dir / mask_subdir
    mask_h5 = mask_dir / "waterMask.h5"
    aligned_mask = mask_dir / "water_mask_aligned.tif"

    print(f"Building MintPy waterMask.h5 from {template.name} ...")
    write_mintpy_water_mask_h5(utm_mask, template, mask_h5)

    from insar_workflow.processing.landcover_water_mask import warp_mask_to_like_raster

    warp_mask_to_like_raster(utm_mask, template, aligned_mask)

    track = track_label_from_dolphin_dir(dolphin_dir)
    if track:
        synced = sync_mintpy_water_mask_path(track, mask_h5)
        if synced:
            print(f"Updated MintPy config: {synced}")

    print(f"MintPy water mask: {mask_h5}")
    return mask_h5


def _find_dem(root: Path) -> Path | None:
    """Discover DEM file via config.yaml → paths.dem_dir, falling back to data/DEM/."""
    try:
        cfg = load_project_config()
        dem_dir = root / cfg.get("paths", {}).get("dem_dir", "data/DEM")
    except Exception:
        dem_dir = root / "data/DEM"
    candidates = sorted(dem_dir.glob("*.tif")) + sorted(dem_dir.glob("*.dem"))
    return candidates[0] if candidates else None


def create_geometry_for_track(dolphin_dir: Path, *, skip: bool = False) -> Path | None:
    """
    Warp the project DEM to the interferogram grid and write
    ``dolphin_dir/geometry/geometryGeo.h5``.  Idempotent — skips if the file
    already exists.  Returns the output path, or None if skipped/failed.
    """
    geom_h5 = dolphin_dir / "geometry" / "geometryGeo.h5"
    if skip:
        return None
    if geom_h5.is_file():
        print(f"Geometry already exists, skipping: {geom_h5}")
        return geom_h5

    root = get_active_project_root()
    dem = _find_dem(root)
    if dem is None:
        print(
            "WARNING: No DEM found in config paths.dem_dir — skipping geometry creation.\n"
            "  Run: python3 -m insar_workflow.workflows.cslc_dolphin.create_geometry "
            "--dem data/DEM/<dem>.tif "
            f"--template {dolphin_dir / 'unwrapped'} "
            f"--output {geom_h5}"
        )
        return None

    # Prefer unwrapped/, fall back to interferograms/ (before Phase 2 runs)
    for subdir in ("unwrapped", "interferograms"):
        candidate = dolphin_dir / subdir
        if candidate.is_dir() and (list(candidate.glob("*.unw.tif")) or list(candidate.glob("*.int.tif"))):
            template_dir = candidate
            break
    else:
        print(f"WARNING: No unwrapped/ or interferograms/ under {dolphin_dir} — skipping geometry.")
        return None

    print(f"Creating geometry: DEM={dem.name}, template={template_dir.name}/ → {geom_h5}")
    try:
        template = resolve_template(str(template_dir))
        build_geometry_h5(dem_path=dem, template_path=template, output_path=geom_h5)
        print(f"Geometry written: {geom_h5}")
        return geom_h5
    except Exception as exc:
        print(f"WARNING: Geometry creation failed: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Generate ISCE XMLs for Dolphin GeoTIFFs")
    parser.add_argument("dir", help="Directory containing Dolphin outputs")
    parser.add_argument(
        "--skip-geometry",
        action="store_true",
        help="Skip automatic geometry/DEM creation (results/dolphin_T0XX/geometry/geometryGeo.h5)",
    )
    args = parser.parse_args()

    search_path = Path(args.dir)
    wm = get_dolphin_water_mask_config(load_project_config())
    aligned_mask: Path | None = None
    dolphin_mask: Path | None = None

    if wm.get("enabled") is not False and wm.get("apply_to_mintpy_products", True):
        mask_h5 = prepare_mintpy_water_mask(search_path)
        if mask_h5 is not None:
            aligned_mask = mask_h5.parent / "water_mask_aligned.tif"
            dolphin_mask = aligned_mask

    tifs = list(search_path.rglob("*.tif"))
    tifs = [p for p in tifs if _is_relevant_tif(p.name)]

    n = len(tifs)
    print(f"Found {n} relevant .tif files in {args.dir}")
    print(f"Using {_MAX_WORKERS} workers (set PREP_FOR_MINTPY_JOBS to change).")

    if n == 0:
        return

    done = 0
    failed_xml: list[Path] = []
    with ThreadPoolExecutor(max_workers=_MAX_WORKERS) as ex:
        futures = {
            ex.submit(
                _process_one_tif,
                tif,
                dolphin_mask=dolphin_mask,
                aligned_mask=aligned_mask,
            ): tif
            for tif in tifs
        }
        for fut in as_completed(futures):
            tif = futures[fut]
            ok = fut.result()
            if not ok and tif.name.endswith(".unw.tif"):
                failed_xml.append(tif)
            done += 1
            if done % 500 == 0 or done == n:
                print(f"  {done}/{n} ...")

    unw = search_path / "unwrapped"
    missing = count_missing_unw_xml(unw)
    if missing:
        print(
            f"NOTE: {len(missing)} pair(s) have no .unw.xml beside the .unw symlink under {unw}."
        )
        print(
            "  GeoTIFF MintPy uses *.unw.tif.rsc for DATE12; ISCE .unw.xml is optional unless "
            "mintpy.load points at bare *.unw files."
        )
        if failed_xml:
            print(
                f"  gdal2isce_xml did not yield .unw.xml for {len(failed_xml)} .unw.tif; "
                f"missing next to symlinks under {unw.name}/: {len(missing)}."
            )
    else:
        print("All *.unw symlinks have matching *.unw.xml (optional for GeoTIFF-based MintPy).")

    print("Done.")

    # --- Geometry: warp DEM to interferogram grid ---
    create_geometry_for_track(search_path, skip=args.skip_geometry)


if __name__ == "__main__":
    main()
