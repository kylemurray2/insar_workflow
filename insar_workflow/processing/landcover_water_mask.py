"""
Build Dolphin-compatible water masks from NALCMS / NLCD land-cover rasters.

NALCMS 2020 v2 (North American Land Cover Monitoring System):
  - Class 18: Water (labeled in product metadata)
  - Class  0: Unlabeled in VAT; in coastal AOIs this codes open ocean / bay
              (verified against SF Bay and Pacific sample points)

NLCD (legacy SARTS landCover2rdr.py convention):
  - Class 11: Open water (US)

Dolphin ``layover_shadow_mask`` convention: 0 = masked (bad), 1 = valid land.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal, osr
from pyproj import Transformer
from shapely import wkt as shapely_wkt
from shapely.ops import transform

# NALCMS 2020 v2 defaults (USA product under /d/landcover/data/)
DEFAULT_NALCMS_USA_LANDCOVER = (
    "/d/landcover/data/usa_land_cover_2020v2_30m_tif/"
    "USA_NALCMS_landcover_2020v2_30m/data/USA_NALCMS_landcover_2020v2_30m.tif"
)
NALCMS_WATER_CLASSES = (0, 18)
NLCD_WATER_CLASSES = (11,)

# Spot-check points for Bay Area validation (lon, lat, expected_class, label)
BAY_AREA_VALIDATION_POINTS: Tuple[Tuple[float, float, int, str], ...] = (
    (-122.350, 37.820, 0, "mid_bay"),
    (-122.478, 37.819, 0, "golden_gate"),
    (-122.419, 37.774, 17, "sf_downtown"),
    (-122.271, 37.804, 17, "oakland"),
    (-122.245, 37.875, 10, "berkeley_hills"),
)


def parse_water_classes(raw: Any, *, hemisphere: str = "western") -> Tuple[int, ...]:
    """Parse YAML water_classes; fall back to NALCMS or NLCD defaults."""
    if raw is None:
        return NALCMS_WATER_CLASSES
    if isinstance(raw, str):
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    elif isinstance(raw, int):
        vals = [raw]
    else:
        vals = [int(x) for x in raw]
    return tuple(vals)


def polygon_wgs84_bounds(
    polygon_wkt: str,
    buffer_deg: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Return (min_lon, min_lat, max_lon, max_lat) for a WKT polygon in EPSG:4326."""
    poly = shapely_wkt.loads(polygon_wkt)
    if buffer_deg:
        poly = poly.buffer(buffer_deg)
    minx, miny, maxx, maxy = poly.bounds
    return float(minx), float(miny), float(maxx), float(maxy)


def crop_landcover_to_aoi(
    landcover_path: Path,
    output_path: Path,
    polygon_wkt: str,
    buffer_deg: float = 0.01,
) -> Path:
    """
    Crop land-cover GeoTIFF to the AOI bounding box in WGS84.

    Uses nearest-neighbour resampling to preserve class IDs.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = polygon_wgs84_bounds(polygon_wkt, buffer_deg)

    warp_opts = gdal.WarpOptions(
        outputBounds=(min_lon, min_lat, max_lon, max_lat),
        dstSRS="EPSG:4326",
        resampleAlg="near",
        creationOptions=["COMPRESS=LZW"],
    )
    ds = gdal.Warp(str(output_path), str(landcover_path), options=warp_opts)
    if ds is None:
        raise RuntimeError(f"gdal.Warp failed cropping {landcover_path}")
    ds = None
    return output_path


def landcover_array_to_water_mask(
    landcover: np.ndarray,
    water_classes: Sequence[int],
) -> np.ndarray:
    """
    Convert land-cover class image to Dolphin mask (uint8).

    Returns 1 for land (keep), 0 for water (mask out).
    """
    water = np.isin(landcover, list(water_classes))
    return np.where(water, np.uint8(0), np.uint8(1))


def summarize_landcover(
    landcover: np.ndarray,
    water_classes: Sequence[int],
) -> Dict[str, Any]:
    """Class histogram and water/land fractions for QA."""
    vals, counts = np.unique(landcover, return_counts=True)
    total = int(landcover.size)
    hist = {int(v): int(c) for v, c in zip(vals, counts)}
    water_frac = float(np.isin(landcover, list(water_classes)).mean())
    return {
        "n_pixels": total,
        "class_histogram": hist,
        "water_fraction": water_frac,
        "land_fraction": 1.0 - water_frac,
        "water_classes": list(water_classes),
    }


def write_radar_geometry_landcover_water_mask(
    lat_rdr: Path,
    lon_rdr: Path,
    landcover_path: Path,
    output_rdr: Path,
    water_classes: Sequence[int],
) -> Path:
    """
    Sample land-cover classes onto an ISCE lat/lon radar grid and write ENVI mask.

    Output follows MintPy/ISCE convention: 1 = land (valid), 0 = water (masked).
    """
    lat_ds = gdal.Open(str(lat_rdr))
    lon_ds = gdal.Open(str(lon_rdr))
    lc_ds = gdal.Open(str(landcover_path))
    if lat_ds is None or lon_ds is None or lc_ds is None:
        raise FileNotFoundError(
            "Missing radar geometry or landcover: %s, %s, %s"
            % (lat_rdr, lon_rdr, landcover_path)
        )

    lat = lat_ds.ReadAsArray()
    lon = lon_ds.ReadAsArray()
    src_srs = osr.SpatialReference(wkt=lc_ds.GetProjection())
    wgs84 = osr.SpatialReference()
    wgs84.ImportFromEPSG(4326)
    src_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    wgs84.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(wgs84, src_srs)
    xy = np.array(
        transform.TransformPoints(np.column_stack([lon.ravel(), lat.ravel()]))
    )[:, :2]
    x = xy[:, 0].reshape(lat.shape)
    y = xy[:, 1].reshape(lat.shape)

    inv = gdal.InvGeoTransform(lc_ds.GetGeoTransform())
    px = (inv[0] + inv[1] * x + inv[2] * y).astype(int)
    py = (inv[3] + inv[4] * x + inv[5] * y).astype(int)
    valid = (px >= 0) & (py >= 0) & (px < lc_ds.RasterXSize) & (py < lc_ds.RasterYSize)

    landcover = np.zeros(lat.shape, dtype=np.int16)
    if np.any(valid):
        r0, r1 = int(py[valid].min()), int(py[valid].max()) + 1
        c0, c1 = int(px[valid].min()), int(px[valid].max()) + 1
        block = lc_ds.GetRasterBand(1).ReadAsArray(c0, r0, c1 - c0, r1 - r0)
        landcover[valid] = block[py[valid] - r0, px[valid] - c0]

    land = landcover_array_to_water_mask(landcover, water_classes)
    land[~valid] = 0

    output_rdr.parent.mkdir(parents=True, exist_ok=True)
    ds_out = gdal.GetDriverByName("ENVI").Create(
        str(output_rdr), land.shape[1], land.shape[0], 1, gdal.GDT_Byte)
    ds_out.GetRasterBand(1).WriteArray(land)
    ds_out.FlushCache()
    ds_out = None
    return output_rdr


def sample_landcover_at_points(
    landcover_path: Path,
    points: Iterable[Tuple[float, float, int, str]],
) -> List[Dict[str, Any]]:
    """Sample class values at lon/lat and compare to expected class."""
    ds = gdal.Open(str(landcover_path))
    if ds is None:
        raise FileNotFoundError(landcover_path)
    arr = ds.GetRasterBand(1).ReadAsArray()
    gt = ds.GetGeoTransform()
    rows: List[Dict[str, Any]] = []
    for lon, lat, expected, label in points:
        col = int((lon - gt[0]) / gt[1])
        row = int((lat - gt[3]) / gt[5])
        if 0 <= row < arr.shape[0] and 0 <= col < arr.shape[1]:
            observed = int(arr[row, col])
        else:
            observed = None
        rows.append(
            {
                "label": label,
                "lon": lon,
                "lat": lat,
                "expected_class": expected,
                "observed_class": observed,
                "match": observed == expected,
            }
        )
    return rows


def write_water_mask_geotiff(
    landcover_path: Path,
    output_path: Path,
    water_classes: Sequence[int],
    *,
    dst_epsg: Optional[int] = None,
    dst_bounds: Optional[Sequence[float]] = None,
    x_res: Optional[float] = None,
    y_res: Optional[float] = None,
) -> Path:
    """
    Write uint8 water mask GeoTIFF aligned to optional UTM grid.

    If dst_epsg and dst_bounds are set, warps to that CRS/extent (nearest).
    Otherwise writes mask on the landcover grid.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lc_ds = gdal.Open(str(landcover_path))
    if lc_ds is None:
        raise FileNotFoundError(landcover_path)
    lc = lc_ds.GetRasterBand(1).ReadAsArray()
    mask = landcover_array_to_water_mask(lc, water_classes)

    if dst_epsg is None:
        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.Create(
            str(output_path),
            lc_ds.RasterXSize,
            lc_ds.RasterYSize,
            1,
            gdal.GDT_Byte,
            options=["COMPRESS=LZW"],
        )
        out_ds.SetGeoTransform(lc_ds.GetGeoTransform())
        out_ds.SetProjection(lc_ds.GetProjection())
        out_ds.GetRasterBand(1).WriteArray(mask)
        out_ds.GetRasterBand(1).SetDescription("water_mask_0_masked_1_valid")
        out_ds.FlushCache()
        out_ds = None
        return output_path

    tmp_mask = output_path.with_suffix(".tmp.tif")
    driver = gdal.GetDriverByName("GTiff")
    tmp_ds = driver.Create(
        str(tmp_mask),
        lc_ds.RasterXSize,
        lc_ds.RasterYSize,
        1,
        gdal.GDT_Byte,
        options=["COMPRESS=LZW"],
    )
    tmp_ds.SetGeoTransform(lc_ds.GetGeoTransform())
    tmp_ds.SetProjection(lc_ds.GetProjection())
    tmp_ds.GetRasterBand(1).WriteArray(mask)
    tmp_ds.FlushCache()
    tmp_ds = None

    minx, miny, maxx, maxy = dst_bounds  # type: ignore[misc]
    warp_kwargs: Dict[str, Any] = {
        "format": "GTiff",
        "dstSRS": f"EPSG:{dst_epsg}",
        "outputBounds": (minx, miny, maxx, maxy),
        "resampleAlg": "near",
        "creationOptions": ["COMPRESS=LZW"],
    }
    if x_res is not None and y_res is not None:
        warp_kwargs["xRes"] = x_res
        warp_kwargs["yRes"] = abs(y_res)

    out_ds = gdal.Warp(str(output_path), str(tmp_mask), **warp_kwargs)
    if out_ds is None:
        raise RuntimeError(f"Failed to warp water mask to EPSG:{dst_epsg}")
    out_ds.GetRasterBand(1).SetDescription("water_mask_0_masked_1_valid")
    out_ds.FlushCache()
    out_ds = None
    if tmp_mask.exists():
        tmp_mask.unlink()
    return output_path


def warp_mask_to_like_raster(
    mask_path: Path,
    like_raster: Path,
    output_path: Path,
) -> Path:
    """Resample a mask GeoTIFF to exactly match another raster grid."""
    like_ds = gdal.Open(str(like_raster))
    if like_ds is None:
        raise FileNotFoundError(like_raster)
    gt = like_ds.GetGeoTransform()
    width = like_ds.RasterXSize
    height = like_ds.RasterYSize
    ulx = gt[0]
    uly = gt[3]
    lrx = ulx + width * gt[1]
    lry = uly + height * gt[5]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_ds = gdal.Warp(
        str(output_path),
        str(mask_path),
        format="GTiff",
        width=width,
        height=height,
        outputBounds=(ulx, lry, lrx, uly),
        resampleAlg="near",
        creationOptions=["COMPRESS=LZW"],
    )
    if out_ds is None:
        raise RuntimeError(f"Could not warp {mask_path} to grid of {like_raster}")
    out_ds.FlushCache()
    out_ds = None
    return output_path


def utm_bounds_from_polygon(
    polygon_wkt: str,
    utm_epsg: int,
    snap_m: float = 20.0,
) -> Tuple[float, float, float, float]:
    """Project AOI polygon to UTM and snap bounds to a regular grid."""
    poly = shapely_wkt.loads(polygon_wkt)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg}", always_xy=True)
    poly_utm = transform(transformer.transform, poly)
    minx, miny, maxx, maxy = poly_utm.bounds
    if snap_m:
        minx = round(minx / snap_m) * snap_m
        maxx = round(maxx / snap_m) * snap_m
        miny = round(miny / snap_m) * snap_m
        maxy = round(maxy / snap_m) * snap_m
    return float(minx), float(miny), float(maxx), float(maxy)


def subset_vrt_stack_to_bounds(
    vrt_stack: Any,
    bounds: Sequence[float],
    bounds_epsg: int,
) -> None:
    """
    Apply the same bounds crop Dolphin uses before masking (updates VRT in place).
    """
    import math

    gt = vrt_stack.gt
    x_origin, y_origin = gt[0], gt[3]
    x_res, y_res = gt[1], gt[5]

    srs_vrt = osr.SpatialReference()
    srs_vrt.ImportFromWkt(vrt_stack.proj)
    vrt_epsg_code = srs_vrt.GetAuthorityCode(None)
    vrt_epsg = int(vrt_epsg_code) if vrt_epsg_code else None

    bx0, by0, bx1, by1 = bounds
    if bounds_epsg is not None and vrt_epsg is not None and bounds_epsg != vrt_epsg:
        tfm = Transformer.from_crs(f"EPSG:{bounds_epsg}", f"EPSG:{vrt_epsg}", always_xy=True)
        bx0, by0 = tfm.transform(bx0, by0)
        bx1, by1 = tfm.transform(bx1, by1)

    col0 = max(0, int(math.floor((min(bx0, bx1) - x_origin) / x_res)))
    col1 = min(vrt_stack.xsize, int(math.ceil((max(bx0, bx1) - x_origin) / x_res)))
    row0 = max(0, int(math.floor((max(by0, by1) - y_origin) / y_res)))
    row1 = min(vrt_stack.ysize, int(math.ceil((min(by0, by1) - y_origin) / y_res)))

    new_ncols = col1 - col0
    new_nrows = row1 - row0
    if new_ncols > 0 and new_nrows > 0 and new_ncols * new_nrows < vrt_stack.xsize * vrt_stack.ysize:
        vrt_stack.xoff = col0
        vrt_stack.yoff = row0
        vrt_stack.xsize_sub = new_ncols
        vrt_stack.ysize_sub = new_nrows
        vrt_stack.gt = (
            x_origin + col0 * x_res,
            gt[1],
            gt[2],
            y_origin + row0 * y_res,
            gt[4],
            gt[5],
        )
        vrt_stack._write()


def save_validation_report(report_path: Path, payload: Dict[str, Any]) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2) + "\n")


def read_dolphin_mask_array(mask_path: Path) -> np.ndarray:
    """Read Dolphin-format mask (0=masked/water, 1=valid/land)."""
    ds = gdal.Open(str(mask_path))
    if ds is None:
        raise FileNotFoundError(mask_path)
    return ds.GetRasterBand(1).ReadAsArray()


def dolphin_mask_to_mintpy_water(mask: np.ndarray) -> np.ndarray:
    """
    Convert Dolphin mask to MintPy waterMask semantics.

    Dolphin / SNAPHU: 0 = invalid (water), 1 = valid (land)
    MintPy waterMask:  1 = land (valid, kept), 0 = water (skipped).
        See mintpy/ifgram_inversion.py: ``mask *= waterMask`` keeps non-zero pixels
        and skips zero ("on the water"). The two conventions therefore match:
        MintPy waterMask is the Dolphin land mask itself (1 = land).
    """
    return (mask != 0)


def write_mintpy_water_mask_h5(
    dolphin_mask_path: Path,
    template_raster: Path,
    output_h5: Path,
) -> Path:
    """
    Write MintPy waterMask.h5 on the grid of ``template_raster`` (e.g. first *.unw.tif).

    Dataset ``waterMask`` is uint8 with 1 = land (valid/kept), 0 = water (skipped),
    matching MintPy's ``mask *= waterMask`` convention.
    """
    import h5py

    aligned = output_h5.with_suffix(".aligned.tif")
    warp_mask_to_like_raster(dolphin_mask_path, template_raster, aligned)
    dolphin = read_dolphin_mask_array(aligned)
    mintpy_water = dolphin_mask_to_mintpy_water(dolphin).astype(np.uint8)

    template_ds = gdal.Open(str(template_raster))
    gt = template_ds.GetGeoTransform()
    width = template_ds.RasterXSize
    height = template_ds.RasterYSize

    output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "w") as f:
        f.create_dataset("waterMask", data=mintpy_water, compression="gzip")
        f.attrs["FILE_TYPE"] = "waterMask"
        f.attrs["WIDTH"] = str(width)
        f.attrs["LENGTH"] = str(height)
        f.attrs["X_FIRST"] = str(gt[0])
        f.attrs["Y_FIRST"] = str(gt[3])
        f.attrs["X_STEP"] = str(gt[1])
        f.attrs["Y_STEP"] = str(gt[5])
    return output_h5


def apply_dolphin_water_mask_to_geotiff(
    dolphin_mask_path: Path,
    geotiff_path: Path,
    *,
    aligned_mask_path: Optional[Path] = None,
) -> None:
    """
    Zero out pixels marked as water in a Dolphin product GeoTIFF.

    Uses the aligned mask cached at ``aligned_mask_path`` when provided.
    """
    import rasterio

    cache = aligned_mask_path or geotiff_path.with_suffix(".water_mask_cache.tif")
    if not cache.exists():
        warp_mask_to_like_raster(dolphin_mask_path, geotiff_path, cache)

    water = read_dolphin_mask_array(cache) == 0
    if not water.any():
        return

    with rasterio.open(geotiff_path, "r+") as ds:
        data = ds.read()
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        for b in range(data.shape[0]):
            band = data[b]
            if np.iscomplexobj(band):
                band = band.copy()
                band[water] = 0 + 0j
            else:
                band = band.astype(np.float32, copy=True)
                band[water] = 0.0
            data[b] = band
        ds.write(data)


def track_label_from_dolphin_dir(dolphin_dir: Path) -> Optional[str]:
    """Extract T035 from results/dolphin_T035."""
    name = dolphin_dir.name
    if name.startswith("dolphin_T") and len(name) > len("dolphin_T"):
        return name.split("dolphin_", 1)[1]
    return None
