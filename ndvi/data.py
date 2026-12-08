"""Find Sentinel-2 L2A scenes on Earth Search (AWS open data) and read only the area of interest.

Cloud-optimised GeoTIFFs are read with windowed HTTP range requests, so a 10 km x 10 km
area downloads a few MB instead of the whole ~1 GB tile.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from .core import SCL_VALID, to_reflectance

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"

# Open bucket: no credentials needed. Keep GDAL from listing directories on every open.
os.environ.setdefault("AWS_NO_SIGN_REQUEST", "YES")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")


@dataclass
class Scene:
    id: str
    date: str
    tile_cloud_pct: float
    item: object  # pystac.Item


@dataclass
class AOIData:
    scene: Scene
    red: np.ndarray
    nir: np.ndarray
    scl: np.ndarray
    rgb: np.ndarray  # uint8 (H, W, 3) true colour
    transform: object
    crs: object

    @property
    def pixel_area_m2(self) -> float:
        return abs(self.transform.a * self.transform.e)

    @property
    def clear_fraction(self) -> float:
        return float(np.isin(self.scl, SCL_VALID).mean())


def search(bbox, date_range: str, max_tile_cloud: float = 20) -> list[Scene]:
    items = Client.open(STAC_URL).search(
        collections=[COLLECTION], bbox=bbox, datetime=date_range,
        query={"eo:cloud_cover": {"lt": max_tile_cloud}}, max_items=100).items()
    scenes = [Scene(i.id, i.datetime.date().isoformat(), float(i.properties["eo:cloud_cover"]), i) for i in items]
    return sorted(scenes, key=lambda s: (s.tile_cloud_pct, s.date))


def _read(href: str, bbox_wgs84, out_shape=None, resampling=Resampling.nearest, bands=1):
    with rasterio.open(href) as src:
        b = transform_bounds("EPSG:4326", src.crs, *bbox_wgs84, densify_pts=21)
        win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        kw = {"window": win, "boundless": False}
        if out_shape is not None:
            kw.update(out_shape=(bands, *out_shape) if bands > 1 else out_shape, resampling=resampling)
        data = src.read(indexes=list(range(1, bands + 1)) if bands > 1 else 1, **kw)
        return data, src.window_transform(win), src.crs


def _band_meta(item, key):
    rb = (item.assets[key].extra_fields.get("raster:bands") or [{}])[0]
    return rb.get("scale", 1e-4), rb.get("offset", 0.0), rb.get("nodata", 0)


def load_bands(scene: Scene, bbox_wgs84, keys: list[str]):
    """Read reflectance bands onto the grid of the first key, plus SCL and true colour on that grid.
    Returns (bands: dict[key, ndarray], scl, rgb, transform, crs)."""
    it = scene.item
    first, tr, crs = _read(it.assets[keys[0]].href, bbox_wgs84)
    shape = first.shape
    bands = {}
    for k in keys:
        dn = first if k == keys[0] else _read(it.assets[k].href, bbox_wgs84, out_shape=shape,
                                               resampling=Resampling.bilinear)[0]
        bands[k] = to_reflectance(dn, *_band_meta(it, k))
    scl = _read(it.assets["scl"].href, bbox_wgs84, out_shape=shape, resampling=Resampling.nearest)[0]
    rgb = _read(it.assets["visual"].href, bbox_wgs84, out_shape=shape, resampling=Resampling.average, bands=3)[0]
    return bands, scl, np.moveaxis(rgb, 0, -1), tr, crs


def load_aoi(scene: Scene, bbox_wgs84) -> AOIData:
    it = scene.item
    red_dn, tr, crs = _read(it.assets["red"].href, bbox_wgs84)
    nir_dn, _, _ = _read(it.assets["nir"].href, bbox_wgs84, out_shape=red_dn.shape)
    # SCL is 20 m: resample to the 10 m grid with nearest neighbour (it is categorical)
    scl, _, _ = _read(it.assets["scl"].href, bbox_wgs84, out_shape=red_dn.shape, resampling=Resampling.nearest)
    rgb, _, _ = _read(it.assets["visual"].href, bbox_wgs84, out_shape=red_dn.shape, bands=3)
    s, o, nd = _band_meta(it, "red")
    red = to_reflectance(red_dn, s, o, nd)
    s, o, nd = _band_meta(it, "nir")
    nir = to_reflectance(nir_dn, s, o, nd)
    return AOIData(scene, red, nir, scl, np.moveaxis(rgb, 0, -1), tr, crs)
