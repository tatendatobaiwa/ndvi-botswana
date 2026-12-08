"""Pure array maths: reflectance scaling, cloud masking, NDVI and change classification.

No I/O here, so everything is unit-testable with synthetic arrays.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Sentinel-2 Scene Classification Layer (SCL) classes we treat as valid ground observations.
# 4 vegetation, 5 bare soil, 6 water, 7 unclassified (low-probability cloud), 11 snow excluded.
SCL_VALID = (4, 5, 6, 7)
SCL_NAMES = {0: "no data", 1: "saturated", 2: "dark/topographic shadow", 3: "cloud shadow", 4: "vegetation",
             5: "bare soil", 6: "water", 7: "unclassified", 8: "cloud (medium)", 9: "cloud (high)",
             10: "thin cirrus", 11: "snow/ice"}


def to_reflectance(dn: np.ndarray, scale: float = 1e-4, offset: float = -0.1, nodata: int = 0) -> np.ndarray:
    """Digital numbers -> surface reflectance, with nodata as NaN.

    Sentinel-2 processing baseline >= 04.00 adds +1000 to DNs, so offset = -0.1 must be applied
    before computing ratios like NDVI. Skipping it biases NDVI towards zero.
    """
    refl = dn.astype("float32") * scale + offset
    refl[dn == nodata] = np.nan
    return refl


def valid_mask(scl: np.ndarray, valid_classes=SCL_VALID) -> np.ndarray:
    return np.isin(scl, valid_classes)


def ndvi(red: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalised Difference Vegetation Index, NaN where undefined."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (nir - red) / (nir + red)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1, 1)


@dataclass
class ChangeStats:
    pixel_area_m2: float
    valid_px: int
    gain_px: int
    loss_px: int
    stable_px: int
    mean_before: float
    mean_after: float

    def ha(self, px: int) -> float:
        return px * self.pixel_area_m2 / 1e4

    @property
    def valid_fraction_note(self) -> str:
        return f"{self.valid_px} valid pixels ({self.ha(self.valid_px):,.0f} ha)"


def classify_change(before: np.ndarray, after: np.ndarray, threshold: float = 0.2):
    """Return (delta, classes) where classes: -1 loss, 0 stable, +1 gain, nan where either input is invalid."""
    delta = after - before
    cls = np.full(delta.shape, np.nan, dtype="float32")
    ok = np.isfinite(delta)
    cls[ok] = 0
    cls[ok & (delta >= threshold)] = 1
    cls[ok & (delta <= -threshold)] = -1
    return delta, cls


def change_stats(before, after, cls, pixel_area_m2: float) -> ChangeStats:
    ok = np.isfinite(cls)
    return ChangeStats(
        pixel_area_m2=pixel_area_m2,
        valid_px=int(ok.sum()),
        gain_px=int((cls == 1).sum()),
        loss_px=int((cls == -1).sum()),
        stable_px=int((cls == 0).sum()),
        mean_before=float(np.nanmean(before[ok])) if ok.any() else float("nan"),
        mean_after=float(np.nanmean(after[ok])) if ok.any() else float("nan"),
    )
