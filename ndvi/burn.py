"""Burn scar mapping with the differenced Normalized Burn Ratio (dNBR).

NBR  = (NIR - SWIR2) / (NIR + SWIR2)      Sentinel-2 B8A (nir08) and B12 (swir22), 20 m
dNBR = NBR_pre - NBR_post                 positive = burned

Severity classes follow Key & Benson (2006), the USGS FIREMON thresholds.
"""
from __future__ import annotations

import numpy as np

# (upper bound, label, colour). dNBR < lower bound of the first class is "enhanced regrowth"
SEVERITY = [
    (-0.25, "Enhanced regrowth (high)", "#1a7f37"),
    (-0.10, "Enhanced regrowth (low)", "#7cc47f"),
    (0.10, "Unburned", "#e8e4d8"),
    (0.27, "Low severity", "#f6d55c"),
    (0.44, "Moderate-low severity", "#f29e4c"),
    (0.66, "Moderate-high severity", "#e0582f"),
    (np.inf, "High severity", "#8e1b1b"),
]
BURNED_CLASSES = (3, 4, 5, 6)  # indices into SEVERITY


def nbr(nir: np.ndarray, swir2: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (nir - swir2) / (nir + swir2)
    out[~np.isfinite(out)] = np.nan
    return np.clip(out, -1, 1)


def dnbr(nbr_pre: np.ndarray, nbr_post: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """dNBR minus an offset that removes the background change seen in unburned areas
    (phenology and differences in illumination between the two dates)."""
    return (nbr_pre - nbr_post) - offset


def background_offset(d: np.ndarray, unburned_band: float = 0.1) -> float:
    """Median dNBR of pixels that look unburned (|dNBR| < band). A simple, automatic stand-in for
    the analyst-chosen unburned reference area used in operational burn mapping."""
    sel = d[np.isfinite(d) & (np.abs(d) < unburned_band)]
    return float(np.median(sel)) if sel.size else 0.0


def classify(d: np.ndarray) -> np.ndarray:
    """Severity class index (0..6) per pixel; -1 where dNBR is NaN."""
    bounds = np.array([b for b, _, _ in SEVERITY[:-1]])
    cls = np.searchsorted(bounds, d, side="right").astype("int8")
    cls[~np.isfinite(d)] = -1
    return cls


def class_areas_ha(cls: np.ndarray, pixel_area_m2: float) -> dict[str, float]:
    return {label: float((cls == k).sum() * pixel_area_m2 / 1e4) for k, (_, label, _) in enumerate(SEVERITY)}
