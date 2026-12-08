"""Sentinel-2 NDVI change detection for an area of interest.

    python -m ndvi --site pandamatenga
    python -m ndvi --bbox 25.55 -18.62 25.70 -18.48 --before 2026-01-15/2026-04-15 --after 2026-08-15/2026-10-31

Picks the clearest scene in each window, masks clouds with the Scene Classification Layer,
computes NDVI, and maps where vegetation gained or lost.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from . import core, data

SITES = {
    # Pandamatenga commercial farms, Chobe District: large rain-fed crop fields
    "pandamatenga": {"bbox": [25.55, -18.62, 25.70, -18.48], "label": "Pandamatenga farms, Chobe District",
                     "before": "2026-03-25/2026-04-20", "after": "2026-08-15/2026-10-31"},
}


def pick_clearest(scenes, bbox, min_clear=0.95):
    """Tile cloud % is for the whole 110 km tile, so check clear-sky fraction over the AOI itself."""
    best = None
    for sc in scenes[:6]:
        aoi = data.load_aoi(sc, bbox)
        print(f"  {sc.date}  tile cloud {sc.tile_cloud_pct:5.1f}%  AOI clear {aoi.clear_fraction:6.1%}  {sc.id}")
        if best is None or aoi.clear_fraction > best.clear_fraction:
            best = aoi
        if aoi.clear_fraction >= min_clear:
            break
    return best


def stretch(rgb):
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0, 255)
    return np.clip((rgb.astype("float32") - lo) / (hi - lo), 0, 1)


def render(b, a, nd_b, nd_a, cls, stats, label, out: Path):
    fig, ax = plt.subplots(2, 3, figsize=(15, 10.2), constrained_layout=True)
    ax[0, 0].imshow(stretch(b.rgb)); ax[0, 0].set_title(f"True colour {b.scene.date}")
    ax[0, 1].imshow(stretch(a.rgb)); ax[0, 1].set_title(f"True colour {a.scene.date}")
    im = ax[0, 2].imshow(nd_a - nd_b, cmap="BrBG", vmin=-0.6, vmax=0.6)
    ax[0, 2].set_title("NDVI change (after - before)")
    fig.colorbar(im, ax=ax[0, 2], shrink=0.8, label="ΔNDVI")
    for k, (arr, s) in enumerate([(nd_b, b), (nd_a, a)]):
        im = ax[1, k].imshow(arr, cmap="RdYlGn", vmin=-0.1, vmax=0.9)
        ax[1, k].set_title(f"NDVI {s.scene.date}  (mean {np.nanmean(arr):.2f})")
    fig.colorbar(im, ax=ax[1, :2], shrink=0.8, label="NDVI")
    cmap = ListedColormap(["#b5542a", "#e8e4d8", "#2f8f4e"])
    ax[1, 2].imshow(cls, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
    ax[1, 2].set_title(f"Loss {stats.ha(stats.loss_px):,.0f} ha · Gain {stats.ha(stats.gain_px):,.0f} ha  (|ΔNDVI| ≥ 0.2)")
    for x in ax.flat:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{label}: Sentinel-2 NDVI change", fontsize=15)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=SITES)
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    ap.add_argument("--before"); ap.add_argument("--after")
    ap.add_argument("--threshold", type=float, default=0.2)
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args(argv)
    cfg = dict(SITES.get(a.site or "pandamatenga"))
    if a.bbox: cfg.update(bbox=a.bbox, label="Custom area")
    if a.before: cfg["before"] = a.before
    if a.after: cfg["after"] = a.after
    a.out.mkdir(exist_ok=True)

    loaded = []
    for which in ("before", "after"):
        print(f"{which}: searching {cfg[which]}")
        scenes = data.search(cfg["bbox"], cfg[which])
        if not scenes:
            raise SystemExit(f"No scenes found for {which} window {cfg[which]}")
        loaded.append(pick_clearest(scenes, cfg["bbox"]))
    b, af = loaded

    nd = []
    for s in (b, af):
        v = core.ndvi(s.red, s.nir)
        v[~core.valid_mask(s.scl)] = np.nan
        nd.append(v)
    delta, cls = core.classify_change(nd[0], nd[1], a.threshold)
    st = core.change_stats(nd[0], nd[1], cls, b.pixel_area_m2)

    render(b, af, nd[0], nd[1], cls, st, cfg["label"], a.out / "ndvi_change.png")
    summary = {
        "site": cfg["label"], "bbox_wgs84": cfg["bbox"], "crs": str(b.crs),
        "before": {"scene": b.scene.id, "date": b.scene.date, "aoi_clear": round(b.clear_fraction, 4)},
        "after": {"scene": af.scene.id, "date": af.scene.date, "aoi_clear": round(af.clear_fraction, 4)},
        "threshold": a.threshold, "area_ha": round(st.ha(st.valid_px), 1),
        "mean_ndvi_before": round(st.mean_before, 3), "mean_ndvi_after": round(st.mean_after, 3),
        "loss_ha": round(st.ha(st.loss_px), 1), "gain_ha": round(st.ha(st.gain_px), 1),
        "stable_ha": round(st.ha(st.stable_px), 1),
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
