"""Burn scar severity map from two Sentinel-2 dates.

    python -m ndvi.burn_cli --site pandamatenga
    python -m ndvi.burn_cli --bbox W S E N --pre 2026-06-12 --post 2026-06-25

Pre and post should be close together and in the same season, so that crop harvest and
seasonal drying don't masquerade as fire.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from . import burn, core, data

SITES = {"pandamatenga": {"bbox": [25.55, -18.62, 25.70, -18.48], "label": "Pandamatenga, Chobe District",
                          "pre": "2026-06-12", "post": "2026-06-25"}}


def scene_on(bbox, day: str):
    d = date.fromisoformat(day)
    scenes = data.search(bbox, f"{d}/{d + timedelta(days=1)}", max_tile_cloud=100)
    if not scenes:
        raise SystemExit(f"No Sentinel-2 scene over the area on {day}")
    return scenes[0]


def stretch(rgb):
    lo, hi = np.percentile(rgb[rgb > 0], [2, 98])
    return np.clip((rgb.astype("float32") - lo) / (hi - lo), 0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=SITES, default="pandamatenga")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("W", "S", "E", "N"))
    ap.add_argument("--pre"); ap.add_argument("--post")
    ap.add_argument("--no-offset", action="store_true", help="skip background dNBR offset correction")
    ap.add_argument("--out", type=Path, default=Path("output"))
    a = ap.parse_args(argv)
    cfg = dict(SITES[a.site])
    if a.bbox: cfg.update(bbox=a.bbox, label="Custom area")
    if a.pre: cfg["pre"] = a.pre
    if a.post: cfg["post"] = a.post
    a.out.mkdir(exist_ok=True)

    layers = {}
    for which in ("pre", "post"):
        sc = scene_on(cfg["bbox"], cfg[which])
        bands, scl, rgb, tr, crs = data.load_bands(sc, cfg["bbox"], ["nir08", "swir22"])
        v = burn.nbr(bands["nir08"], bands["swir22"])
        v[~core.valid_mask(scl)] = np.nan
        layers[which] = dict(scene=sc, nbr=v, rgb=rgb, clear=float(core.valid_mask(scl).mean()))
        print(f"{which}: {sc.id}  AOI clear {layers[which]['clear']:.1%}")
    pix_m2 = abs(tr.a * tr.e)

    raw = burn.dnbr(layers["pre"]["nbr"], layers["post"]["nbr"])
    offset = 0.0 if a.no_offset else burn.background_offset(raw)
    d = raw - offset
    cls = burn.classify(d)
    areas = burn.class_areas_ha(cls, pix_m2)
    burned_ha = sum(areas[burn.SEVERITY[k][1]] for k in burn.BURNED_CLASSES)
    valid_ha = float((cls >= 0).sum() * pix_m2 / 1e4)

    # --- figure
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.4), constrained_layout=True)
    ax[0].imshow(stretch(layers["pre"]["rgb"])); ax[0].set_title(f"Before fire: {layers['pre']['scene'].date}")
    ax[1].imshow(stretch(layers["post"]["rgb"])); ax[1].set_title(f"After fire: {layers['post']['scene'].date}")
    cmap = ListedColormap([c for _, _, c in burn.SEVERITY])
    norm = BoundaryNorm(np.arange(-0.5, len(burn.SEVERITY) + 0.5), cmap.N)
    shown = np.ma.masked_less(cls, 0)
    ax[2].imshow(shown, cmap=cmap, norm=norm, interpolation="nearest")
    ax[2].set_title(f"Burn severity (dNBR): {burned_ha:,.0f} ha burned")
    ax[2].legend(handles=[Patch(color=c, label=f"{lab}  {areas[lab]:,.0f} ha") for _, lab, c in burn.SEVERITY],
                 loc="lower left", fontsize=8, framealpha=0.9)
    for x in ax:
        x.set_xticks([]); x.set_yticks([])
    fig.suptitle(f"{cfg['label']}: Sentinel-2 burn scar mapping", fontsize=15)
    fig.savefig(a.out / "burn_severity.png", dpi=110)
    plt.close(fig)

    summary = {
        "site": cfg["label"], "bbox_wgs84": cfg["bbox"], "pixel_m": round(abs(tr.a), 1),
        "pre": {"scene": layers["pre"]["scene"].id, "date": layers["pre"]["scene"].date, "aoi_clear": round(layers["pre"]["clear"], 4)},
        "post": {"scene": layers["post"]["scene"].id, "date": layers["post"]["scene"].date, "aoi_clear": round(layers["post"]["clear"], 4)},
        "dnbr_background_offset": round(offset, 4),
        "area_valid_ha": round(valid_ha, 1), "burned_ha": round(burned_ha, 1),
        "burned_pct": round(100 * burned_ha / valid_ha, 2) if valid_ha else None,
        "severity_ha": {k: round(v, 1) for k, v in areas.items()},
    }
    (a.out / "burn_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
