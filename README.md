# ndvi-botswana

Sentinel-2 vegetation change detection for any area, demonstrated on the **Pandamatenga farms in Chobe District, Botswana**. It finds the clearest scenes, masks clouds, computes NDVI and maps where vegetation was lost or gained, from free open data with no account or API key.

![Pandamatenga NDVI change](docs/ndvi_change.png)

## Result: Pandamatenga, 11 April vs 24 August 2026
| | |
|---|---|
| Area analysed | 24,870 ha (~15.8 × 15.5 km), 10 m pixels |
| Scenes | S2C 2026-04-11 (100% clear) → S2B 2026-08-24 (99.9% clear) |
| Mean NDVI | **0.61 → 0.19** |
| Vegetation loss (ΔNDVI ≤ −0.2) | **23,408 ha** |
| Gain (ΔNDVI ≥ +0.2) | 17 ha |

**Reading the maps:**
- The large rectangular **commercial fields** in the south-west are at peak growth in April (NDVI ≈ 0.8) and bare by late August: the harvest is clearly visible.
- The surrounding **savanna and woodland** loses most of its greenness in the dry season, as expected.
- The **black patches** in the August true-colour image are consistent with **dry-season burn scars**. NDVI alone can't separate harvest, senescence and fire, so see *Next steps*.
- Choosing the window matters. A first run used 31 January as "before", when many fields were freshly planted and bare, so the crop cycle was hidden. Comparing peak growth with the dry season is what reveals it.

## Burn scar mapping (dNBR)

![Pandamatenga burn severity](docs/burn_severity.png)

`python -m ndvi.burn_cli --site pandamatenga` maps fire severity between two dates using the **differenced Normalized Burn Ratio**:
NBR = (NIR − SWIR2)/(NIR + SWIR2) with Sentinel-2 B8A and B12 at 20 m, and dNBR = NBR_pre − NBR_post, classified with the **Key & Benson (USGS FIREMON)** severity thresholds.

**Result: 12 June vs 25 June 2026:** **4,175 ha burned (16.8% of 24,930 ha)**. Low severity 2,632 ha, moderate-low 1,497 ha, moderate-high 46 ha. That's typical of fast, low-intensity savanna grass fires.

**How the dates were chosen.** NBR also falls as vegetation dries out and as crops are harvested, so a careless pair confuses those with fire. A scan of every clear scene from May to September showed the share of pixels with NBR < 0 jumping from 7% to 18% between 12 and 15 June. The pair brackets that event 13 days apart, after harvest.

**Background correction.** The whole scene still dries a little in 13 days. The median dNBR of unburned-looking pixels (+0.037) is subtracted, an automatic stand-in for the analyst-chosen unburned reference area used in operational mapping.

**Checks and caveats:**
- The mapped scars match the new dark areas in true colour. The scar at the top centre was already burnt before 12 June and is correctly not counted.
- A few rectangular fields on the west edge show "low severity". These are more likely stubble burning or ploughing than wildfire. A cropland mask would remove them.
- Next validation step: cross-check against NASA FIRMS (VIIRS/MODIS) active-fire detections for 12–25 June.

## How it works
1. **Search:** queries the Earth Search STAC API (Element 84, AWS open data) for Sentinel-2 L2A (Collection 1) scenes over the area.
2. **Pick the clearest scene:** tile-level cloud % covers a 110 km tile, so the pipeline measures clear-sky fraction **over the area itself** using the Scene Classification Layer.
3. **Read only what's needed:** windowed HTTP range reads on cloud-optimised GeoTIFFs. A 15 km area downloads a few MB, not a 1 GB tile.
4. **Calibrate:** applies the band `scale` (1e-4) and **`offset` (−0.1)** from the STAC metadata. Processing baseline ≥ 04.00 adds +1000 to raw values, and skipping the offset biases NDVI low (there's a unit test showing how much).
5. **Mask:** keeps SCL classes vegetation, bare soil, water and unclassified. Drops cloud, cloud shadow, cirrus, saturated and no-data pixels. The 20 m SCL is resampled to the 10 m grid with nearest-neighbour.
6. **NDVI and change:** NDVI = (NIR − Red)/(NIR + Red). Change is classified with a ±0.2 threshold. Areas are reported in hectares from the projected (UTM 35S) pixel size.

## Usage
```bash
python -m venv .venv && .venv/Scripts/activate      # bin/activate on Linux/macOS
pip install -r requirements.txt
python -m pytest -q
python -m ndvi --site pandamatenga
python -m ndvi --bbox 25.85 -24.75 26.00 -24.60 --before 2026-03-01/2026-04-30 --after 2026-08-01/2026-09-30
```
Outputs `output/ndvi_change.png` and `output/summary.json` (scene IDs, dates, clear fractions, hectares).

## Tests
Reflectance scaling and nodata handling. **The offset bias** (healthy vegetation: NDVI 0.82 correctly, but 0.56 if the offset is skipped). NDVI range and divide-by-zero handling. SCL cloud masking. Change classes and hectare arithmetic. **Burn (13 tests):** NBR for healthy vs charred surfaces, every Key & Benson class and its exact boundaries, background-offset correction recovering a known 10% burned fraction from synthetic data, and severity areas.

## Limitations
- Two-date comparison: a single scene can catch transient effects (recent rain, irrigation, a fire the day before). Monthly median composites are more robust.
- SCL cloud masking misses some thin cloud and haze edges.
- Areas assume the UTM pixel area (no slope correction; terrain here is flat).

## Next steps
- **Fire validation:** cross-check burn scars with NASA FIRMS active-fire points. Add a cropland mask.
- **Time series:** monthly NDVI medians per field to show the full crop calendar.
- **Field boundaries:** per-field statistics (crop calendars, yield proxies).
- Use the [orbit-propagator](../orbit-propagator) pass predictions to plan acquisitions.
