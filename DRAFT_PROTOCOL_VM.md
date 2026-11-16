# DRAFT: VM, does the kernel see where two real cloud products disagree?

Status: draft for discussion, 2026-10-31. Not frozen. Nothing in this draft has related any kernel reading to any MODIS-VIIRS outcome.

## Question
SK2c found that the kernel's window medians predict spatially cancelling disagreement between our image threshold mask and MODIS, beyond both covers. Our threshold mask is not a product anyone uses. VM asks the same question of two production products: MODIS Aqua (MYD06, Collection 6.1) and VIIRS Suomi NPP (CLDPROP continuity product), which cross at about 13:30 local time. Keeping the MODIS-to-VIIRS cloud record consistent is a live problem for climate data records; an image-only flag for scenes where the two products will conflict in place, not in amount, has no current equivalent that we know of.

## Known at drafting
- SK1/SK2 results (entries 11, 12), including that the SK2c gain is carried mainly by generic coordinates (coarse texture, edge density, blob size) and does not depend on glint.
- Pilot (data/pilot_vm, 6 days; images and masks only, no kernel): GIBS has Cloud_Top_Height_Day for both MODIS Aqua (2 km grid, to 2022-01-21) and VIIRS SNPP (1 km grid, from 2012-03-01). No GIBS cloud-mask or cloud-fraction layer exists for VIIRS. MODIS marks much more cloud than VIIRS in broken fields (pixel size).
- Overpass timing (CMR granule start times, 74 random days 2013-2021): median gap between nearest MODIS and VIIRS day granules over a box is about 25 minutes; about 25% of days are within 10 minutes. At 25 minutes a trade-cumulus field drifts 10-20 km (5-10 MODIS pixels).

## Units and samples
- Aqua passes (images already held), restricted to the pixels where both products are in view.
- Sample A: SFFG regions 1-3, 2012-2021 (2012-17 from data/scenes, 2018-21 from data/scenes_r1), 10 years.
- Sample B: new regions 4-6, 2012-2021. 2012-17 held; 2018-21 Aqua images to be fetched and read with the same extraction (s29/s30 code) before freezing. 10 years.
- Both samples are untouched for this outcome: MODIS-VIIRS disagreement has never been computed here.

## Masks and timing
- Cloudy = a retrieved cloud-top height (opaque colour) in each product's GIBS snapshot, same box and 1050 x 700 grid as the images. Not cloudy = transparent.
- Valid area: inside the Aqua swath (from the Aqua image's no-data area) and inside VIIRS coverage (from CMR granule footprints).
- Per-pixel time for each product: rasterize CMR granule footprint polygons (MYD06_L2, CLDPROP_L2_VIIRS_SNPP, day granules) onto the grid; each pixel takes the time of the granule covering it.
- Near-coincident pixels: |t_MODIS - t_VIIRS| <= 10 min (primary). A pass enters if it has >= 25% of the box in near-coincident common area.

## Outcome
- D_cancel_VM = 2 * min(M_only, V_only) on near-coincident common pixels, after block-averaging both masks to a common 4 x 4 grid-pixel block (about 8 km) so the 1 km vs 2 km pixel difference acts on amount, not on placement. M_only = share of blocks MODIS calls cloudier, V_only the reverse (fractional, as in SK2). The one-directional resolution bias (MODIS sees more cloud in broken fields) goes into the level term, which the comparator holds; D_cancel keeps only disagreement running both ways.

## Comparator Cv (per sample)
Sample block terms B (region, season, year), MODIS cover fM, VIIRS cover fV, fM*fV, fM(1-fM), fV(1-fV), near-coincident common fraction, mean |dt| over those pixels, Aqua glint-area fractions (<25, <40 deg), and MERRA-2 850 hPa wind speed at the Aqua time (motion proxy; fetched with merra2.py).

## Tests
- VM1 (primary): gain on D_cancel_VM from the 29 window-median kernel coordinates over Cv. Samples A and B.
- VM2 (primary, the lens's own part): gain from the 15 distinctive coordinates over Cv + the 14 generic ones.
- VM3 (transfer, primary): a ridge model of SK2c (image-vs-MODIS D_cancel on Terra passes, SFFG 2007-2017, Cs + kernel) fitted once and frozen; its kernel lift (prediction with kernel minus without) applied to the VM passes. Spearman of lift with the Cv ridge residual of D_cancel_VM, year-bootstrap 95% interval; declared positive.
- VM4 (reported): D_cancel_VM against |dt| in 5-minute bins over all common pixels (sanity: should rise with dt); VM1 repeated on pixels with 20-40 min gaps (motion-dominated), as a contrast.

## Machinery
As SK2: leave one year out; ridge and boosting (s11) co-primary; refit year bootstrap (ridge 500, boosting 200); pass if, for either model, point gain > 0 and the 1.25th percentile > 0; conditional permutation 200 reported. Boosting point gains read only through their bounds (noise dry run, entry 12).

## Readings, declared before any statistic
- PRODUCT_DISAGREEMENT_SEEN (replicated): VM1 passes in A and B.
- PRODUCT_DISAGREEMENT_SEEN (one sample): VM1 passes in one.
- NOT_FOUND_IN_TESTED_SCOPE: neither; operating window = the kernel sees where a simple threshold mask struggles, not where two production masks disagree, at 8 km blocks within 10 minutes.
- Suffixes: "lens-specific" when VM2 passes in both samples; "transfers" when VM3 is positive with interval above 0 in both.

## Use readout
Share of the 10% of passes flagged by Cv and by Cv + kernel that fall in the true top 10% of D_cancel_VM; D_cancel_VM by kernel-lift decile; contact sheet of the 6 most and least flagged passes in sample B with both masks overlaid.

## Open points for discussion before freezing
1. Cloud-top height as the cloud mask proxy: it marks cloudy pixels with a successful retrieval, not the raw cloud mask. Using the L2 cloud masks (MYD35 / CLDMSK) directly is cleaner but needs granule downloads (tens of GB per year).
2. The kernel reads the MODIS Aqua image, so it shares radiances with one of the two products. A VIIRS-image reading would be symmetric; the GIBS VIIRS true-colour snapshot came back empty for 2015 dates in the pilot.
3. 10 minutes and 8 km blocks are judgement calls; drift at 10 min is still 3-6 km.
4. VIIRS view geometry (pixel growth toward swath edge) is not in Cv beyond what the granule footprints give.

## Pre-freeze pipeline checks (no kernel)
Fetch and decode masks, build timing rasters, confirm VM4's rise with dt and the pass counts per year; then a noise-outcome dry run, hash, run.
