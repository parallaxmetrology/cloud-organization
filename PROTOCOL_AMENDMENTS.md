# Protocol amendments (declared-test-1)

## A1, 2026-10-29 ~17:00, before any outcome was computed

Implementation-only speed changes; no definition, data, subset rule or analysis changed.

1. Extraction workers pinned to one math thread each (OMP/OpenBLAS/vecLib/OpenCV = 1).
   Check: three cached scenes re-read single-threaded gave max abs difference 0.0.
2. cloudmetrics' per-object property loop replaced by a vectorised moment computation
   (scripts/fast_props.py, installed from scene.py). Check (s12_verify_fast_props.py,
   48 windows / 12 scenes): all 14 window metrics identical; mean eccentricity differs
   by at most 1.4e-13 relative (floating-point rounding). 2.4x faster.
   Scenes extracted before A1 (about 1,700) used the original loop; values agree to that rounding.

scene.py sha256 after A1: 3a8138b19684d731fc9eabecd45b3914cead8ad8149a97b8bafdca2939dabc98
fast_props.py sha256: 384209b337cf10ddd692b04ce61b2b2f4cc036ee3c2a62684dfbcdfa720376e7

## A2, 2026-10-29 ~19:30, before any outcome was computed

Error handling only; no definition changed.

1. Extraction finished: 9,744 scenes cached; 55 could not be read (45 with no usable
   window, 10 truncated JPEG files from the source). These carry no n_windows and are
   removed by the declared rule "scenes with fewer than 4 windows". 9,648 scenes remain.
2. s10_p1_outcome.py now returns an empty row (common_frac = NaN, error text) when a
   pair contains a truncated file, instead of stopping. Such pairs also fail the declared
   common-area rule and the feature join, so the analysed set is unchanged.
3. Kernel subset rule applied (s09, images only): 29 of 50 coordinates kept; none failed
   on missingness or zero variance. List in out/s09_subset.json.

s10_p1_outcome.py sha256 after A2: 29790c2ef48b0b4a43dd026e8f35086b0c9ebc43198fb576ddb997d8fd3f26b6

## M1 run note (2026-10-30)

First run of scripts/s24_modis_cf_test.py stopped before computing any outcome
(pandas row tuples cannot be sent to worker processes). Fixed by passing plain
records; no change to definitions, exclusions or comparator. Protocol hash unchanged
(9b80a191…).

## Threshold run note (2026-10-30)

The chained runner for s26 waited on `pgrep -f s25_fetch_markers`, which matched its own
command line, so it never started. Stopped and started directly after the download
finished (49,278 files, 0 failures). No change to definitions; protocol hash unchanged
(b6ec33ea…).

## Timing correction: Region2 Terra pass (2026-10-30)

Found while designing MET1. The ERA5 wind features of W1 (s16) and R1-wind (s20) placed
the Terra pass at UTC = D + ((10.5 - lon/15) mod 24) h. For Region2 (169.5E) that is
23:12 UTC on the image date D, about 24 h after the actual morning pass and after the
Aqua pass. The actual Terra pass of image date D is 23:12 UTC on D-1, as the CERES
alignment had found empirically (out/ceres_alignment.json: Region2_Terra offset -1).
Regions 1 and 3 were correct. CERES (s22) used the empirical offset and is unaffected,
except for its wind + EIS secondary, which reads the wind file.

Fix: scripts/passtime.py (no wrap), used by s16 and s20; nothing else changed.
Superseded outputs kept in out/superseded_wind_timing/. Effect:
- W1 (2007-2017, over wind): 0.062 [0.012, 0.118] -> 0.061 [0.007, 0.122], still
  SCOPED; 85% of the gain retained (was 87%).
- R1-wind (untouched years, over wind): 0.024 [0.018, 0.030] SCOPED ->
  0.017 [0.011, 0.024] DETECTABLE_BELOW_WORTHWHILE; 47% of the 0.037 retained (was 64%).
- R1 primary (no wind) unchanged: 0.037 [0.025, 0.049].
- Glint geometry (glint.py) takes the day of year from D; for Region2 Terra the solar
  declination is one day off (< 0.4 deg). Not rerun; negligible.
- CERES (s22) rerun: primary outcomes identical; wind + EIS secondary 0.012 -> 0.013
  (2007-2017, DETECTABLE, unchanged label) and 0.007 -> 0.007 (untouched, NOT_SUPPORTED,
  unchanged label).

## N1 launch note (2026-10-30)
- The first run of s31_fetch_n1_met.py stopped at once because data/scenes_n1/MANIFEST.csv did not exist yet (s29 was still writing it). It was restarted with the script unchanged. Result: MERRA-2 12,062 cut-outs ok, 0 failures; wind 6,031 rows. No N1 outcome value had been seen.

## AU1 launch note (2026-10-31)

First launch of scripts/s35_audit.py hung: all worker processes sat at 0% CPU for an hour after the point estimate (fork of a process whose boosting model had already started threads). No audit statistic was produced. Implementation-only fix: worker pool uses the 'spawn' start method and receives F, E and R2C through an initializer. Tests, draws, seeds and readings unchanged. s35_audit.py hash therefore differs from PROTOCOL_AUDIT.sha256; the new hash is appended below.
df1b9705a010cc6c2935732e415544d02a2d4d70eea3e74df0b0659f57be363d  scripts/s35_audit.py
