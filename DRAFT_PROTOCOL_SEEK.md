# DRAFT: SK1, does the kernel see ambiguity? (not frozen)

Status: draft for discussion, 2026-10-31. Nothing below has been computed. The instrument-disagreement
level outcome (D_inst) has not been computed for any sample, and its relation to human disagreement has
not been looked at.

## Why this test

The thesis behind the program is about disagreement between observers. On this domain the one test
aimed at that object was P2 (labeler disagreement, box IoU), declared as secondary with ridge as the
primary model. Recorded results (out/s11_results.json, n 6,784, 11 years):

| P2 | comparator R2 | ridge gain | boosting gain |
|---|---|---|---|
| main (B + number of labelers) | ridge 0.054, boosting 0.033 | 0.007 [-0.000, 0.015] | 0.032 [0.011, 0.052] |
| strictness check (+ labelled pattern shares) | ridge 0.065, boosting 0.200 | 0.009 [0.002, 0.016] | 0.021 [0.010, 0.033] |

Under boosting the kernel roughly doubles the explained variance of labeler disagreement (0.033 to 0.065).
The repeatability of the outcome bounds what any predictor can reach: Terra/Aqua Spearman 0.23 (n>=3)
to 0.28 (n>=4), entry 1. These results are seen; they set up this test and cannot confirm it.

SK1 asks whether what the kernel reads in human disagreement is a property of the scene that a second,
independent kind of observer also registers, on data where that has never been looked at.

## Bearings

1. Humans: P2 labelled scenes, 2007-2017, SFFG regions (seen).
2. Instruments: per-pass disagreement between the image cloud mask and MODIS cloud fraction on the
   MODIS common area, at a single pass (not the change). D_inst = mean |c_img - c_modis| over mc
   (= FP + FN in s26 terms). Computable for orig, r1 and n1. Never used as an outcome.

Independence audit (to settle before freezing):
- D_inst uses the image mask, which comes from the same pixels as the kernel. Comparator therefore
  includes c_img and c_modis levels and their product (disagreement is mechanically largest at mid
  cover), plus glint geometry (pure geometry, known in advance).
- Human labels were drawn on the same images. Humans judge pattern class; instruments judge cloud /
  no cloud. They share the scene, not the method. That is the intended overlap.

## Tests

- SK1a (risky transfer). Train once, on labelled 2007-2017 scenes, HGB predicting human disagreement
  (iou_mean, inverted) from the kernel alone. Freeze the fitted model. Score r1 and n1 Terra scenes
  (never labelled). Outcome: D_inst on those scenes. Gain of the frozen score over the D_inst
  comparator, LOYO, ridge and HGB. Positive = the kernel's reading of human ambiguity transfers to
  instrument ambiguity in years and regions never used.
- SK1b (direct). Kernel gain on D_inst over its comparator, in r1 and n1 (untouched for this outcome),
  ridge and HGB as co-primary.
- SK1c (bearing check, descriptive). On labelled orig scenes: correlation of human disagreement with
  D_inst at the same pass, raw and after the comparator. Says whether the two bearings point at a
  common target at all.
- SK1d (where it sees, exploratory). Coordinates carrying the P2 boosting gain (permutation importance
  by year fold), and a contact sheet of scenes the kernel ranks most and least ambiguous, against
  their human and instrument disagreement. Labelled exploratory; for looking, not deciding.

## Models and rule (to settle)

- Ridge and HGB co-primary (P2 suggests the relation is non-linear; a linear-only primary hid it).
  Holm correction over the two models within each test.
- Conditional permutation (AU1 style) as the null for SK1b; refit year bootstrap for intervals.
- Readings: SEES_AMBIGUITY if SK1a passes in either untouched sample; DIRECT_ONLY if SK1b passes but
  SK1a does not (the kernel predicts instrument disagreement, but not via what it learned from
  humans); DIFFERENT_AMBIGUITIES if SK1c shows no relation and SK1a fails (humans and instruments
  disagree about different things; reported as an operating window).

## Open points

- Gain threshold: 0.02 was set for cloud change, where comparator R2 is ~0.4. For a low-ceiling
  outcome, report gain also as a share of the repeatable variance.
- Whether to include Aqua scenes (doubles n; same days).
- Kaggle "Understanding Clouds" labels: check whether any are independent of the Zooniverse set used
  here (likely the same project, so probably not a new bearing).
