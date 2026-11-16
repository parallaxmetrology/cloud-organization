# DRAFT: EMB4, does a cloud-trained or satellite-trained embedding change the result?

Status: draft, 2026-11-15, revision 2. Not frozen. No embedding from the new models has been related to any outcome. The embeddings themselves are being computed (outcome-free). The noise dry run and the freeze follow once they are complete.

Follows the form of `PROTOCOL_EMB2.json` (the CLIP arm, entry 38) and `PROTOCOL_EMB3.json` with amendment A1 (review controls, entry 39). Copies are in `from_original/`.

## Question
The paper draft (`paper/main.tex` in the original project) reports that a general-purpose image embedding (DINOv2 ViT-S/14, trained on web images) predicts afternoon cloud-fraction change better than 13 organization metrics, and that CLIP gives similar gains. Its limitations list states: "Two general-purpose embeddings were tested; satellite-pretrained models were not." Its discussion names "satellite-pretrained or fine-tuned embeddings" as a further test.

EMB4 asks, on the same rows, outcome, comparator and model:
1. Does an embedding trained on cloud imagery to describe cloud organization (the convml-tt triplet model of Denby 2020, cited in the paper) predict the outcome beyond the metrics?
2. Does the general-purpose embedding add anything beyond the cloud-trained one, and the reverse?
3. Does a satellite-trained embedding add beyond a web-trained embedding of the same architecture and training method, and the reverse?

## Known at drafting
- All results of entries 33 and 37 to 40 on these rows. From the original `out/s105_emb3_a1.json`, sample A: DINOv2 beyond CONV +0.069; beyond all controls +0.020. The paper reports the three samples.
- No E3, E3b, E4 or E5 value has been related to the outcome or to any other block.

## The new models (facts settled 2026-11-15, without the outcome)
**convml-tt `fixednorm-stage-2`** (E3)
- Source: Zenodo record 10.5281/zenodo.23045532, "convml-tt pretrained GOES-16 model", described there as the model presented in Denby (2020); licence CC-BY-4.0. File `fixednorm-stage-2.tgz`, md5 `eb1558b62b03ba939e9405080669689f` (checked by the package on download). SHA-256 of the extracted `fixednorm-stage-2.torch.pkl`: `4c8b53ad...162b84` (full value in `weights/`, recorded at freezing).
- Training data, from Denby (2020), section 2 (`refs/Denby2020_GRL.pdf`): 256 x 256 pixel tiles of 200 km, RGB composites made with satpy from GOES-16 radiance channels 1, 2 and 3; tropical Atlantic, 60 W to 30 W and 10 N to 30 N; 1 November 2018 to 31 January 2019; 10,000 triplets; embedding length 100; margin 1.0.
- Loaded here with convml-tt 0.14.3 (`load_pretrained_model`): output dimension 100; 11,755,684 parameters; head as the package's `orig_fastai` head plus a scaling layer. The paper names ResNet-34 as the network; the parameter count of the published file is closer to a ResNet-18 backbone. Recorded as found; the published file is used as it is.
- Input: 256 x 256, ImageNet normalisation (the package's predict transform for resnet backbones).
- Differences from this study's scenes: GOES-16 channels 1 to 3 composite versus MODIS corrected-reflectance true colour; geostationary versus polar-orbiting view; region 1 here (61 W to 40 W, 10 N to 24 N) lies almost entirely inside the model's training domain (its western edge is 1 degree outside), the other five regions do not; the training period (2018-11 to 2019-01) falls inside sample B's years.

**DINOv3 ViT-L/16, satellite-trained** (E4) and **web-trained twin** (E5)
- timm 1.0.30 models `vit_large_patch16_dinov3.sat493m` (SAT-493M) and `vit_large_patch16_dinov3.lvd1689m` (LVD-1689M), weights from timm's Hugging Face repositories, which are not gated; licence: DINOv3 licence. Same architecture and training method, different training data. 1024-dimensional class-token features.
- SAT-493M is described on the model card as 493 million 512 x 512 Maxar RGB images at 0.6 m resolution (land imagery at a scale about 1,800 times finer than these scenes).
- Input 256 x 256; each model's own normalisation from its timm configuration.
- E5 is the control for E4: a difference between E4 and DINOv2 could come from model size or training method; a difference between E4 and E5 is training data.

## Data (new)
Scenes: the Terra scenes of the original `data/scenes`, `data/scenes_r1`, `data/scenes_n1`, read in place from the external drive. Tile validity rule (fewer than 10% near-black pixels), tile median and tile mean as `s81_embed.py`.

| Arm | Model | Tiling | File |
|---|---|---|---|
| E3 | convml-tt | T180: 11 x 7 grid of 180-pixel tiles (about 200 km, the model's training scale), centred, resized to 256 | `out/emb3_*.npz` |
| E3b | convml-tt | T350: the 6 x 4 grid of 350-pixel tiles E and E2 were read on, resized to 256 | `out/emb3b_*.npz` |
| E4 | DINOv3 satellite | T350, resized to 256 | `out/emb4_*.npz` |
| E5 | DINOv3 web | T350, resized to 256 | `out/emb5_*.npz` |

E3 is the primary convml-tt arm (model read at the scale it was trained on); E3b is reported beside it so that the scale choice is visible.

Reduction: 29 principal components per arm, fitted without the outcome on the Terra scenes of sample A with enough valid tiles (as E and E2). Gains with all dimensions are reported as points.

E, E2, C0, CONV, CONVM, GEOM, SPL (amendment A1 knots), MP3, HIGH: unchanged, built by the original `s105_emb3_test.build()` imported in place.

## Rows
P1 rows of entries 38 and 39 (A = orig 4,659; B = r1 3,554; C = n1 5,978 before restriction), restricted to scenes with at least 4 of 24 valid T350 tiles (already required by E2) and at least 13 of 77 valid T180 tiles (the same share, rounded up). Row counts before and after are reported.

## Model
As entries 37 to 39, using the original project's own code (`s36_seek.ridge`, `_oof`, `_r2`): ridge (RidgeCV over logspace(-3, 4, 30), median imputation, standard scaling within training folds), leave one calendar year out, each sample separately; refit year-block bootstrap, 500 draws, seed 20261115. BOUNDED = point estimate > 0 and 2.5% bootstrap quantile > 0.

## Tests and readings
ALL = C0 + CONV + CONVM + GEOM + SPL + MP3 + HIGH, as entry 39. Each rule: the first name if bounded in at least 2 of 3 samples, else the second.

| Reading | Quantity | Names |
|---|---|---|
| R16_DOMAIN_MODEL | g_E3_over_CONV | DOMAIN_MODEL_BEYOND_METRICS / DOMAIN_MODEL_NOT_BEYOND_METRICS |
| R17_GENERAL_BEYOND_DOMAIN (primary) | g_E_over_CONV_E3 | GENERAL_ADDS_BEYOND_DOMAIN / GENERAL_NOT_BEYOND_DOMAIN |
| R18_DOMAIN_BEYOND_GENERAL | g_E3_over_CONV_E | DOMAIN_ADDS_BEYOND_GENERAL / DOMAIN_NOT_BEYOND_GENERAL |
| R19_DOMAIN_ALL | g_E3_over_ALL | DOMAIN_SURVIVES_ALL_CONTROLS / DOMAIN_NOT_BEYOND_ALL_CONTROLS |
| R20_SATELLITE_MODEL | g_E4_over_CONV | SATELLITE_MODEL_BEYOND_METRICS / SATELLITE_MODEL_NOT_BEYOND_METRICS |
| R21_SATELLITE_BEYOND_WEB_TWIN | g_E4_over_CONV_E5 | SATELLITE_ADDS_BEYOND_WEB_TWIN / SATELLITE_NOT_BEYOND_WEB_TWIN |
| R22_WEB_TWIN_BEYOND_SATELLITE | g_E5_over_CONV_E4 | WEB_TWIN_ADDS_BEYOND_SATELLITE / WEB_TWIN_NOT_BEYOND_SATELLITE |
| R23_SATELLITE_ALL | g_E4_over_ALL | SATELLITE_SURVIVES_ALL_CONTROLS / SATELLITE_NOT_BEYOND_ALL_CONTROLS |

Reported without a reading: g_E_over_CONV and g_E_over_ALL on the restricted rows (replication of entries 38 and 39); g_E5_over_CONV, g_E5_over_ALL; g_E3_over_C0, g_E3_over_CONVM; the E3b versions of R16 to R18; g_E_over_ALL_E3, g_E3_over_ALL_E; g_E against E4 and against E5 in both directions beyond CONV, and E against E4 beyond ALL; g_E, g_E3 and g_E4 beyond CONV within SHALLOW and within DEEP (entry 39 thresholds, unchanged); each new arm with all dimensions beyond CONV (point only).

How R16 to R18 combine, stated in advance:

| R16 | R17 | R18 | Description for the paper |
|---|---|---|---|
| beyond | not beyond | adds | The cloud-trained embedding carries what the general one carries, and more |
| beyond | adds | adds | Each carries prediction the other lacks |
| beyond | adds | not beyond | The general embedding carries what the cloud-trained one carries, and more |
| not beyond | adds | not beyond | The cloud-trained embedding does not predict the outcome beyond the metrics; the general one does |
| beyond | not beyond | not beyond | The two are interchangeable at this reduction |
| not beyond | not beyond | any | Conflicts with entries 38 and 39 on the restricted rows; checked as a pipeline or row-restriction fault before any reading is reported |

Any combination not listed is reported as found, reading by reading, with no summary description. R21 and R22 are read the same way for the satellite and web twins.

Interpretation limits written in advance:
- 29 components are taken from embeddings of 100 (E3), 384 (E) and 1,024 (E4, E5) dimensions; the all-dimension points are there for that reason.
- A convml-tt result below the general embedding does not separate "cloud-specific training carries less" from "a model trained on one region, one season and another sensor's composite transfers poorly". The paper states both.
- E4's training imagery is land at sub-metre scale; a result for E4 is a result for that satellite model, not for satellite training in general.

## Dry run
Outcomes replaced by standard-normal noise, 12 draws (`s109_emb4_test.py dry`). Any non-null reading is a pipeline fault to fix before freezing.

## Scripts (this folder)
- `scripts/emb_common.py`: tilings, validity rule, aggregation.
- `scripts/s107_embed_convml.py`: E3 and E3b. Runs in `env_convml` (Python 3.12.11, torch 2.5.1, numpy 1.26.4, pytorch-lightning 1.9.5, convml-tt 0.14.3).
- `scripts/s108_embed_dinov3.py`: E4 and E5. Runs with the original project's Python (timm 1.0.30), used and not modified.
- `scripts/s109_emb4_test.py`: the test. Runs with the original project's Python; imports the original `s105_emb3_test` and `s36_seek` in place, with bytecode writing off; writes only to this folder's `out/`.

## Original project untouched
A checksum over the modification time, size and path of every file in the original `out/` and `scripts/` was taken before any new code ran (`out/ORIG_state_before.txt`) and matched after a full original `build()` was run from this folder's settings. It is taken again at freezing and after the run.

## Freezing
At freezing this file is converted to `PROTOCOL_EMB4.json`; SHA-256 is recorded for the protocol, the scripts above, the embedding files, the weights file, and the original input files read by `build()`; the noise dry-run log is kept. Any later change is a declared amendment.

## Decisions taken (Russell, 2026-11-15: "go as you recommend")
1. E4 included, with its web-trained twin E5 as control.
2. Primary reading: R17.
3. convml-tt read at its training scale (E3), with the 350-pixel version (E3b) reported beside it.
4. Placement in the paper: main table and a short results subsection, decided after the run is read.
