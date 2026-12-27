# Learned image embeddings as a baseline for cloud-organization metrics

Code, frozen protocols, results and the full working record for the preprint
*Learned image embeddings as a baseline for cloud-organization metrics: afternoon cloud change over the trade-wind oceans*
(Russell Parrish, Parallax Metrology; preprint draft, November 2026; not peer reviewed).

- **Paper:** [`PAPER.pdf`](PAPER.pdf), [`PAPER.html`](PAPER.html) (also at
  [parallaxmetrology.com](https://parallaxmetrology.com/Cloud_Organization_PAPER.html)); LaTeX source in [`paper/`](paper/).
- **Lab book:** [`LABBOOK.html`](LABBOOK.html). Every analysis in order, entries 1 to 41, including withdrawn readings and dead ends.

[Follow two cloud scenes for three hours](https://parallaxmetrology.com/trade-wind-clouds.html) and see what the satellite image adds beyond conventional measurements.

## The question

Mesoscale organization of trade-wind clouds is usually quantified with hand-designed metrics (Iorg, SCAI, COP and
others). From a morning MODIS Terra true-colour scene, which predicts the change in MODIS cloud fraction to the Aqua
overpass three hours later better: 13 standard organization metrics, or a pretrained image embedding?

Ridge regression, out of sample by calendar year, in three samples: A (2007-2017, three regions), B (eight additional
years, same regions) and C (2007-2017, three new regions).

## Results, in their bounded form

Gains are in out-of-sample R². "Bounded" means the point estimate and the 2.5% year-bootstrap quantile are both above zero.

1. **DINOv2 (ViT-S/14, web images) beyond the 13 metrics:** +0.069, +0.073, +0.045 (A, B, C), each bounded.
2. **Beyond every control together** (viewing geometry, nonlinear cover, the metrics recomputed on the MODIS cloud
   field, cloud optical and cloud-top properties, high cloud): +0.020, +0.023, +0.019, each bounded.
3. **A satellite-trained model (DINOv3 ViT-L/16, SAT-493M):** +0.105, +0.114, +0.066 beyond the metrics and +0.026,
   +0.029, +0.023 beyond every control, each bounded. It adds beyond a twin of the same architecture trained on web
   images in all three samples.
4. **A cloud-trained embedding (the triplet network of Denby 2020):** +0.005, +0.010, +0.010 beyond the metrics,
   bounded only in sample C. DINOv2 adds +0.061, +0.061, +0.040 beyond it.
5. **What the DINOv2 gain is:** named cloud retrievals reproduce about half of its reproducible extra prediction,
   which tracks higher, icier and less retrievable cloud. In scenes without high or ice cloud the gain is about half
   as large and is bounded only in the new regions.

**Not claimed:**
- anything under nonlinear models (boosted trees find little beyond cloud properties in two of three samples);
- that the gain is established for shallow cumulus alone;
- that satellite training in general helps (one satellite-trained model and one twin were tested), or why;
- that cloud-specific training does not help (one model, trained on one region, one season and another sensor).

## How the work was done

- Each confirmatory analysis was written as a protocol naming its readings, run once on random-normal outcomes, then
  hashed (SHA-256) with its scripts and inputs before the real run. Protocols are the `PROTOCOL_*.json` files with
  their `.sha256` lists; amendments are in [`PROTOCOL_AMENDMENTS.md`](PROTOCOL_AMENDMENTS.md) and
  `PROTOCOL_EMB3_A1.json`. Protocols were frozen locally, not registered publicly.
- The comparison was first built to test a deterministic structural reader of images (entries 1 to 34 of the lab
  book). The embedding outperforms it here; that record is kept.
- The further embeddings (results 3 and 4) were run on 15 November 2026 in a separate working folder, kept here as
  [`further-embeddings/`](further-embeddings/), with the earlier project read in place and not modified. Its protocol
  was hashed in draft, then frozen and run in two parts; part 2 was frozen with part 1's results known.
- Large language models (Claude, Anthropic; GPT, OpenAI) were used as research assistants: to write and run the
  analysis code, draft protocols, draft and edit text, and review the lab book and paper drafts. The author set the
  questions and constraints and is responsible for the content.

## Layout

| path | contents |
|---|---|
| `PAPER.pdf`, `PAPER.html`, `paper/` | the preprint, its LaTeX source, number macros and figures; `paper/main_original_20261103.tex` is the first draft |
| `LABBOOK.html` | the working record, entries 1 to 41 |
| `PROTOCOL_*.json`, `PROTOCOL_*.sha256`, `PROTOCOL_AMENDMENTS.md`, `DRAFT_PROTOCOL_*.md` | protocols, hash lists, amendments |
| `scripts/` | fetch, feature, test and figure scripts of entries 1 to 40 (`paper_numbers.py` writes every number in the paper from saved results) |
| `out/` | result files and logs (`*.json`, `*.txt`) written by those scripts |
| `further-embeddings/` | entry 41: draft and frozen protocols, scripts `s107` to `s114`, results, logs, and pictures from the outcome-free neighbour check |

## What is not here, and reproduction

- **Input data (about 73 GB)** are not redistributed. The fetch scripts re-create them from the public sources: NASA
  GIBS (imagery, cloud-fraction and cloud-property layers), MOD08_D3 and MYD08_D3 via NASA Harmony, ERA5 through the
  Open-Meteo archive, MERRA-2, CERES SSF1deg-Hour, CALIPSO. Several need a free NASA Earthdata login; the scripts read
  a token from `secrets/earthdata_token.txt`, which you supply.
- **Crowd labels** of Rasp et al. (2020) are not redistributed; obtain them from the original authors' release.
- **Large derived tables and embeddings** (`out/*.csv`, `out/*.npz`, about 1.8 GB) are not in this repository. Because
  of this, 26 of the 104 entries in the top-level checksum lists refer to files omitted here.
  Of the 78 remaining entries, 75 match directly. Three record earlier script versions. For the current
  `scene.py` and `s35_audit.py`, see [the amendments](PROTOCOL_AMENDMENTS.md). For `s105_emb3_test.py`,
  see [the amended list](PROTOCOL_EMB3_A1.sha256).
- **The structural reader** used in entries 1 to 34 (`vendor/kernel_1.0.0` in the working project) is not included
  here. Its coordinates derive from the Structural Topology Kernel, published at
  [parallaxmetrology/structural-topology-kernel](https://github.com/parallaxmetrology/structural-topology-kernel).
- **Lab-book and site builder scripts** are not included; `LABBOOK.html` is the built record.
- **Model weights:** DINOv2, CLIP and DINOv3 are fetched by `timm` at run time (DINOv3 under the DINOv3
  licence); the cloud-trained model is Zenodo record [10.5281/zenodo.23045532](https://doi.org/10.5281/zenodo.23045532)
  (CC-BY-4.0), loaded with `convml-tt` 0.14.3.
- The scripts in `further-embeddings/` hold the absolute path of the drive they ran on (`ORIG = ...`); set it to your
  copy of this repository's root. They are kept byte-identical to the hashed versions.

## Licence and citation

Code: MIT ([`LICENSE`](LICENSE)). Paper, lab book, figures and documentation: CC BY 4.0
([`LICENSE-CONTENT`](LICENSE-CONTENT)). Imagery in the figures and lab book is from NASA GIBS. To cite, see
[`CITATION.cff`](CITATION.cff).
