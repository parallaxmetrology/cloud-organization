"""Writes LABBOOK.html in THIS folder: the original project's LABBOOK.html (read in place, not modified) with entry 41
(EMB4, both parts, and the post hoc checks) inserted before the Receipts section and one sentence added to the overview.
Numbers are read from out/s109_emb4_p1.json, out/s109_emb4_p2.json and out/s112_secondary.json. New code, 2026-11-15."""
import os, json, hashlib
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = '/Volumes/Temp_flex/cloud-organization'
P1 = json.load(open(f'{HERE}/out/s109_emb4_p1.json')); P2 = json.load(open(f'{HERE}/out/s109_emb4_p2.json')); SEC = json.load(open(f'{HERE}/out/s112_secondary.json'))
D1 = json.load(open(f'{HERE}/out/s109_emb4_p1_dry.json')); D2 = json.load(open(f'{HERE}/out/s109_emb4_p2_dry.json'))
MS = ('orig', 'r1', 'n1')
sha = lambda f: hashlib.sha256(open(f'{HERE}/{f}', 'rb').read()).hexdigest()


def cell(P, m, g, key='P1'):
    t = P['tasks'][f'{key}_{m}']; return f"<td>{t['point'][g]:+.4f}{'<b>*</b>' if t['bounded'][g] else ''}<br><small>{t['ci95'][g][0]:+.4f} to {t['ci95'][g][1]:+.4f}</small></td>"


def table(P, rows, key='P1'):
    h = ''.join(f"<th>{'ABC'[i]}: {m} (n={P['tasks'][f'{key}_{m}']['n']:,})</th>" for i, m in enumerate(MS))
    return ("<div class='wrap'><table><tr><th>gain</th>" + h + "</tr>" +
            ''.join(f"<tr><td style='text-align:left'>{lab}<br><small>{g}</small></td>" + ''.join(cell(P, m, g, key) for m in MS) + "</tr>" for lab, g in rows) + "</table></div>")


def dry(D): return max(abs(v) for t in D['tasks'].values() for g, v in t['point'].items() if g.startswith('g_')), sum(b for t in D['tasks'].values() for b in t['bounded'].values())


R = P1['readings'] | P2['readings']
rd = ''.join(f"<tr><td style='text-align:left'>{k}</td><td style='text-align:left'>{v}</td></tr>" for k, v in R.items())
sub = lambda P, g: ''.join(f"<tr><td style='text-align:left'>{nm.lower()} · {g}</td>" + ''.join(cell(P, m, g, nm) for m in MS) + "</tr>" for nm in ('SHALLOW', 'DEEP'))
ad1, ad2 = P1['secondary_all_dims'], P2['secondary_all_dims']
alld = ''.join(f"<tr><td style='text-align:left'>{lab}</td>" + ''.join(f"<td>{d[m][k]:+.4f}</td>" for m in MS) + "</tr>" for lab, d, k in (
    ('convml-tt, 200 km tiles, 100 dimensions', ad1, 'g_E3_alldims_over_CONV'), ('convml-tt, 350-px tiles, 100 dimensions', ad1, 'g_E3b_alldims_over_CONV'),
    ('DINOv3 satellite, 1,024 dimensions', ad2, 'g_E4_alldims_over_CONV'), ('DINOv3 web twin, 1,024 dimensions', ad2, 'g_E5_alldims_over_CONV')))
NM = {'E': 'DINOv2', 'E4': 'DINOv3 satellite', 'E5': 'DINOv3 web twin'}
yr = ''.join(f"<tr><td style='text-align:left'>{NM[a]}</td>" + ''.join(
    f"<td>{SEC[m][a]['years_positive']} of {SEC[m][a]['years']}<br><small>{min(SEC[m][a]['by_year'].values()):+.3f} to {max(SEC[m][a]['by_year'].values()):+.3f}</small></td>" for m in MS) + "</tr>" for a in ('E', 'E4', 'E5'))
rg = ''.join(f"<tr><td style='text-align:left'>{NM[a]}</td>" + ''.join(
    "<td>" + ', '.join(f"{v['gain']:+.3f}" for v in SEC[m][a]['by_region'].values()) + "</td>" for m in MS) + "</tr>" for a in ('E', 'E4', 'E5'))
pc = ''.join(f"<tr><td style='text-align:left'>{NM[a]} · {lab}</td>" + ''.join(f"<td>{SEC[m]['pca'][k if k else a]:+.4f}</td>" for m in MS) + "</tr>"
             for a in ('E4', 'E5') for lab, k in (('5 components', f'{a}_pca5'), ('10', f'{a}_pca10'), ('29 (as frozen)', None), ('64', f'{a}_pca64'), ('128', f'{a}_pca128'), ('all 1,024', f'{a}_all')))
above = ', '.join(f"{SEC[m]['years_E4_above_E']} of {SEC[m]['E']['years']}" for m in MS)
nnE = SEC['outcome_free_nearest_scene_same_region_DINOv2_sampleA']
d1, d2 = dry(D1), dry(D2)
rows = P1['rows']
rec = ''.join(f"<tr><td><code>{f}</code></td><td><code>{sha(f)}</code></td></tr>" for f in (
    'DRAFT_PROTOCOL_EMB4_rev2_snapshot.md', 'PROTOCOL_EMB4_P1.json', 'PROTOCOL_EMB4_P1.sha256', 'PROTOCOL_EMB4_P2.json', 'PROTOCOL_EMB4_P2.sha256',
    'scripts/emb_common.py', 'scripts/s107_embed_convml.py', 'scripts/s108_embed_dinov3.py', 'scripts/s109_emb4_test.py', 'scripts/s110_neighbour_check.py',
    'scripts/s112_secondary_emb4.py', 'out/s109_emb4_p1.json', 'out/s109_emb4_p2.json', 'out/s109_emb4_p1_dry.json', 'out/s109_emb4_p2_dry.json', 'out/s112_secondary.json',
    'weights/fixednorm-stage-2.torch.pkl', 'ORIGINAL_INPUTS.sha256'))

ENTRY = f"""
<h1 style="margin-top:56px">Entry 41: a cloud-trained embedding, and a satellite-trained embedding with its web-trained twin (frozen, two parts)</h1>
<div class="meta">2026-11-15 · working folder <code>cloud-organization-domain-embedding</code>, separate from this project; this project's files were read in place and not modified · draft protocol hashed before any run (DRAFT_PROTOCOL_EMB4_rev2.sha256), then PROTOCOL_EMB4_P1.json and PROTOCOL_EMB4_P2.json, each hashed after a noise dry run · scripts s107 (convml-tt features), s108 (DINOv3 features), s109 (test), s110 (outcome-free check), s112 (post hoc) · ridge, leave one year out, year-block bootstrap 500 draws, seed 20261115; <b>*</b> = bounded</div>

<h2>197. Question and setting</h2>
<ul>
<li>The paper draft's limitations stated that satellite-pretrained models were not tested, and its discussion named them as a further test. The draft cites Denby (2020), whose triplet-trained network describes cloud organization from GOES-16 imagery.</li>
<li>Three embeddings were added on the rows, outcome, comparator and model of entries 38 and 39: E3, the published convml-tt model (Zenodo 10.5281/zenodo.23045532, CC-BY-4.0; 100 dimensions); E4, DINOv3 ViT-L/16 distilled on SAT-493M (timm <code>vit_large_patch16_dinov3.sat493m</code>; 1,024 dimensions); E5, the same architecture distilled on web images (<code>.lvd1689m</code>), as the control that holds architecture and training method fixed.</li>
<li>The line was closed at entry 34. This entry was opened at Russell's request on 2026-11-15, in a new folder so that everything earlier stays reproducible as it was. Unmodified copies of this project's scripts and of PROTOCOL_EMB2, EMB3, EMB3_A1 and H2H are kept there with their hashes; the corpus and outputs were read in place.</li>
<li>A checksum over modification time, size and path of every file in this project's out/ and scripts/ was taken before any new code ran and matched after each run (3de44e65d345&hellip;); the SHA-256 of 422 input files was recorded and re-verified at each freezing.</li>
</ul>

<h2>198. Features</h2>
<ul>
<li>convml-tt (E3): loaded with convml-tt 0.14.3 in a separate Python 3.12 environment; output 100 dimensions; 11,755,684 parameters, closer to a ResNet-18 backbone than to the ResNet-34 named in Denby (2020); used as published. Training data, from Denby (2020): 200 km tiles (256 px) of GOES-16 channel 1-3 composites, tropical Atlantic 60W-30W, 10N-30N, November 2018 to January 2019, 10,000 triplets.</li>
<li>E3 was read on an 11 x 7 grid of 180-pixel tiles (about 200 km, the model's training scale), and as E3b on the 6 x 4 grid of 350-pixel tiles used for the other embeddings. E4 and E5 were read on the 350-pixel grid. Tiles resized to 256 px; tile validity rule and tile median as s81; 29 principal components per arm fitted without the outcome on sample-A Terra scenes.</li>
<li>All 14,535 Terra scenes of the three samples were embedded. Scenes with no valid tile: 65, 47 and 28 (350-px grid). Time per scene on a laptop GPU: 0.27 s for both convml-tt tilings together; 1.2 to 1.9 s for each DINOv3 model.</li>
<li>Rows: {rows['orig']['rows_emb4']:,} of {rows['orig']['rows_entry39']:,} (A), {rows['r1']['rows_emb4']:,} of {rows['r1']['rows_entry39']:,} (B), {rows['n1']['rows_emb4']:,} of {rows['n1']['rows_entry39']:,} (C), after requiring at least 13 of 77 valid 180-px tiles.</li>
</ul>

<h2>199. Outcome-free checks before freezing</h2>
<ul>
<li>For each new embedding, sample A: each scene's nearest scene by cosine distance on the standardised tile-median embedding, excluding scenes of the same region within 5 days (s110). Share of scenes whose nearest scene is from the same region: convml-tt 0.50 (200 km tiles) and 0.47 (350 px); DINOv3 satellite 0.90; DINOv3 web twin 0.87. Region shares of the scenes are 0.40, 0.20 and 0.40. Computed afterwards in the same way for DINOv2 (s112): {nnE['share']:.2f}.</li>
<li>Components needed for 90% of the variance: 9 (convml-tt, 200 km), 17 (convml-tt, 350 px), 172 (DINOv3 satellite), 174 (web twin). The 29 components hold 96%, 93%, 77% and 80%.</li>
<li>Pictures of six seeded query scenes with their four nearest and one farthest scene were inspected (out/s110_neighbours_*.png). Nearly every scene has a swath gap and a sun-glint band.</li>
<li>The comparator contains region-season indicators and the all-controls set contains region-by-phase geometry, unchanged.</li>
</ul>

<h2>200. Protocol, split and dry runs</h2>
<ul>
<li>The draft (revision 2) named eight readings, R16 to R23, with R17 (DINOv2 beyond metrics and the cloud-trained embedding) as primary, a table of how R16 to R18 combine, and interpretation limits. It was hashed with its scripts at 2026-11-15T14:19:42Z, before any new embedding was related to an outcome.</li>
<li>The convml-tt features were complete about ten hours before the DINOv3 features. With Russell's agreement the protocol was split: part 1 holds every quantity with no DINOv3 block (R16 to R19); part 2 every quantity with one (R20 to R23). Rows, model, seed, readings and rules are those of the hashed draft. Part 2 was frozen with part 1's results known.</li>
<li>Changes to the test script after the draft hash and before part 1 was frozen: the p1/p2 split; a restore of sys.argv after this project's build() (the first part-1 dry run stopped before any computation because spawned workers could not read the part); the all-dimension points restricted to the part's own arms. The script was not changed between part 1 and part 2.</li>
<li>Noise dry runs (12 draws): part 1, {d1[1]} bounded gains, largest |point| {d1[0]:.4f}; part 2, {d2[1]} bounded gains, largest |point| {d2[0]:.4f}. All eight readings null on noise.</li>
</ul>

<h2>201. Part 1: the cloud-trained embedding</h2>
{table(P1, [('convml-tt beyond metrics (R16)', 'g_E3_over_CONV'), ('DINOv2 beyond metrics + convml-tt (R17, primary)', 'g_E_over_CONV_E3'), ('convml-tt beyond metrics + DINOv2 (R18)', 'g_E3_over_CONV_E'),
              ('convml-tt beyond all controls (R19)', 'g_E3_over_ALL'), ('DINOv2 beyond metrics, these rows', 'g_E_over_CONV'), ('DINOv2 beyond all controls, these rows', 'g_E_over_ALL'),
              ('convml-tt over comparator', 'g_E3_over_C0'), ('convml-tt beyond MODIS-field metrics', 'g_E3_over_CONVM'), ('convml-tt 350 px beyond metrics', 'g_E3b_over_CONV'),
              ('DINOv2 beyond metrics + convml-tt 350 px', 'g_E_over_CONV_E3b'), ('convml-tt 350 px beyond metrics + DINOv2', 'g_E3b_over_CONV_E'),
              ('DINOv2 beyond all controls + convml-tt', 'g_E_over_ALL_E3'), ('convml-tt beyond all controls + DINOv2', 'g_E3_over_ALL_E')])}
<div class='wrap'><table><tr><th>subset · gain</th><th>A</th><th>B</th><th>C</th></tr>{sub(P1, 'g_E3_over_CONV')}{sub(P1, 'g_E_over_CONV')}</table></div>
<ul>
<li>The pre-stated description for this combination of R16 to R18: "The cloud-trained embedding does not predict the outcome beyond the metrics; the general one does."</li>
<li>The cloud-trained embedding is bounded beyond the metrics and beyond all controls in sample C only. Sample C's regions all lie outside its training domain; region 1 (samples A and B) lies almost entirely inside it, and its training months fall within sample B's years.</li>
<li>Run time 72 minutes (shared with the DINOv3 feature job); results out/s109_emb4_p1.json.</li>
</ul>

<h2>202. Part 2: the satellite-trained embedding and its web-trained twin</h2>
{table(P2, [('satellite beyond metrics (R20)', 'g_E4_over_CONV'), ('satellite beyond metrics + twin (R21)', 'g_E4_over_CONV_E5'), ('twin beyond metrics + satellite (R22)', 'g_E5_over_CONV_E4'),
              ('satellite beyond all controls (R23)', 'g_E4_over_ALL'), ('twin beyond metrics', 'g_E5_over_CONV'), ('twin beyond all controls', 'g_E5_over_ALL'),
              ('DINOv2 beyond metrics + satellite', 'g_E_over_CONV_E4'), ('satellite beyond metrics + DINOv2', 'g_E4_over_CONV_E'),
              ('DINOv2 beyond metrics + twin', 'g_E_over_CONV_E5'), ('twin beyond metrics + DINOv2', 'g_E5_over_CONV_E'),
              ('DINOv2 beyond all controls + satellite', 'g_E_over_ALL_E4'), ('satellite beyond all controls + DINOv2', 'g_E4_over_ALL_E')])}
<div class='wrap'><table><tr><th>subset · gain</th><th>A</th><th>B</th><th>C</th></tr>{sub(P2, 'g_E4_over_CONV')}</table></div>
<p>All dimensions in place of 29 components, beyond comparator and image-mask metrics (point only):</p>
<div class='wrap'><table><tr><th>arm</th><th>A</th><th>B</th><th>C</th></tr>{alld}</table></div>
<ul>
<li>Run time 49 minutes; results out/s109_emb4_p2.json.</li>
<li>In sample A the lower bound of the twin's gain beyond metrics and the satellite model (R22) is +0.0004.</li>
</ul>

<h2>203. Readings</h2>
<div class='wrap'><table><tr><th>reading</th><th>result</th></tr>{rd}</table></div>

<h2>204. Post hoc: years, regions and component counts (not frozen, no readings)</h2>
<p>s112, in the form of s102 (entry 38): gain beyond comparator and image-mask metrics within each subset of the pooled out-of-fold predictions.</p>
<div class='wrap'><table><tr><th>held-out years with positive gain<br><small>range over years</small></th><th>A</th><th>B</th><th>C</th></tr>{yr}</table></div>
<div class='wrap'><table><tr><th>by region (1, 2, 3 or 4, 5, 6)</th><th>A</th><th>B</th><th>C</th></tr>{rg}</table></div>
<div class='wrap'><table><tr><th>components</th><th>A</th><th>B</th><th>C</th></tr>{pc}</table></div>
<ul><li>Held-out years in which the satellite model's gain is above DINOv2's: {above} (A, B, C).</li></ul>

<h2>205. Method notes</h2>
<ul>
<li>With this entry's bootstrap seed and rows, the lower bound of DINOv2's gain in shallow scenes of sample A is +0.0009; in entry 39's frozen run it was -0.0008. Entry 39's reading (R12) stands as frozen.</li>
<li>The last two lines of PROTOCOL_EMB4_P2.sha256 (the DINOv3 weight files) are written with "~" for the home directory, which <code>shasum -c</code> does not expand; they verify with the path expanded (note beside the file). The frozen file was left as written.</li>
<li>The draft protocol said in advance that E4's training imagery is land at sub-metre scale and that a result for E4 is a result for that model, not for satellite training in general.</li>
<li>A draft revision of the paper (new section, Table 4, Figure 5, appendix rows; title changed to "Learned image embeddings as a baseline&hellip;") was built on 2026-11-15 in the working folder (paper_rev/); the 3 November paper folder in this project is unchanged.</li>
</ul>
<div class="wrap"><table><tr><th>file (working folder)</th><th>SHA-256</th></tr>{rec}</table></div>

"""

s = open(f'{ORIG}/LABBOOK.html').read()
a = "entry 40 (frozen) asks how much of the embedding's extra prediction named measures reproduce."
assert s.count(a) == 1 and s.count('<h2>Receipts</h2>') == 1
s = s.replace(a, a + " Entry 41 (frozen, two parts, 2026-11-15) tests a cloud-trained embedding and a satellite-trained embedding with its web-trained twin; it was run in a separate working folder, with this project's files read and not modified.")
s = s.replace('<h2>Receipts</h2>', ENTRY + '<h2>Receipts</h2>')
open(f'{HERE}/LABBOOK.html', 'w').write(s); print('wrote LABBOOK.html', len(s))
