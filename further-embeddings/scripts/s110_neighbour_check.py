"""Outcome-free check of a new embedding: do scenes that are close in the embedding look alike?
New code, 2026-11-15. Reads an embedding file from this folder's out/ and scene images in place from the original
project; reads no outcome, no feature table column other than nothing at all (file names come from the embedding file).
Usage: s110_neighbour_check.py emb3 [orig]
For 6 query scenes (seeded choice among scenes with enough valid tiles), shows the query, its 4 nearest scenes by
cosine distance on the standardised tile-median embedding (excluding scenes of the same region within 5 days, which are
often the same cloud field), and the farthest scene. Writes out/s110_neighbours_{tag}_{mode}.png and prints summary
numbers: PCA variance shares, and how often the nearest scene is from the same region or the same season."""
import os, sys, re, datetime as dt, numpy as np
from PIL import Image, ImageDraw
ORIG = '/Volumes/Temp_flex/cloud-organization'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else 'orig'
DIRS = {'orig': 'data/scenes', 'r1': 'data/scenes_r1', 'n1': 'data/scenes_n1'}
NMIN = {'emb3': 13}.get(tag, 4)
e = np.load(f'{HERE}/out/{tag}_{mode}.npz', allow_pickle=True)
ok = e['n_tiles'] >= NMIN
fn = e['fn'][ok]; M = e['med'][ok].astype(np.float64)
Z = (M - M.mean(0)) / (M.std(0) + 1e-12)
ev = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2; ev /= ev.sum()
print(tag, mode, 'scenes', len(fn), 'dims', M.shape[1])
print('variance share: first component %.3f, first 5 %.3f, first 29 %.3f; components for 90%%: %d' % (ev[0], ev[:5].sum(), ev[:29].sum(), int(np.searchsorted(np.cumsum(ev), 0.9)) + 1))
U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
reg = np.array([x.split('_')[0] for x in fn]); sea = np.array([x.split('_')[1] for x in fn])
day = np.array([dt.date(int(d[:4]), int(d[4:6]), int(d[6:])).toordinal() for d in (re.search(r'(\d{8})_', x).group(1) for x in fn)])
S = U @ U.T
excl = (reg[:, None] == reg[None, :]) & (np.abs(day[:, None] - day[None, :]) <= 5)   # includes the scene itself
Sx = np.where(excl, -np.inf, S); nn = Sx.argmax(1)
print('nearest scene (beyond 5 days in the same region): same region %.3f (share of scenes by region: %s); same season %.3f' % (
    (reg[nn] == reg).mean(), {r: round(float((reg == r).mean()), 3) for r in np.unique(reg)}, (sea[nn] == sea).mean()))
rng = np.random.default_rng(20261115); q = np.sort(rng.choice(len(fn), 6, replace=False))
W, H, P = 300, 200, 6
sheet = Image.new('RGB', (6 * (W + P) + P, len(q) * (H + P + 14) + P + 16), 'white'); d = ImageDraw.Draw(sheet)
for j, t in enumerate(['query', 'nearest 1', 'nearest 2', 'nearest 3', 'nearest 4', 'farthest']): d.text((P + j * (W + P), 2), t, fill='black')
def thumb(name): return Image.open(f"{ORIG}/{DIRS[mode]}/{name.replace('/', '__')}").convert('RGB').resize((W, H), Image.BICUBIC)
for i, k in enumerate(q):
    near = np.argsort(-Sx[k])[:4]; far = int(S[k].argmin())
    for j, n in enumerate([k, *near, far]):
        x, y = P + j * (W + P), 16 + P + i * (H + P + 14)
        sheet.paste(thumb(fn[n]), (x, y))
        d.text((x, y + H + 1), '%s %s %s  cos %.2f' % (reg[n], sea[n], dt.date.fromordinal(int(day[n])).isoformat(), S[k, n]), fill='black')
out = f'{HERE}/out/s110_neighbours_{tag}_{mode}.png'; sheet.save(out); print('wrote', out)
