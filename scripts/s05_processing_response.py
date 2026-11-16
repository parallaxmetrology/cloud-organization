"""Gate 5: processing response of all 50 frozen-release coordinates on the 12 sample tiles.
No labels, no disagreement values, no CERES are read here.

Declared base representation (this pass):
  labelers' JPEG -> PIL 'L' gray -> fixed W x W window inside the swath-gap-free area,
  placed at the valid position nearest the tile centre. W = largest square that fits
  in every sample tile (floored to a multiple of 16).
Perturbations (same specimen):
  with_gaps   full tile incl. black swath wedge (contamination check, not a control)
  resize_half window resized x0.5 (bilinear)
  jpeg_q40    window re-encoded at JPEG quality 40
  blur_1p5    Gaussian sigma 1.5 px
  contrast    affine 0.8*I + 20
  shift_64    window moved 64 px (nearest valid shifted position)
  worldview   same window from the 2026 Worldview re-render (other processing chain)
Specimen change: Terra vs Aqua base windows, same date+region (~3 h apart).
Score per coordinate and condition: median over tiles of |x_cond - x_base| / SD_between_fields(base),
SD over the 6 Aqua base windows (6 independent fields; rough).
"""
import json, importlib.util, io, warnings
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_erosion
warnings.filterwarnings('ignore', category=FutureWarning)

spec = importlib.util.spec_from_file_location('kernel', 'vendor/kernel_1.0.0/kernel.py')
k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
COLS = list(k.COORDINATES)
man = json.load(open('data/tiles/MANIFEST.json'))

def gray(path):
    return np.asarray(Image.open(path).convert('L'), np.float64)

def valid_mask(g):
    v = g >= 3  # swath gap is pure black
    return binary_erosion(v, iterations=8)

def window_positions(v, W):
    # integral image: positions whose W x W window is fully valid
    ii = np.pad(np.cumsum(np.cumsum(~v, 0), 1), ((1, 0), (1, 0)))
    bad = ii[W:, W:] - ii[:-W, W:] - ii[W:, :-W] + ii[:-W, :-W]
    return np.argwhere(bad == 0)  # (y, x) top-left

def largest_W(v, step=16):
    lo, hi = 64, min(v.shape)
    while hi - lo > step:
        mid = (lo + hi) // 2
        if len(window_positions(v[::4, ::4], mid // 4)): lo = mid
        else: hi = mid
    return lo // step * step

def nearest_centre(pos, shape, W, avoid=None):
    c = np.array([(shape[0] - W) / 2, (shape[1] - W) / 2])
    if avoid is not None:
        d = np.abs(np.linalg.norm(pos - avoid, axis=1) - 64)
        return pos[np.argmin(d)]
    return pos[np.argmin(np.linalg.norm(pos - c, axis=1))]

def read(a):
    r = k.measure(a)
    return {c: (r['fields'][c]['value'] if r['fields'][c]['valid'] else np.nan) for c in COLS}

tiles = {m['tag']: gray(f"data/tiles/{m['tag']}_zooniverse.jpeg") for m in man}
masks = {t: valid_mask(g) for t, g in tiles.items()}
W = min(largest_W(v) for v in masks.values())
print('window W =', W)

R = {}
for m in man:
    t = m['tag']; g = tiles[t]; v = masks[t]
    pos = window_positions(v, W)
    y, x = nearest_centre(pos, g.shape, W)
    y2, x2 = nearest_centre(pos, g.shape, W, avoid=np.array([y, x]))
    win = g[y:y + W, x:x + W]
    wv = gray(f"data/tiles/{t}_worldview.jpeg")[y:y + W, x:x + W]
    buf = io.BytesIO(); Image.fromarray(win.astype(np.uint8)).save(buf, 'JPEG', quality=40)
    conds = {
        'base': win,
        'with_gaps': g,
        'resize_half': np.asarray(Image.fromarray(win.astype(np.uint8)).resize((W // 2, W // 2), Image.BILINEAR), np.float64),
        'jpeg_q40': np.asarray(Image.open(io.BytesIO(buf.getvalue())), np.float64),
        'blur_1p5': gaussian_filter(win, 1.5),
        'contrast': 0.8 * win + 20,
        'shift_64': g[y2:y2 + W, x2:x2 + W],
        'worldview': wv,
    }
    R[t] = {c: read(a) for c, a in conds.items()}
    R[t]['_window'] = dict(y=int(y), x=int(x), shift_y=int(y2), shift_x=int(x2), gap_frac=float((g < 3).mean()))
    print(t, 'done')

json.dump(R, open('out/s05_readings.json', 'w'), indent=1, default=float)

aqua = [t for t in R if t.startswith('Aqua')]
sd = {c: np.nanstd([R[t]['base'][c] for t in aqua], ddof=1) for c in COLS}
conds = ['with_gaps', 'resize_half', 'jpeg_q40', 'blur_1p5', 'contrast', 'shift_64', 'worldview']
table = {}
for c in COLS:
    row = {'sd_between': float(sd[c])}
    for cd in conds:
        d = [abs(R[t][cd][c] - R[t]['base'][c]) / sd[c] if sd[c] > 0 else np.nan for t in R]
        row[cd] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
    pairs = [(f'Aqua{t[4:]}', f'Terra{t[4:]}') for t in aqua]
    row['terra_vs_aqua'] = float(np.nanmedian([abs(R[a]['base'][c] - R[b]['base'][c]) / sd[c] for a, b in pairs])) if sd[c] > 0 else np.nan
    row['invalid_base'] = int(sum(np.isnan(R[t]['base'][c]) for t in R))
    table[c] = row
json.dump(dict(W=W, table=table), open('out/s05_table.json', 'w'), indent=1)
