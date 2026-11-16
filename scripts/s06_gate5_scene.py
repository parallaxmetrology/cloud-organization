"""Gate 5 rerun on the multi-window scene representation (scene.py). No outcomes.
Conditions applied to the whole tile, then read with read_scene():
  base, jpeg_q40, worldview (2026 re-render), blur_1p5, grid_shift (window grid offset W/2),
  resize_half (tile x0.5, windows W/2). Plus Terra vs Aqua (real field, ~3 h later).
Score = median over tiles |cond - base| / SD across the 6 Aqua base scenes.
Window size chosen on stability only: the W with more coordinates under 0.5 on every control.
"""
import sys, io, json
import numpy as np
from multiprocessing import Pool
from PIL import Image
from scipy.ndimage import gaussian_filter
sys.path.insert(0, 'scripts'); import scene

man = json.load(open('data/tiles/MANIFEST.json'))
TAGS = [m['tag'] for m in man]

def conds(tag):
    g = scene.load_gray(f'data/tiles/{tag}_zooniverse.jpeg')
    buf = io.BytesIO(); Image.fromarray(g.astype(np.uint8)).save(buf, 'JPEG', quality=40)
    half = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((1050, 700), Image.BILINEAR), np.float64)
    return dict(base=g, jpeg_q40=np.asarray(Image.open(io.BytesIO(buf.getvalue())), np.float64),
                worldview=scene.load_gray(f'data/tiles/{tag}_worldview.jpeg'),
                blur_1p5=gaussian_filter(g, 1.5), grid_shift=g, resize_half=half)

def job(args):
    tag, W, c = args
    a = conds(tag)[c]
    if c == 'grid_shift': return tag, W, c, scene.read_scene(a, W, W // 2, W // 2)
    if c == 'resize_half': return tag, W, c, scene.read_scene(a, W // 2)
    return tag, W, c, scene.read_scene(a, W)

if __name__ == '__main__':
    C = ['base', 'jpeg_q40', 'worldview', 'blur_1p5', 'grid_shift', 'resize_half']
    jobs = [(t, W, c) for W in (192, 256) for t in TAGS for c in C]
    with Pool(10) as p:
        res = p.map(job, jobs, chunksize=1)
    R = {}
    for t, W, c, r in res: R.setdefault(str(W), {}).setdefault(t, {})[c] = r
    json.dump(R, open('out/s06_scene_readings.json', 'w'), indent=1, default=float)
    aqua = [t for t in TAGS if t.startswith('Aqua')]
    summary = {}
    for W, RW in R.items():
        keys = [k for k in RW[TAGS[0]]['base'] if k not in ('n_windows',)]
        tab = {}
        for k in keys:
            vals = [RW[t]['base'].get(k, np.nan) for t in aqua]
            sd = np.nanstd(vals, ddof=1)
            row = {'sd': float(sd)}
            for c in C[1:]:
                d = [abs(RW[t][c].get(k, np.nan) - RW[t]['base'].get(k, np.nan)) / sd for t in TAGS] if sd > 0 else [np.nan]
                row[c] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
            row['terra_vs_aqua'] = float(np.nanmedian([abs(RW['Aqua' + t[4:]]['base'].get(k, np.nan) - RW['Terra' + t[4:]]['base'].get(k, np.nan)) / sd for t in aqua])) if sd > 0 else np.nan
            tab[k] = row
        stable = [k for k, r in tab.items() if all(r[c] < 0.5 for c in ['jpeg_q40', 'worldview', 'blur_1p5', 'grid_shift'])]
        summary[W] = dict(table=tab, stable=stable,
                          n_stable_kernel=sum(k.startswith('k_') for k in stable),
                          n_windows=[RW[t]['base']['n_windows'] for t in TAGS])
        print(W, 'stable kernel coords:', summary[W]['n_stable_kernel'], '/ 50; stable comparator:',
              [k for k in stable if not k.startswith('k_')])
    json.dump(summary, open('out/s06_gate5_summary.json', 'w'), indent=1, default=float)
