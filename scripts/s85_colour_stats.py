"""H2H follow-up (post hoc): a cheap colour-only arm. Per scene, over valid pixels (not near-black no-data):
mean, SD, 10th and 90th percentiles of R, G, B; mean and SD of HSV saturation; mean of (B - R) and (G - R).
No spatial or structural information. Writes out/colour_{orig,r1,n1}.csv."""
import sys, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
FEAT = {'orig': ('out/features.csv', 'data/scenes'), 'r1': ('out/features_r1.csv', 'data/scenes_r1'), 'n1': ('out/features_n1.csv', 'data/scenes_n1')}


def one(args):
    fn, path = args
    out = {'fn': fn}
    try:
        a = np.asarray(Image.open(path).convert('RGB').reduce(2), np.float32) / 255
    except Exception:
        return out
    v = a.max(axis=2) >= 8 / 255
    if v.mean() < 0.05: return out
    p = a[v]
    for j, c in enumerate('RGB'):
        out.update({f'col_{c}_mean': p[:, j].mean(), f'col_{c}_sd': p[:, j].std(), f'col_{c}_p10': np.percentile(p[:, j], 10), f'col_{c}_p90': np.percentile(p[:, j], 90)})
    mx, mn = p.max(1), p.min(1); sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    out.update(col_sat_mean=sat.mean(), col_sat_sd=sat.std(), col_BmR=(p[:, 2] - p[:, 0]).mean(), col_GmR=(p[:, 1] - p[:, 0]).mean())
    return out


if __name__ == '__main__':
    for m in (sys.argv[1:] or ['orig', 'r1', 'n1']):
        f, d = FEAT[m]
        fn = pd.read_csv(f, usecols=['fn']).fn.tolist()
        with Pool(4) as pool:
            R = pool.map(one, [(x, f"{d}/{x.replace('/', '__')}") for x in fn], chunksize=16)
        pd.DataFrame(R).to_csv(f'out/colour_{m}.csv', index=False); print(m, len(R), flush=True)
