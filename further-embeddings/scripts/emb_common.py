"""Shared tiling for the EMB4 embedding arms (DRAFT_PROTOCOL_EMB4.md). New code, 2026-11-15; derived from
from_original/scripts/s81_embed.py and s100_embed_clip.py (tile validity rule, tile median and mean unchanged).
Reads scenes in place from the original project (ORIG) and never writes there. Terra scenes only: the P1 rows and the
PCA fit of the original analyses use Terra scenes only.
Tilings:
  T350: the original 6 x 4 grid of 350-px tiles (about 385 km), as E and E2.
  T180: 11 x 7 grid of 180-px tiles (about 200 km at 0.01 degree per pixel), centred in the 2100 x 1400 scene
        (offsets 60 px in x, 70 px in y). 200 km is the tile size the convml-tt model was trained on (Denby 2020).
A tile is valid when fewer than 10% of its pixels are near-black (max channel < 8), as s81."""
import os, numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
ORIG = '/Volumes/Temp_flex/cloud-organization'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = {'orig': ('out/features.csv', 'data/scenes'), 'r1': ('out/features_r1.csv', 'data/scenes_r1'), 'n1': ('out/features_n1.csv', 'data/scenes_n1')}
TILINGS = {'T350': (6, 4, 350, 0, 0), 'T180': (11, 7, 180, 60, 70)}


def terra_files(mode):
    f, d = FEAT[mode]
    fn = [x for x in pd.read_csv(f'{ORIG}/{f}', usecols=['fn']).fn.tolist() if '_Terra/' in x]
    return fn, [f"{ORIG}/{d}/{x.replace('/', '__')}" for x in fn]


class Tiles(torch.utils.data.Dataset):
    """Per scene and tiling: tensor (n_tiles, 3, size, size), normalised, and a validity mask."""
    def __init__(self, paths, tilings, size, mean, std):
        self.p, self.tl, self.size = paths, tilings, size
        self.mean, self.std = np.array(mean, np.float32), np.array(std, np.float32)

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        try:
            im = Image.open(self.p[i]).convert('RGB')
            if im.size != (2100, 1400): im = im.resize((2100, 1400), Image.BICUBIC)
            a = np.asarray(im)
        except Exception:
            a = None
        res = []
        for name in self.tl:
            gx, gy, t, ox, oy = TILINGS[name]
            if a is None:
                res += [torch.zeros(gx * gy, 3, self.size, self.size), torch.zeros(gx * gy, dtype=torch.bool)]; continue
            out, ok = [], []
            for y in range(gy):
                for x in range(gx):
                    tile = a[oy + y * t:oy + (y + 1) * t, ox + x * t:ox + (x + 1) * t]
                    ok.append((tile.max(axis=2) < 8).mean() < 0.10)
                    r = np.asarray(Image.fromarray(tile).resize((self.size, self.size), Image.BICUBIC), np.float32) / 255
                    out.append(((r - self.mean) / self.std).transpose(2, 0, 1))
            res += [torch.from_numpy(np.stack(out)), torch.tensor(ok)]
        return tuple(res)


def aggregate(e, ok):
    """e (n_tiles, d), ok (n_tiles,) -> median, mean over valid tiles, n valid."""
    v = e[ok]
    if len(v) == 0: return np.full(e.shape[1], np.nan), np.full(e.shape[1], np.nan), 0
    return np.median(v, 0), v.mean(0), len(v)
