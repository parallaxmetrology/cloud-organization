"""H2H secondary: compute cost per scene of each arm on the same machine and the same 100 scenes (n1, every 120th),
one process, no other jobs running. CONV = mask + tile stats + window organization metrics (scene.read_scene without
the kernel); K = the kernel readings on the same windows; E = DINOv2 ViT-S/14 tiles on the Metal GPU and on the CPU.
Image decode is timed separately and shared by all arms. Writes out/s83_cost.json."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time, platform, numpy as np, pandas as pd, torch
sys.path.insert(0, 'scripts')
import scene, timm
from s81_embed import Tiles

fn = pd.read_csv('out/features_n1.csv', usecols=['fn']).fn.tolist()[::120][:100]
paths = [f"data/scenes_n1/{x.replace('/', '__')}" for x in fn]
W = 256
t = {'decode_gray': 0.0, 'CONV': 0.0, 'K': 0.0, 'E_tiles_prep': 0.0, 'E_mps': 0.0, 'E_cpu': 0.0}
for p in paths:
    a = time.perf_counter(); g = scene.load_gray(p); t['decode_gray'] += time.perf_counter() - a
    a = time.perf_counter()
    valid = scene.valid_mask(g); cm = scene.cloud_mask(g, valid); ws = scene.windows(valid, W)
    scene.tile_stats(g, valid, cm); [scene.window_metrics(g[y:y + W, x:x + W], cm[y:y + W, x:x + W]) for y, x in ws]
    t['CONV'] += time.perf_counter() - a
    a = time.perf_counter(); [scene.kernel_reading(g[y:y + W, x:x + W]) for y, x in ws]; t['K'] += time.perf_counter() - a
ds = Tiles(paths)
mods = {d: timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(d) for d in ('mps', 'cpu')}
torch.set_num_threads(1)
with torch.no_grad():
    mods['mps'](torch.zeros(24, 3, 224, 224, device='mps')); torch.mps.synchronize()
    for i in range(len(paths)):
        a = time.perf_counter(); x, ok = ds[i]; t['E_tiles_prep'] += time.perf_counter() - a
        a = time.perf_counter(); mods['mps'](x.to('mps')).cpu(); torch.mps.synchronize(); t['E_mps'] += time.perf_counter() - a
        if i < 20:
            a = time.perf_counter(); mods['cpu'](x); t['E_cpu'] += time.perf_counter() - a
out = {k: 1000 * v / (20 if k == 'E_cpu' else len(paths)) for k, v in t.items()}
out = {k + '_ms_per_scene': round(v, 1) for k, v in out.items()}
out.update(scenes=len(paths), E_cpu_scenes=20, threads=1, machine=f"{platform.machine()} Apple M1 Max 32 GB", torch=torch.__version__, timm=timm.__version__,
           note='E_tiles_prep includes RGB decode and resizing 24 tiles; decode_gray is the grey decode used by CONV and K')
json.dump(out, open('out/s83_cost.json', 'w'), indent=1); print(out)
