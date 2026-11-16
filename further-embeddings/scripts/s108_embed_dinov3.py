"""EMB4 arms E4 and E5: DINOv3 ViT-L/16, satellite-trained (timm 'vit_large_patch16_dinov3.sat493m', SAT-493M) and its
web-trained twin (timm 'vit_large_patch16_dinov3.lvd1689m', LVD-1689M). Same architecture and training method; the
training data differ. Weights from timm's Hugging Face repositories (DINOv3 licence). Run with the original project's
Python environment (timm 1.0.30), which is used and not modified.
Tiling T350 (as E and E2), tiles resized to the models' configured input size (256), each model's own normalisation
from its timm configuration, class-token features (num_classes=0), tile median and mean.
Writes out/emb4_{mode}.npz (satellite) and out/emb5_{mode}.npz (web). One model per pass over the scenes.
Usage: s108_embed_dinov3.py sat|web [orig r1 n1] [--limit N]"""
import os, sys, time, platform, warnings, numpy as np, torch, timm
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emb_common as C
ARM = {'sat': ('vit_large_patch16_dinov3.sat493m', 'emb4'), 'web': ('vit_large_patch16_dinov3.lvd1689m', 'emb5')}

if __name__ == '__main__':
    a = sys.argv[1:]; lim = int(a[a.index('--limit') + 1]) if '--limit' in a else None
    name, tag = ARM[a[0]]; modes = [m for m in a[1:] if m in C.FEAT] or ['orig', 'r1', 'n1']
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = timm.create_model(name, pretrained=True, num_classes=0).eval().to(dev)
    cfg = model.pretrained_cfg; size = cfg['input_size'][-1]
    os.makedirs(f'{C.HERE}/out', exist_ok=True)
    log = open(f'{C.HERE}/out/s108_log.txt', 'a')
    log.write(f"# {time.strftime('%Y-%m-%d %H:%M')} timm {timm.__version__} torch {torch.__version__} device {dev} {platform.machine()} model {name} input {size} mean {cfg['mean']} std {cfg['std']} limit {lim}\n")
    for mode in modes:
        fn, paths = C.terra_files(mode)
        if lim: fn, paths = fn[:lim], paths[:lim]
        dl = torch.utils.data.DataLoader(C.Tiles(paths, ['T350'], size, cfg['mean'], cfg['std']), batch_size=2, num_workers=8)
        med, mean, nt = [], [], []; t0 = time.time()
        with torch.no_grad():
            for k, (x, ok) in enumerate(dl):
                b, n = x.shape[:2]
                e = model(x.reshape(-1, 3, size, size).to(dev)).float().cpu().numpy().reshape(b, n, -1)
                for j in range(b):
                    md, mn, c = C.aggregate(e[j], ok[j].numpy()); med.append(md); mean.append(mn); nt.append(c)
                if k % 250 == 0: print(a[0], mode, k * 2, len(paths), round(time.time() - t0), flush=True)
        suf = '' if not lim else '_limit'
        np.savez_compressed(f'{C.HERE}/out/{tag}_{mode}{suf}.npz', fn=np.array(fn), med=np.array(med, np.float32), mean=np.array(mean, np.float32), n_tiles=np.array(nt))
        s = time.time() - t0
        log.write(f"{mode}\tscenes {len(paths)}\tseconds {s:.0f}\tper_scene_ms {1000 * s / len(paths):.1f}\tzero_tile_scenes {int((np.array(nt) == 0).sum())}\n"); log.flush()
    log.close()
    os._exit(0)   # worker processes otherwise keep the interpreter alive after the files are written
