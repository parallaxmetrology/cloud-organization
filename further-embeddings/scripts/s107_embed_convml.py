"""EMB4 arm E3: convml-tt pretrained GOES-16 triplet model 'fixednorm-stage-2' (Denby 2020; Zenodo 10.5281/zenodo.23045532).
Run with this folder's env_convml (Python 3.12, torch < 2.6). Input 256 x 256, ImageNet normalisation (the package's
predict transform for resnet backbones), 100-d output of the model's forward pass in eval mode.
Two tilings in one pass over the scenes: T180 (scale-matched, about 200 km) -> out/emb3_{mode}.npz;
T350 (the tiles E and E2 were read on) -> out/emb3b_{mode}.npz. Each file: fn, med, mean, n_tiles.
Usage: s107_embed_convml.py [orig r1 n1] [--limit N]"""
import os, sys, time, platform, warnings, numpy as np, torch
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emb_common as C
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

if __name__ == '__main__':
    a = sys.argv[1:]; lim = int(a[a.index('--limit') + 1]) if '--limit' in a else None
    modes = [m for m in a if m in C.FEAT] or ['orig', 'r1', 'n1']
    from convml_tt.data.examples import PretrainedModel, load_pretrained_model
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = load_pretrained_model(PretrainedModel.FIXED_NORM_STAGE2, data_dir=f'{C.HERE}/weights/').eval().to(dev)
    os.makedirs(f'{C.HERE}/out', exist_ok=True)
    log = open(f'{C.HERE}/out/s107_log.txt', 'a')
    log.write(f"# {time.strftime('%Y-%m-%d %H:%M')} torch {torch.__version__} device {dev} {platform.machine()} model fixednorm-stage-2 limit {lim}\n")
    for mode in modes:
        fn, paths = C.terra_files(mode)
        if lim: fn, paths = fn[:lim], paths[:lim]
        dl = torch.utils.data.DataLoader(C.Tiles(paths, ['T180', 'T350'], 256, MEAN, STD), batch_size=2, num_workers=8)
        R = {k: ([], [], []) for k in ('T180', 'T350')}; t0 = time.time()
        with torch.no_grad():
            for k, (x1, ok1, x2, ok2) in enumerate(dl):
                for name, x, ok in (('T180', x1, ok1), ('T350', x2, ok2)):
                    b, n = x.shape[:2]
                    e = model(x.reshape(-1, 3, 256, 256).to(dev)).float().cpu().numpy().reshape(b, n, -1)
                    for j in range(b):
                        md, mn, nt = C.aggregate(e[j], ok[j].numpy()); R[name][0].append(md); R[name][1].append(mn); R[name][2].append(nt)
                if k % 250 == 0: print(mode, k * 2, len(paths), round(time.time() - t0), flush=True)
        suf = '' if not lim else '_limit'
        for name, tag in (('T180', 'emb3'), ('T350', 'emb3b')):
            np.savez_compressed(f'{C.HERE}/out/{tag}_{mode}{suf}.npz', fn=np.array(fn), med=np.array(R[name][0], np.float32),
                                mean=np.array(R[name][1], np.float32), n_tiles=np.array(R[name][2]))
        s = time.time() - t0
        log.write(f"{mode}\tscenes {len(paths)}\tseconds {s:.0f}\tper_scene_ms {1000 * s / len(paths):.1f}\tzero_tile_T180 {int((np.array(R['T180'][2]) == 0).sum())}\tzero_tile_T350 {int((np.array(R['T350'][2]) == 0).sum())}\n"); log.flush()
    log.close()
    os._exit(0)   # worker processes otherwise keep the interpreter alive after the files are written
