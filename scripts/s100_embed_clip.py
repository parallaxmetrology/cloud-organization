"""Second embedding model for PROTOCOL_EMB2 (entry 38): CLIP ViT-B/16 (timm 'vit_base_patch16_clip_224.openai',
language-image contrastive weights from OpenAI, different data and objective from DINOv2). Identical tiling and
aggregation to s81 (copied); only the model, its normalisation and the output names change.
Original s81 description follows.
Each true-colour scene (2100 x 1400) is cut into a 6 x 4 grid of 350-px tiles (about the kernel's window scale);
tiles with >= 10% no-data (near-black) pixels are skipped; each tile is resized to 224, normalised (ImageNet stats)
and embedded (CLS, 384-d). Per scene: median and mean over valid tiles (median matches the kernel's window medians).
Writes out/emb_{orig,r1,n1}.npz (fn, med, mean, n_tiles) and out/s81_log.txt (timing, hardware).
Usage: s81_embed.py [orig r1 n1]"""
import os, sys, time, platform, numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True   # as the kernel's decoder (cv2) reads truncated JPEGs
import timm
FEAT = {'orig': ('out/features.csv', 'data/scenes'), 'r1': ('out/features_r1.csv', 'data/scenes_r1'), 'n1': ('out/features_n1.csv', 'data/scenes_n1')}
GX, GY, T = 6, 4, 350
MEAN, STD = np.array([0.48145466, 0.4578275, 0.40821073], np.float32), np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        try:
            im = Image.open(self.p[i]).convert('RGB')
        except Exception:
            return torch.zeros(GX * GY, 3, 224, 224), torch.zeros(GX * GY, dtype=torch.bool)
        if im.size != (2100, 1400): im = im.resize((2100, 1400), Image.BICUBIC)
        a = np.asarray(im)
        out, ok = [], []
        for y in range(GY):
            for x in range(GX):
                t = a[y * T + 0:(y + 1) * T, x * T:(x + 1) * T]
                ok.append((t.max(axis=2) < 8).mean() < 0.10)
                r = np.asarray(Image.fromarray(t).resize((224, 224), Image.BICUBIC), np.float32) / 255
                out.append(((r - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(out)), torch.tensor(ok)


def run(mode, model, dev, log):
    f, d = FEAT[mode]
    fn = pd.read_csv(f, usecols=['fn']).fn.tolist()
    paths = [f"{d}/{x.replace('/', '__')}" for x in fn]
    dl = torch.utils.data.DataLoader(Tiles(paths), batch_size=4, num_workers=8, persistent_workers=False)
    med, mean, nt = [], [], []; t0 = time.time()
    with torch.no_grad():
        for k, (x, ok) in enumerate(dl):
            b = x.shape[0]
            e = model(x.reshape(-1, 3, 224, 224).to(dev)).float().cpu().numpy().reshape(b, GX * GY, -1)
            for j in range(b):
                v = e[j][ok[j].numpy()]
                nt.append(len(v))
                if len(v) == 0: med.append(np.full(e.shape[2], np.nan)); mean.append(np.full(e.shape[2], np.nan)); continue
                med.append(np.median(v, 0)); mean.append(v.mean(0))
            if k % 250 == 0: print(mode, k * 4, len(paths), round(time.time() - t0), flush=True)
    np.savez_compressed(f'out/emb2_{mode}.npz', fn=np.array(fn), med=np.array(med, np.float32), mean=np.array(mean, np.float32), n_tiles=np.array(nt))
    s = time.time() - t0
    log.write(f"{mode}\tscenes {len(paths)}\tseconds {s:.0f}\tper_scene_ms {1000 * s / len(paths):.1f}\tzero_tile_scenes {int((np.array(nt) == 0).sum())}\n"); log.flush()


if __name__ == '__main__':
    modes = sys.argv[1:] or ['orig', 'r1', 'n1']
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = timm.create_model('vit_base_patch16_clip_224.openai', pretrained=True, num_classes=0).eval().to(dev)
    log = open('out/s100_log.txt', 'a')
    log.write(f"# {time.strftime('%Y-%m-%d %H:%M')} timm {timm.__version__} torch {torch.__version__} device {dev} {platform.machine()} {platform.processor()} model vit_base_patch16_clip_224.openai grid {GX}x{GY} tile {T}\n")
    for m in modes: run(m, model, dev, log)
    log.close()
