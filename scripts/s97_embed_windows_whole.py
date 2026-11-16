"""Embedding follow-up (PROTOCOL_EMB): two more readings of every scene with the same DINOv2 ViT-S/14 as s81.
 EK (window-matched): the kernel's own windows (scene.valid_mask, scene.windows W=256, origin (0,0), up to 16), cut from the
    true-colour image, resized 256 -> 224, CLS; per scene the median and mean over windows. Answers review point 3 (do the two
    arms differ only in which part of the image they read).
 EW (whole scene): the whole 2100 x 1400 true-colour image resized to 336 x 224 (aspect kept; 24 x 16 patches, timm
    dynamic_img_size), CLS. Answers the scale question (structures larger than a tile).
Writes out/embw_{orig,r1,n1}.npz (fn, ek_med, ek_mean, n_win, ew) and appends timing to out/s97_log.txt."""
import os, sys, time, numpy as np, pandas as pd, torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import timm
sys.path.insert(0, 'scripts')
FEAT = {'orig': ('out/features.csv', 'data/scenes'), 'r1': ('out/features_r1.csv', 'data/scenes_r1'), 'n1': ('out/features_n1.csv', 'data/scenes_n1')}
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
NW = 16


def norm(a): return ((np.asarray(a, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


class DS(torch.utils.data.Dataset):
    def __init__(self, paths): self.p = paths
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        import scene
        win = np.zeros((NW, 3, 224, 224), np.float32); ok = np.zeros(NW, bool); whole = np.zeros((3, 224, 336), np.float32)
        try:
            im = Image.open(self.p[i]).convert('RGB')
            if im.size != (2100, 1400): im = im.resize((2100, 1400), Image.BICUBIC)
            whole = norm(im.resize((336, 224), Image.BICUBIC))
            a = np.asarray(im); g = np.asarray(im.convert('L'), np.float64)
            ws = scene.windows(scene.valid_mask(g), 256)
            for j, (y, x) in enumerate(ws[:NW]):
                win[j] = norm(Image.fromarray(a[y:y + 256, x:x + 256]).resize((224, 224), Image.BICUBIC)); ok[j] = True
        except Exception:
            pass
        return torch.from_numpy(win), torch.from_numpy(ok), torch.from_numpy(whole)


def run(mode, mw, mwh, dev, log):
    f, d = FEAT[mode]; fn = pd.read_csv(f, usecols=['fn']).fn.tolist()
    dl = torch.utils.data.DataLoader(DS([f"{d}/{x.replace('/', '__')}" for x in fn]), batch_size=4, num_workers=6)
    med, mean, nw, ew = [], [], [], []; t0 = time.time()
    with torch.no_grad():
        for k, (x, ok, wh) in enumerate(dl):
            b = x.shape[0]
            e = mw(x.reshape(-1, 3, 224, 224).to(dev)).float().cpu().numpy().reshape(b, NW, -1)
            ew.append(mwh(wh.to(dev)).float().cpu().numpy())
            for j in range(b):
                v = e[j][ok[j].numpy()]; nw.append(len(v))
                med.append(np.median(v, 0) if len(v) else np.full(e.shape[2], np.nan)); mean.append(v.mean(0) if len(v) else np.full(e.shape[2], np.nan))
            if k % 500 == 0: print(mode, k * 4, len(fn), round(time.time() - t0), flush=True)
    np.savez_compressed(f'out/embw_{mode}.npz', fn=np.array(fn), ek_med=np.array(med, np.float32), ek_mean=np.array(mean, np.float32), n_win=np.array(nw), ew=np.vstack(ew).astype(np.float32))
    log.write(f"{mode}\tscenes {len(fn)}\tseconds {time.time() - t0:.0f}\tzero_window_scenes {int((np.array(nw) == 0).sum())}\n"); log.flush()


if __name__ == '__main__':
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    mw = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=224).eval().to(dev)
    mwh = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, img_size=(224, 336)).eval().to(dev)
    log = open('out/s97_log.txt', 'a'); log.write(f"# {time.strftime('%Y-%m-%d %H:%M')} timm {timm.__version__} torch {torch.__version__} device {dev}\n")
    for m in (sys.argv[1:] or ['orig', 'r1', 'n1']): run(m, mw, mwh, dev, log)
    log.close()
