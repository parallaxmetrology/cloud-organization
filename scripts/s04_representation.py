"""Gate 1 representation: does a fresh Worldview re-render reproduce the tile the labelers saw?"""
import json, numpy as np
from PIL import Image
man = json.load(open('data/tiles/MANIFEST.json')); res = []
for m in man:
    z = np.asarray(Image.open(f"data/tiles/{m['tag']}_zooniverse.jpeg").convert('RGB'), float)
    w = np.asarray(Image.open(f"data/tiles/{m['tag']}_worldview.jpeg").convert('RGB'), float)
    gz, gw = z.mean(2), w.mean(2)
    res.append(dict(tag=m['tag'], shape_z=list(z.shape), shape_w=list(w.shape),
        mean_abs_diff=round(float(np.abs(gz - gw).mean()), 2), corr=round(float(np.corrcoef(gz.ravel(), gw.ravel())[0, 1]), 4),
        frac_pix_diff_gt10=round(float((np.abs(gz - gw) > 10).mean()), 4),
        black_frac_z=round(float((gz < 3).mean()), 4), black_frac_w=round(float((gw < 3).mean()), 4)))
for r in res: print(r)
json.dump(res, open('out/s04_representation.json', 'w'), indent=1)
# contact sheet: zooniverse top row, worldview bottom row, first 6 tags
tags = [m['tag'] for m in man][:6]
th = [Image.open(f'data/tiles/{t}_{k}.jpeg').resize((420, 280)) for k in ('zooniverse', 'worldview') for t in tags]
sheet = Image.new('RGB', (420 * 6, 560))
for i, im in enumerate(th): sheet.paste(im, ((i % 6) * 420, (i // 6) * 280))
sheet.save('out/contact_sheet.jpg', quality=85)
