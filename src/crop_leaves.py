"""python src/crop_leaves.py  -- cut every annotated leaf (box enlarged by 10%) and write CROPS/meta.csv."""
import csv
import yaml
from PIL import Image
from common import PLANTDOC, CROPS, expand, gt_boxes

names = yaml.safe_load(open(PLANTDOC / 'data.yaml'))['names']
CROPS.mkdir(parents=True, exist_ok=True)
with open(CROPS / 'meta.csv', 'w', newline='') as f:
    wr = csv.writer(f)
    wr.writerow(['crop_path', 'split', 'src_image', 'cls_id'])
    for split in ['train', 'valid', 'test']:
        for ii, ip in enumerate(sorted((PLANTDOC / split / 'images').iterdir())):
            if ip.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
                continue
            im = Image.open(ip).convert('RGB')
            W, H = im.size
            for k, (c, *box) in enumerate(gt_boxes(PLANTDOC / split / 'labels' / (ip.stem + '.txt'), W, H)):
                x1, y1, x2, y2 = expand(*box, W, H)
                if min(x2 - x1, y2 - y1) < 8:
                    continue
                sub = CROPS / split / names[c].replace(' ', '_')
                sub.mkdir(parents=True, exist_ok=True)
                cp = sub / f'{split}_{ii:05d}_{k:03d}.jpg'
                im.crop((x1, y1, x2, y2)).save(cp, quality=95)
                wr.writerow([str(cp.relative_to(CROPS)), split, ip.name, c])
