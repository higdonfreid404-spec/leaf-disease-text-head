import os
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid

ROOT = Path(__file__).resolve().parents[1]
PLANTDOC = Path(os.environ.get('PLANTDOC', ROOT / 'datasets/PlantDoc-Roboflow')).expanduser()
CROPS = Path(os.environ.get('CROPS', ROOT / 'datasets/PlantDoc-crops')).expanduser()
RUNS = Path(os.environ.get('RUNS', ROOT / 'runs')).expanduser()
TEXT = ROOT / 'data/symptoms.json'

NC = 30
CROP_OF = [0, 0, 0, 1, 1, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7, 8, 8, 9, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12]
IOUV = torch.linspace(0.5, 0.95, 10)


def pad_square(im):
    w, h = im.size
    s = max(w, h)
    canvas = Image.new('RGB', (s, s), (124, 116, 104))
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return canvas


def expand(x1, y1, x2, y2, W, H, margin=0.1):
    w, h = x2 - x1, y2 - y1
    return (max(0, int(round(x1 - margin * w))), max(0, int(round(y1 - margin * h))),
            min(W, int(round(x2 + margin * w))), min(H, int(round(y2 + margin * h))))


def gt_boxes(label_path, W, H):
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().split('\n'):
        p = line.split()
        if len(p) != 5:
            continue
        c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((c, (xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H))
    return out


def match(pred_cls, true_cls, iou):
    correct = np.zeros((pred_cls.shape[0], 10), dtype=bool)
    iou = (iou * (true_cls[:, None] == pred_cls)).cpu().numpy()
    for i, thr in enumerate(IOUV.tolist()):
        m = np.array(np.nonzero(iou >= thr)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def mAP(stats):
    tp, conf, pc, tc = [np.concatenate(x, 0) for x in zip(*stats)]
    ap = ap_per_class(tp, conf, pc, tc)[5]
    return float(ap[:, 0].mean() * 100), float(ap.mean() * 100)
