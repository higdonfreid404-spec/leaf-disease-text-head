"""End-to-end box-level mAP on the PlantDoc test photographs.

    python src/evaluate.py --det <leaf_detector.pt> phr_s0 phr_s1 phr_s2 phr_s3 phr_s4
--alpha 1 disables in-image aggregation; --min_conf 0.25 keeps only boxes above that detection confidence.
"""
import argparse, json
from collections import defaultdict
import numpy as np, torch, timm
from PIL import Image
import torchvision.transforms as T
from ultralytics import YOLO
from ultralytics.utils.metrics import box_iou
from common import PLANTDOC, RUNS, NC, CROP_OF, pad_square, expand, gt_boxes, match, mAP

CROP = torch.tensor(CROP_OF)
IMGS = sorted((PLANTDOC / 'test' / 'images').iterdir())


def leaf_boxes(weights):
    YOLO(weights).val(data=str(PLANTDOC / 'data.yaml'), split='test', imgsz=640, batch=16, workers=0, plots=False, verbose=False,
                      save_json=True, agnostic_nms=True, project=str(RUNS), name='leaf_boxes', exist_ok=True)
    by = defaultdict(list)
    for p in json.load(open(RUNS / 'leaf_boxes' / 'predictions.json')):
        x, y, w, h = p['bbox']; by[str(p['image_id'])].append((x, y, x + w, y + h, p['category_id'], p['score']))
    return by


def load(run):
    cfg = json.load(open(RUNS / run / 'config.json'))
    if cfg['head']:
        from model import TextHeadNet
        clf = TextHeadNet(nc=NC, init='rand')
    else:
        clf = timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=False, num_classes=NC)
    clf.load_state_dict(torch.load(RUNS / run / 'model.pt', map_location='cpu'))
    return clf.cuda().eval(), T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(*cfg['norm'])])


def leaf_probs(run, LB):
    clf, tf = load(run); R = []
    for ip in IMGS:
        im = Image.open(ip).convert('RGB'); W, H = im.size
        g = gt_boxes(PLANTDOC / 'test' / 'labels' / (ip.stem + '.txt'), W, H)
        pl = sorted(LB.get(ip.stem, []), key=lambda t: -t[5])[:100]
        pl = [t for t in pl if (lambda c: c[2] - c[0] >= 2 and c[3] - c[1] >= 2)(expand(*t[:4], W, H))]
        pl = torch.tensor(pl, dtype=torch.float32).reshape(-1, 6)
        p = torch.zeros((0, NC))
        if len(pl):
            x = [tf(pad_square(im.crop(expand(*b, W, H)))) for b in pl[:, :4].tolist()]
            with torch.no_grad():
                p = torch.cat([clf(torch.stack(x[i:i + 128]).cuda()).float().softmax(1).cpu() for i in range(0, len(x), 128)])
        R.append(dict(tb=torch.tensor([b[1:] for b in g], dtype=torch.float32).reshape(-1, 4), tc=torch.tensor([b[0] for b in g]).float(),
                      bx=pl[:, :4], sc=pl[:, 5], p=p))
    return R


def aggregate(p, c, alpha):
    """p~_i = alpha * p_i + (1 - alpha) * q,  q = sum_i c_i p_i / sum_i c_i over the boxes of one photograph."""
    if alpha >= 1 or len(p) == 0:
        return p
    return alpha * p + (1 - alpha) * (c[:, None] * p).sum(0) / c.sum()


def evaluate(R, alpha, min_conf):
    S = {1: [], 3: []}; within = cross = 0
    for r in R:
        m = r['sc'] >= min_conf
        tb, tc, bx, sc = r['tb'], r['tc'], r['bx'][m], r['sc'][m]
        p = aggregate(r['p'][m], sc, alpha)
        for k in (1, 3):
            if len(bx) == 0:
                S[k].append((np.zeros((0, 10), bool), np.zeros(0), np.zeros(0), tc.numpy())); continue
            pv, pi = p.topk(k, 1); b2 = bx.repeat_interleave(k, 0); c2 = pi.reshape(-1).float()
            tp = match(c2, tc, box_iou(tb, b2)) if len(tb) else np.zeros((len(b2), 10), bool)
            S[k].append((tp, (sc[:, None] * pv).reshape(-1).numpy(), c2.numpy(), tc.numpy()))
        if len(tb) and len(bx):
            iou = box_iou(tb, bx)
            for j in range(len(tb)):
                if (iou[j] >= 0.5).any():
                    b = torch.where(iou[j] >= 0.5, sc, torch.tensor(-1.)).argmax(); pc, gc = int(p[b].argmax()), int(tc[j])
                    if pc != gc:
                        within += int(CROP[pc] == CROP[gc]); cross += int(CROP[pc] != CROP[gc])
    return {'top3': mAP(S[3]), 'top1': mAP(S[1]), 'within_crop_errors': within, 'cross_crop_errors': cross}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--det', required=True)
    ap.add_argument('--alpha', type=float, default=0.5)
    ap.add_argument('--min_conf', type=float, default=0.0)
    a = ap.parse_args()
    LB = leaf_boxes(a.det); res = []
    for run in a.runs:
        res.append(evaluate(leaf_probs(run, LB), a.alpha, a.min_conf))
        print(run, json.dumps(res[-1]), flush=True)
    sd = lambda x: np.std(x, ddof=1) if len(x) > 1 else 0.0
    for key, f in [('mAP50', lambda r: r['top3'][0]), ('mAP50-95', lambda r: r['top3'][1]), ('mAP50 (top-1 class)', lambda r: r['top1'][0]),
                   ('within-crop errors', lambda r: r['within_crop_errors']), ('cross-crop errors', lambda r: r['cross_crop_errors'])]:
        x = [f(r) for r in res]; print(f'{key}: {np.mean(x):.2f} +- {sd(x):.2f}')


if __name__ == '__main__':
    main()
