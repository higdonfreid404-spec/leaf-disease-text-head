"""Train a recognition network on ground-truth leaf crops.

    python src/train_recognizer.py --name cnxt_s0 --seed 0                               # ConvNeXt-T baseline
    python src/train_recognizer.py --head phr --lr 2e-5 --name phr_s0 --seed 0           # ours (also: name, rand)
    python src/train_recognizer.py --head phr --lr 2e-5 --freeze_head 1 --name frz_s0 --seed 0
"""
import argparse, json, random
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from common import CROPS, RUNS, NC, pad_square


class Crops(Dataset):
    def __init__(self, df, tf):
        self.p, self.y, self.tf = df.crop_path.tolist(), df.cls_id.tolist(), tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        return self.tf(pad_square(Image.open(CROPS / self.p[i]).convert('RGB'))), self.y[i]


def predict(model, dl):
    model.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl:
            P.append(model(x.cuda()).softmax(1).cpu()); Y.append(y)
    return torch.cat(P), torch.cat(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--head', default='', choices=['', 'phr', 'name', 'rand'])
    ap.add_argument('--freeze_head', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', required=True)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = RUNS / a.name; out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CROPS / 'meta.csv')
    if a.head:
        from model import TextHeadNet, CLIP_MEAN as mean, CLIP_STD as std
        model = TextHeadNet(nc=NC, init=a.head, seed=a.seed).cuda()
        groups = [{'params': list(model.visual.parameters()), 'lr': a.lr, 'weight_decay': 0.05},
                  {'params': [model.w, model.logit_scale], 'lr': a.lr * 10, 'weight_decay': 0.0}]
        if a.freeze_head:
            model.w.requires_grad_(False); model.logit_scale.requires_grad_(False); groups = groups[:1]
        opt = torch.optim.AdamW(groups); max_lr = [g['lr'] for g in groups]
    else:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        model = timm.create_model('convnext_tiny.fb_in22k_ft_in1k', pretrained=True, num_classes=NC).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05); max_lr = a.lr
    tr_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                       T.ColorJitter(0.2, 0.2, 0.1, 0.0), T.ToTensor(), T.Normalize(mean, std)])
    ev_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean, std)])
    dls = {s: DataLoader(Crops(df[df.split == s], tr_tf if s == 'train' else ev_tf), batch_size=a.bs, shuffle=(s == 'train'),
                         num_workers=6, drop_last=(s == 'train'), pin_memory=True) for s in ['train', 'valid', 'test']}
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=a.epochs * len(dls['train']), pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(a.epochs):
        model.train()
        for x, y in dls['train']:
            loss = crit(model(x.cuda()), y.cuda())
            loss.backward(); opt.step(); sched.step(); opt.zero_grad()
        P, Y = predict(model, dls['valid'])
        print(f'epoch {ep + 1}  val acc {(P.argmax(1) == Y).float().mean():.4f}', flush=True)
    torch.save(model.state_dict(), out / 'model.pt')
    P, Y = predict(model, dls['test'])
    torch.save({'probs': P, 'y': Y}, out / 'test_crops.pt')
    json.dump({'head': a.head, 'norm': [list(mean), list(std)]}, open(out / 'config.json', 'w'))
    print(f'test accuracy on ground-truth crops {(P.argmax(1) == Y).float().mean():.4f}')


if __name__ == '__main__':
    main()
