"""BioCLIP image encoder with a cosine head whose class weights are initialized from text (phr), class names (name) or at random (rand)."""
import json
import torch, torch.nn as nn, torch.nn.functional as F
import open_clip
from common import TEXT

CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


class TextHeadNet(nn.Module):
    def __init__(self, arch='hf-hub:imageomics/bioclip', nc=30, init='phr', seed=0):
        super().__init__()
        clip, _, _ = open_clip.create_model_and_transforms(arch)
        self.visual = clip.visual
        with torch.no_grad():
            if init in ('phr', 'name'):
                tok = open_clip.get_tokenizer(arch)
                W = []
                for c in json.load(open(TEXT))['classes']:
                    ps = [f'a photo of a {c["name"]}, {p}.' for p in c['phrases']] if init == 'phr' else [f'a photo of a {c["name"]}.']
                    e = F.normalize(clip.encode_text(tok(ps)).float(), dim=-1).mean(0)
                    W.append(F.normalize(e, dim=-1))
                W = torch.stack(W)
            else:
                g = torch.Generator().manual_seed(1000 + seed)
                W = F.normalize(torch.randn(nc, clip.visual.output_dim, generator=g), dim=-1)
        self.w = nn.Parameter(W.clone())
        self.logit_scale = nn.Parameter(clip.logit_scale.detach().clone())
        del clip

    def forward(self, x):
        f = F.normalize(self.visual(x), dim=-1)
        return self.logit_scale.exp().clamp(max=100) * f @ F.normalize(self.w, dim=-1).T
