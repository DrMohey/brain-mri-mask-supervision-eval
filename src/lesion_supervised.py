"""Brain-MRI lesion-supervised classification.

Three interventions tested in a controlled protocol:
  baseline: image-only DeiT-Tiny (no auxiliary lesion prediction),
  multitask: same backbone with supervised predicted tumor-mask decoder,
  lesion_guided: multitask + differentiable lesion-weighted patch classifier.

All models receive ONLY an MRI image at inference. Ground-truth masks are used
only in training loss and held-out evaluation of segmentation quality.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class ToyEncoder(nn.Module):
    """SMOKE TEST ONLY. Never report this encoder as a medical study."""
    def __init__(self, image_size=96, dim=48, num_classes=3):
        super().__init__()
        if image_size % 16:
            raise ValueError('Toy image size must be multiple of 16')
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 16, 16)
        n = (image_size // 16) ** 2
        self.num_prefix_tokens = 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1+n, dim))
        self.blocks = nn.Sequential(nn.TransformerEncoderLayer(dim, 3, dim*2, batch_first=True, norm_first=True))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.num_features = dim
    def forward_features(self, x):
        z = self.patch_embed.proj(x).flatten(2).transpose(1,2)
        z = torch.cat([self.cls_token.expand(len(x),-1,-1), z], dim=1)
        return self.norm(self.blocks(z + self.pos_embed))
    def forward_head(self, tokens):
        return self.head(tokens[:,0])


class LesionSupervisedViT(nn.Module):
    def __init__(self, method='lesion_guided', backbone='deit', pretrained=True,
                 image_size=224, gate_weight=0.4):
        super().__init__()
        if method not in ('baseline','multitask','lesion_guided'):
            raise ValueError('Unknown method: '+str(method))
        if backbone == 'toy':
            encoder = ToyEncoder(image_size)
        elif backbone == 'deit':
            if image_size != 224:
                raise ValueError('DeiT-Tiny requires the 224x224 Cheng cache')
            try:
                import timm
            except ImportError as e:
                raise ImportError('Install timm: .\\.venv\\Scripts\\python.exe -m pip install timm') from e
            encoder = timm.create_model('deit_tiny_patch16_224', pretrained=pretrained,
                                        num_classes=3, img_size=image_size)
        else:
            raise ValueError('backbone must be deit or toy')
        self.encoder = encoder
        self.method = method
        self.gate_weight = float(gate_weight)
        self.prefix = int(getattr(encoder, 'num_prefix_tokens', 1))
        dim = int(encoder.num_features)
        self.mask_head = None
        self.region_classifier = None
        if method != 'baseline':
            self.mask_head = nn.Sequential(
                nn.Conv2d(dim, 128, 3, padding=1),
                nn.GroupNorm(8, 128), nn.GELU(),
                nn.Conv2d(128, 64, 3, padding=1),
                nn.GELU(), nn.Conv2d(64, 1, 1)
            )
            if method == 'lesion_guided':
                self.region_classifier = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3))

    def forward(self, x, uniform_gate=False):
        tok = self.encoder.forward_features(x)
        if tok.ndim != 3:
            raise ValueError('This experiment requires ViT token embeddings: (B, N, C)')
        global_logits = self.encoder.forward_head(tok)
        if self.method == 'baseline':
            return global_logits, None
        patches = tok[:, self.prefix:, :]
        b, n, d = patches.shape
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError('Patch-token count must form a square grid')
        fmap = patches.transpose(1,2).reshape(b, d, side, side)
        mask_low = self.mask_head(fmap)  # B x 1 x 14 x 14 for DeiT
        mask_logits = F.interpolate(mask_low, size=x.shape[-2:],mode='bilinear',align_corners=False)
        if self.method == 'multitask':
            return global_logits, mask_logits
        if uniform_gate:
            weights = torch.full((b,n),1/n,device=patches.device,dtype=patches.dtype)
        else:
            # Positive, normalized lesion weights. Fully predicted from the MRI.
            # No expert mask can enter the classification forward pass.
            scores = 0.05 + 0.95 * torch.sigmoid(mask_low.flatten(1))
            weights = scores / scores.sum(dim=1,keepdim=True).clamp_min(1e-8)
        lesion_feature = (patches * weights.unsqueeze(-1)).sum(dim=1)
        logits = global_logits + self.gate_weight * self.region_classifier(lesion_feature)
        return logits, mask_logits


def mask_loss(logits, target, positive_weight=4.):
    """Balanced BCE plus differentiable soft Dice (not a faithfulness measure)."""
    if logits is None:
        raise ValueError('Mask loss requires predicted mask logits')
    pw = torch.tensor([positive_weight],device=logits.device,dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    p = torch.sigmoid(logits)
    dims=(1,2,3)
    dice = 1.0 - ((2*(p*target).sum(dims)+1) / (p.sum(dims)+target.sum(dims)+1)).mean()
    return bce, dice


def training_objective(model,x,m,y,seg_weight=0.5,dice_weight=0.5,positive_weight=4.):
    logits,mask_logits = model(x)
    ce = F.cross_entropy(logits,y)
    if mask_logits is None:
        return ce, {'ce':float(ce.detach()),'bce':0.,'dice_loss':0.}
    bce,dice = mask_loss(mask_logits,m,positive_weight)
    objective = ce + seg_weight * (bce + dice_weight*dice)
    return objective, {'ce':float(ce.detach()),'bce':float(bce.detach()),
                       'dice_loss':float(dice.detach())}
