"""Adaptive lesion-aware feature fusion for Cheng brain-MRI experiments.

Three comparable trained methods:
  global_only     = supervised lesion decoder + global CLS features
  lesion_only     = supervised lesion decoder + predicted-mask-weighted token features
  adaptive_fusion = supervised lesion decoder + learned global/local feature fusion

Expert masks influence the TRAINING loss and retrospective evaluation only.
The classification forward pass receives MRI x alone at all times.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from .lesion_supervised import ToyEncoder, mask_loss

METHODS = ('global_only', 'lesion_only', 'adaptive_fusion')

class LesionAwareFusionViT(nn.Module):
    def __init__(self, method='adaptive_fusion', backbone='deit', pretrained=True,
                 image_size=224, min_global_fraction=0.2, roi_power=2.0):
        super().__init__()
        if method not in METHODS:
            raise ValueError(f'Unknown method: {method}')
        if not 0 <= min_global_fraction < 0.5:
            raise ValueError('min_global_fraction must lie in [0,0.5)')
        if roi_power < 1.0:
            raise ValueError('roi_power must be >= 1')
        if backbone == 'toy':
            encoder = ToyEncoder(image_size)
        elif backbone == 'deit':
            if image_size != 224:
                raise ValueError('DeiT-Tiny requires a 224x224 cache')
            import timm
            encoder = timm.create_model('deit_tiny_patch16_224', pretrained=pretrained,
                                        num_classes=3, img_size=image_size)
        else:
            raise ValueError('backbone must be deit or toy')
        self.encoder = encoder
        self.method = method
        self.backbone = backbone
        self.prefix = int(getattr(encoder, 'num_prefix_tokens', 1))
        dim = int(encoder.num_features)
        self.min_global_fraction = float(min_global_fraction)
        self.roi_power = float(roi_power)
        self.mask_head = nn.Sequential(
            nn.Conv2d(dim, 128, 3, padding=1),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(), nn.Conv2d(64, 1, 1)
        )
        self.global_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.lesion_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.gate_net = nn.Sequential(nn.Linear(2*dim, dim//2), nn.GELU(),
                                      nn.Linear(dim//2, 1))
        self.interaction = nn.Linear(dim, dim, bias=False)
        self.fused_norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, 3)

    def forward(self, x: torch.Tensor, intervention: str = 'native',
                return_aux: bool = False):
        if intervention not in ('native','uniform_roi','shifted_roi',
                                'global_branch_only','lesion_branch_only'):
            raise ValueError('Unknown test-time intervention')
        tokens = self.encoder.forward_features(x)
        if tokens.ndim != 3:raise ValueError('Expected B x tokens x channels')
        global_token = tokens[:, 0, :]
        patches = tokens[:, self.prefix:, :]
        b,n,c = patches.shape
        h=math.isqrt(n)
        if h*h != n:raise ValueError('Patch count must form a square grid')
        feature_map=patches.transpose(1,2).reshape(b,c,h,h)
        mask_low=self.mask_head(feature_map)
        pred_mask=F.interpolate(mask_low,size=x.shape[-2:],mode='bilinear',align_corners=False)
        mask_prob=torch.sigmoid(mask_low).flatten(1)
        if intervention=='uniform_roi':
            weights=torch.full_like(mask_prob,1.0/n)
        else:
            weights=(mask_prob.clamp_min(1e-6))**self.roi_power
            if intervention=='shifted_roi':
                # Deterministic spatial misalignment; retains histogram and area.
                weights=weights.reshape(b,h,h).roll(shifts=h//2,dims=2).flatten(1)
            weights=weights/weights.sum(1,keepdim=True).clamp_min(1e-8)
        local_token=(weights.unsqueeze(-1)*patches).sum(1)
        global_f=self.global_proj(global_token)
        lesion_f=self.lesion_proj(local_token)
        raw_gate=torch.sigmoid(self.gate_net(torch.cat([global_f,lesion_f],dim=-1)))
        low=self.min_global_fraction
        alpha=low+(1.0-2.0*low)*raw_gate
        fused=alpha*global_f + (1-alpha)*lesion_f
        fused=fused + 0.15*torch.tanh(self.interaction(global_f*lesion_f))
        fused=self.fused_norm(fused)
        if intervention=='global_branch_only':
            final=global_f
        elif intervention=='lesion_branch_only':
            final=lesion_f
        elif self.method=='global_only':
            final=global_f
        elif self.method=='lesion_only':
            final=lesion_f
        else:
            final=fused
        logits=self.classifier(final)
        if return_aux:
            # No expert mask is used to create these quantities.
            aux={'mean_alpha_global':alpha.mean().detach(),
                 'mean_mask_probability':mask_prob.mean().detach(),
                 'roi_entropy':(-(weights*weights.clamp_min(1e-12).log()).sum(1)).mean().detach()}
            return logits,pred_mask,aux
        return logits,pred_mask


def fusion_objective(model,x,m,y,seg_weight=0.5,dice_weight=0.5,positive_weight=4.0):
    logits,mask_logits=model(x)
    ce=F.cross_entropy(logits,y)
    bce,dice=mask_loss(mask_logits,m,positive_weight)
    total=ce+seg_weight*(bce+dice_weight*dice)
    return total, {'ce':float(ce.detach()),'bce':float(bce.detach()),'dice_loss':float(dice.detach())}
