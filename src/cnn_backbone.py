"""ResNet-50 (CNN) backbone for the matched global / lesion / fusion comparison.

The adapter exposes the same interface the fusion model expects from DeiT:
``forward_features(x) -> B x (1 + K) x C`` with one prefix token, so
``LesionAwareFusionViT.forward`` is reused unchanged:

* global token  = global average pool of the last feature map (the standard
  ResNet classification feature, i.e. the CNN analogue of the CLS token);
* patch tokens  = the K = 14 x 14 = 196 spatial positions of layer4 computed
  with output stride 16 (dilated layer4), matching DeiT-Tiny's 14 x 14 grid,
  so the mask head, lesion weighting (rho = 2) and fusion are identical.

The DeiT code path is not modified; this module is only used when the
extended runner is called with ``--backbone resnet50``.
"""
from __future__ import annotations

import torch
from torch import nn

from .lesion_fusion import LesionAwareFusionViT, METHODS


class ResNetTokenEncoder(nn.Module):
    def __init__(self, name: str = 'resnet50', pretrained: bool = True):
        super().__init__()
        import timm
        self.body = timm.create_model(name, pretrained=pretrained, num_classes=0,
                                      global_pool='', output_stride=16)
        self.num_features = int(self.body.num_features)
        self.num_prefix_tokens = 1

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.body.forward_features(x)              # B x C x 14 x 14
        patches = fmap.flatten(2).transpose(1, 2)         # B x 196 x C
        gap = patches.mean(1, keepdim=True)               # B x 1 x C
        return torch.cat([gap, patches], dim=1)


class LesionAwareFusionCNN(LesionAwareFusionViT):
    """Same heads, losses and forward pass as LesionAwareFusionViT, CNN encoder."""

    def __init__(self, method='adaptive_fusion', backbone='resnet50', pretrained=True,
                 image_size=224, min_global_fraction=0.2, roi_power=2.0):
        # Build the parent with the tiny smoke encoder (cheap, no download), then
        # replace the encoder and rebuild every dimension-dependent layer exactly
        # as the parent defines them, at the CNN feature width.
        super().__init__(method, backbone='toy', pretrained=False, image_size=image_size,
                         min_global_fraction=min_global_fraction, roi_power=roi_power)
        if image_size != 224:
            raise ValueError('ResNet-50 study uses the 224 x 224 cache')
        self.encoder = ResNetTokenEncoder(backbone, pretrained=pretrained)
        self.backbone = backbone
        self.prefix = 1
        dim = self.encoder.num_features
        self.mask_head = nn.Sequential(
            nn.Conv2d(dim, 128, 3, padding=1),
            nn.GroupNorm(8, 128), nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(), nn.Conv2d(64, 1, 1))
        self.global_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.lesion_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.gate_net = nn.Sequential(nn.Linear(2 * dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))
        self.interaction = nn.Linear(dim, dim, bias=False)
        self.fused_norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, 3)


def make_cnn_factory(backbone_name: str = 'resnet50'):
    """Drop-in replacement for the runner's model constructor."""
    def factory(method, backbone=None, pretrained=True, image_size=224,
                min_global_fraction=0.2, roi_power=2.0):
        if method not in METHODS:
            raise ValueError(method)
        return LesionAwareFusionCNN(method, backbone=backbone_name, pretrained=pretrained,
                                    image_size=image_size, min_global_fraction=min_global_fraction,
                                    roi_power=roi_power)
    return factory
