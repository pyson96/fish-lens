"""
On-device fish detector: frozen DINOv2 ViT-S/14 patch tokens + a small CenterNet-style head, distilled from OWLv2.

Input  : RGB in [0, 1], [B, 3, DET_SIZE, DET_SIZE], the photo letterboxed (fish_crop.letterbox, mean-color bars)
Head   : 24 x 24 patch grid -> center heatmap (1), log box size (2, relative to DET_SIZE), center offset in the patch (2)
Decode : 3x3 max-pool peaks -> top-K -> boxes [B, K, 4] (x0, y0, x1, y1 in letterbox pixels), scores [B, K]
"""

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from backbones import IMAGENET_MEAN, IMAGENET_STD
from fish_crop import DET_SIZE

PATCH = 14
GRID = DET_SIZE // PATCH
TOP_K = 10


class DetHead(nn.Module):
    def __init__(self, dim=384, hidden=192):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, padding=1), nn.GroupNorm(16, hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(16, hidden), nn.ReLU(inplace=True))
        self.heat = nn.Conv2d(hidden, 1, 1)
        self.size = nn.Conv2d(hidden, 2, 1)
        self.offset = nn.Conv2d(hidden, 2, 1)
        nn.init.constant_(self.heat.bias, -2.19)  # prior 0.1, CenterNet init

    def forward(self, tokens):  # tokens: [B, GRID*GRID, dim]
        b, n, d = tokens.shape
        x = tokens.transpose(1, 2).reshape(b, d, GRID, GRID)
        x = self.trunk(x)
        return self.heat(x), self.size(x), self.offset(x)


def patch_tokens(backbone, image):
    """image: [B, 3, S, S] in [0, 1] -> normalized DINOv2 patch tokens [B, GRID*GRID, dim]."""
    mean = image.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = image.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return backbone.forward_features((image - mean) / std)["x_norm_patchtokens"]


def decode(heat_logit, size, offset, k=TOP_K):
    heat = torch.sigmoid(heat_logit)
    peak = heat * (Fn.max_pool2d(heat, 3, stride=1, padding=1) == heat).to(heat.dtype)
    b = heat.shape[0]
    scores, idx = torch.topk(peak.reshape(b, -1), k)
    ys = torch.div(idx, GRID, rounding_mode="floor").to(heat.dtype)
    xs = (idx % GRID).to(heat.dtype)
    off = torch.sigmoid(offset).reshape(b, 2, -1)
    sz = size.reshape(b, 2, -1)
    gather = lambda t: torch.gather(t, 2, idx.unsqueeze(1).expand(-1, 2, -1))
    off, sz = gather(off), gather(sz)
    cx = (xs + off[:, 0]) * PATCH
    cy = (ys + off[:, 1]) * PATCH
    w = torch.exp(sz[:, 0]) * DET_SIZE
    h = torch.exp(sz[:, 1]) * DET_SIZE
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=2).clamp(0, DET_SIZE)
    return boxes, scores


class FishDetector(nn.Module):
    """backbone + head + decode, the exported graph."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, image):
        return decode(*self.head(patch_tokens(self.backbone, image)))
