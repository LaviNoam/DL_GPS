"""The trained model behind predict_gps: frozen DINOv3 features, then small heat-map networks (experiments 11 and 12).

Preparing a photo and reading the heat map must stay exactly as in the training notebooks.
tests/test_model.py compares the two.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LONG_SIDE, JPEG_QUALITY = 640, 92  # how the notebooks store their small copies of the photos
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def prepare(image: np.ndarray) -> torch.Tensor:
    """RGB uint8 photo of any size -> normalised network input, upright or sideways like the photo."""
    im = Image.fromarray(image)
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.BICUBIC)
    small = io.BytesIO()  # the network was trained on JPEG copies: without this step the validation error is 0.5 m higher
    im.save(small, "JPEG", quality=JPEG_QUALITY)
    im = Image.open(small).convert("RGB")
    size = (384, 512) if im.height >= im.width else (512, 384)  # (width, height), multiples of 16
    x = torch.from_numpy(np.asarray(im.resize(size, Image.BICUBIC)).copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


def centre_of_map(w: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Geometric median of a heat map: the point with the smallest expected distance."""
    est = w @ cells
    for _ in range(20):
        k = w / torch.cdist(est, cells).clamp(min=1)
        est = (k @ cells) / k.sum(1, keepdim=True)
    return est


def remove_light(x: torch.Tensor, light: torch.Tensor) -> torch.Tensor:
    """Remove from every photo the part of its features that lies in the light direction (day to night)."""
    return x - (x @ light)[..., None] * light


class GpsModel:
    """Loads the file saved by step 8 of the training notebooks. The DINOv3 weights are downloaded on first use."""

    def __init__(self, path: str | Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean, self.std, self.cells = (saved[k].to(self.device) for k in ("mean", "std", "cells"))
        self.light = saved.get("light", torch.zeros(len(saved["mean"]))).to(self.device)  # experiment 11 has none
        self.networks = []
        for weights in saved["networks"]:  # one per random seed
            hidden, d_in = weights["1.0.weight"].shape
            layers = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, len(self.cells)))
            net = nn.Sequential(nn.Dropout(0.5), layers)  # the dropouts are switched off by eval()
            net.load_state_dict(weights)
            self.networks.append(net.to(self.device).eval())
        self.backbone = timm.create_model(saved["backbone"], pretrained=True, num_classes=0, dynamic_img_size=True)
        self.backbone = self.backbone.to(self.device).eval()

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Whole-image token and average of the patches, side by side."""
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            t = self.backbone.forward_features(x.to(self.device))
        t = t.float()
        cls, patches = t[:, 0], t[:, self.backbone.num_prefix_tokens :].mean(1)
        return torch.cat([F.normalize(cls, dim=1), F.normalize(patches, dim=1)], 1)

    @torch.no_grad()
    def predict_en(self, image: np.ndarray) -> tuple[float, float]:
        """Position in metres east and north of geo.ORIGIN."""
        z = (remove_light(self.features(prepare(image)[None]), self.light) - self.mean) / self.std
        heat = torch.stack([net(z).softmax(1) for net in self.networks]).mean(0)  # average map of the networks
        east, north = centre_of_map(heat, self.cells)[0].tolist()
        return east, north
