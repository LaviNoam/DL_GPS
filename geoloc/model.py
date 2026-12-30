"""The trained model behind predict_gps: DINOv3 features, then small heat-map networks (experiments 11 to 15).

Preparing a photo and reading the heat map must stay exactly as in the training notebooks.
tests/test_model.py compares the two. What only experiments 14 and 15 need is written once, here, and the notebooks import it.
"""
from __future__ import annotations

import copy
import io
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LONG_SIDE, JPEG_QUALITY = 640, 92  # how the notebooks store their small copies of the photos
SIZE = (384, 512)  # (width, height) of an upright photo inside the network, multiples of 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Experiments 14 and 15 also train the last blocks of DINOv3, and multiply the heat map by a second one, made from similar photos.
TUNED_BLOCKS = 4  # out of 24
TUNED_SIZE = (288, 384)  # smaller than SIZE, so that training fits on a GPU with 8 GB
N_SIMILAR = 20  # how many of the most similar training photos are used
SIMILAR_TEMPERATURE = 0.05  # lower = the most similar ones count much more than the others
SIMILAR_M = 25.0  # width of the spot around each of them (metres)
SIMILAR_WEIGHT = 0.5  # how much the second map counts


def prepare(image: np.ndarray, size: tuple[int, int] = SIZE) -> torch.Tensor:
    """RGB uint8 photo of any size -> normalised network input, upright or sideways like the photo."""
    im = Image.fromarray(image)
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.BICUBIC)
    small = io.BytesIO()  # the network was trained on JPEG copies: without this step the validation error is 0.5 m higher
    im.save(small, "JPEG", quality=JPEG_QUALITY)
    im = Image.open(small).convert("RGB")
    size = size if im.height >= im.width else size[::-1]
    x = torch.from_numpy(np.asarray(im.resize(size, Image.BICUBIC)).copy()).permute(2, 0, 1).float() / 255
    return (x - MEAN) / STD


def join_tokens(t: torch.Tensor, n_prefix: int) -> torch.Tensor:
    """Features of a photo: whole-image token and average of the patches, side by side."""
    cls, patches = t[:, 0], t[:, n_prefix:].mean(1)
    return torch.cat([F.normalize(cls, dim=1), F.normalize(patches, dim=1)], 1)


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


# --- Experiments 14 and 15 only ---


def half_precision(device: str) -> torch.autocast:
    """bfloat16 on GPUs that have it (RTX 30 series and newer), otherwise full precision, for example on Colab's T4."""
    fast = device == "cuda" and torch.cuda.get_device_capability() >= (8, 0)
    return torch.autocast(device, dtype=torch.bfloat16, enabled=fast)


def patch_positions(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The code that tells every DINOv3 block where each patch of the photos x is."""
    return backbone.rope.get_embed(shape=(x.shape[2] // 16, x.shape[3] // 16))


class LastBlocks(nn.Module):
    """The last blocks of DINOv3, taken off `backbone`. What remains of `backbone` is frozen and gives their input."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.n_prefix = backbone.num_prefix_tokens
        self.blocks, self.norm = backbone.blocks[-TUNED_BLOCKS:], backbone.norm
        backbone.blocks, backbone.norm = backbone.blocks[:-TUNED_BLOCKS], nn.Identity()

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Output of the frozen part, and its patch_positions -> features of the photos."""
        with half_precision(tokens.device.type):
            for block in self.blocks:
                tokens = block(tokens, rope=positions)
            tokens = self.norm(tokens)
        return join_tokens(tokens.float(), self.n_prefix)


def comparable(features: torch.Tensor, light: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """Features for comparing photos: without the light direction, centred, and of length 1."""
    return F.normalize(remove_light(features, light) - centre, dim=1)


def similar_map(photos: torch.Tensor, gallery: torch.Tensor, where: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Heat map from the training photos that look most similar: a spot around each one, stronger if it is more similar.

    photos and gallery (the training photos) are `comparable` features; where = positions of the training photos.
    """
    similarity, i = (photos @ gallery.T).topk(min(N_SIMILAR, len(gallery)), dim=1)
    spots = (-(torch.cdist(where, cells) ** 2) / (2 * SIMILAR_M**2)).softmax(1)
    return ((similarity / SIMILAR_TEMPERATURE).softmax(1)[..., None] * spots[i]).sum(1)


def combine_maps(heat: torch.Tensor, similar: torch.Tensor) -> torch.Tensor:
    """Multiply the two heat maps. The small numbers keep a zero in one map from deciding alone."""
    return ((heat + 1e-9).log() + SIMILAR_WEIGHT * (similar + 1e-4).log()).softmax(1)


# --- The model ---


class GpsModel:
    """Loads the file saved by step 8 of the training notebooks. The DINOv3 weights are downloaded on first use."""

    def __init__(self, path: str | Path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mean, self.std, self.cells = (saved[k].to(self.device) for k in ("mean", "std", "cells"))
        self.light = saved.get("light", torch.zeros(len(saved["mean"]))).to(self.device)  # experiment 11 has none
        self.backbone = timm.create_model(saved["backbone"], pretrained=True, num_classes=0, dynamic_img_size=True)
        self.backbone = self.backbone.to(self.device).eval()
        self.tuned = "positions" in saved  # experiments 14 and 15
        self.networks = []  # one per random seed
        if self.tuned:
            self.positions = saved["positions"].to(self.device)
            last = LastBlocks(self.backbone)
            for n in saved["networks"]:
                blocks = copy.deepcopy(last)
                blocks.load_state_dict(n["blocks"])  # stored in half precision, used in full precision
                rest = {k: n[k].float().to(self.device) for k in ("gallery", "gallery_light", "gallery_centre")}
                self.networks.append({"head": self.head(n["head"]), "blocks": blocks, **rest})
        else:
            self.networks = [self.head(weights) for weights in saved["networks"]]

    def head(self, weights: dict[str, torch.Tensor]) -> nn.Module:
        """The small network that scores every campus cell."""
        hidden, d_in = weights["1.0.weight"].shape
        layers = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, len(self.cells)))
        net = nn.Sequential(nn.Dropout(0.5), layers)  # the dropouts are switched off by eval()
        net.load_state_dict(weights)
        return net.to(self.device).eval()

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Whole-image token and average of the patches, side by side."""
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            t = self.backbone.forward_features(x.to(self.device))
        return join_tokens(t.float(), self.backbone.num_prefix_tokens)

    def scores(self, head: nn.Module, features: torch.Tensor) -> torch.Tensor:
        """Heat map of one network."""
        return head((remove_light(features, self.light) - self.mean) / self.std).softmax(1)

    @torch.no_grad()
    def heat_map(self, image: np.ndarray) -> torch.Tensor:
        """Score of every campus cell, from the average map of the networks."""
        if not self.tuned:
            f = self.features(prepare(image)[None])
            return torch.stack([self.scores(net, f) for net in self.networks]).mean(0)
        x = prepare(image, TUNED_SIZE)[None].to(self.device)
        with half_precision(self.device):
            tokens = self.backbone.forward_features(x).float()  # stops before the last blocks
        heat, similar = [], []
        for net in self.networks:  # every network has its own last blocks, and so its own view of the training photos
            f = net["blocks"](tokens, patch_positions(self.backbone, x))
            photo = comparable(f, net["gallery_light"], net["gallery_centre"])
            heat.append(self.scores(net["head"], f))
            similar.append(similar_map(photo, net["gallery"], self.positions, self.cells))
        return combine_maps(torch.stack(heat).mean(0), torch.stack(similar).mean(0))

    def predict_en(self, image: np.ndarray) -> tuple[float, float]:
        """Position in metres east and north of geo.ORIGIN."""
        east, north = centre_of_map(self.heat_map(image), self.cells)[0].tolist()
        return east, north
