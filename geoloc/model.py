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
from torch.utils.checkpoint import checkpoint

LONG_SIDE, JPEG_QUALITY = 640, 92  # how the notebooks store their small copies of the photos
SIZE = (384, 512)  # (width, height) of an upright photo inside the network, multiples of 16
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Experiments 14 and 15 also train the last blocks of DINOv3, and multiply the heat map by a second one, made from similar photos.
TUNED_BLOCKS = {"14": 4, "15": 8}  # how many, out of 24
TUNED_SIZE = (288, 384)  # smaller than SIZE, so that training fits on a GPU with 8 GB
N_SIMILAR = 20  # how many of the most similar training photos are used
# How they are used. temperature: lower = the most similar ones count much more than the others. metres: width of the spot around
# each of them. weight: how much the second map counts, more in experiment 15, where learn_comparison finds better photos.
# equal_say: see the function of that name.
SIMILAR = {
    "14": {"temperature": 0.05, "metres": 25.0, "weight": 0.5},
    "15": {"temperature": 0.025, "metres": 10.0, "weight": 0.75, "equal_say": 0.5},
}

# Experiment 15 also learns from pairs of training photos of one place, taken on another visit or with another phone.
PAIR_M = 15.0  # the largest distance between the two photos (metres)
PAIRS_PER_PHOTO = 3  # learn_comparison uses only the most similar ones
PAIR_SMOOTHING = 0.2  # keeps a direction in which the pairs hardly differ from counting too much
PLACE_TEMPERATURE, PLACE_M = 0.05, 10.0  # same_place_loss: like temperature and metres above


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


def left_minus_right(patches: torch.Tensor, columns: int) -> torch.Tensor:
    """Experiment 15: the average of the patches on the left half of a photo minus the average of those on the right half.

    The two sides of a courtyard can look like mirror images of each other, and join_tokens hardly tells them apart.
    columns = number of patches in a row.
    """
    rows, half = patches.unflatten(1, (-1, columns)), columns // 2  # photos x rows x columns x features
    return F.normalize(rows[:, :, :half].mean((1, 2)) - rows[:, :, -half:].mean((1, 2)), dim=1)


class LastBlocks(nn.Module):
    """The last blocks of DINOv3, taken off `backbone`. What remains of `backbone` is frozen and gives their input."""

    def __init__(self, backbone: nn.Module, count: int = max(TUNED_BLOCKS.values())):
        super().__init__()
        self.n_prefix = backbone.num_prefix_tokens
        self.blocks, self.norm = backbone.blocks[-count:], backbone.norm
        backbone.blocks, backbone.norm = backbone.blocks[:-count], nn.Identity()

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, columns: int) -> torch.Tensor:
        """Output of the frozen part, its patch_positions and the patches in a row -> features, left_minus_right last."""
        # checkpoint: while learning, the numbers inside a block are not kept but calculated twice. Slower, but it fits in 8 GB.
        learning = self.training and torch.is_grad_enabled()
        with half_precision(tokens.device.type):
            for block in self.blocks:
                if learning:
                    tokens = checkpoint(block, tokens, rope=positions, use_reentrant=False)
                else:
                    tokens = block(tokens, rope=positions)
            tokens = self.norm(tokens)
        tokens = tokens.float()
        return torch.cat([join_tokens(tokens, self.n_prefix), left_minus_right(tokens[:, self.n_prefix :], columns)], 1)


def comparable(features: torch.Tensor, light: torch.Tensor, centre: torch.Tensor) -> torch.Tensor:
    """Features for comparing photos: without the light direction, centred, and of length 1."""
    return F.normalize(remove_light(features, light) - centre, dim=1)


def same_place_loss(photos: torch.Tensor, known: torch.Tensor, metres: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Experiment 15, in training only: a photo should look most like the photos of its place from other visits or phones.

    photos, known = `comparable` features of some training photos and of all of them. metres = the distances between them,
    other = True where the visit or the phone is another one. Photos whose place was photographed only once don't count.
    """
    use = (other & (metres < PAIR_M)).any(1)
    if not use.any():
        return photos.sum() * 0
    alike = (photos @ known.T / PLACE_TEMPERATURE).masked_fill(~other, -1e9).log_softmax(1)
    return -(alike - metres**2 / (2 * PLACE_M**2)).logsumexp(1)[use].mean()


def learn_comparison(known: torch.Tensor, where: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Experiment 15: learn from the training photos which differences between two photos say nothing about the place.

    Two photos of one place from different visits or phones differ in light, weather and camera. The matrix returned here shrinks
    the feature directions in which such pairs usually differ. known = `comparable` features, where = positions, other = as above.
    """
    pairs = (known @ known.T).masked_fill(~other | (torch.cdist(where, where) >= PAIR_M), -9.0)
    similarity, j = pairs.topk(min(PAIRS_PER_PHOTO, len(known)), dim=1)
    i, k = (similarity > -9.0).nonzero(as_tuple=True)
    if len(i) == 0:
        return torch.eye(known.shape[1], device=known.device)  # no place was photographed twice: nothing to learn
    difference = (known[i] - known[j[i, k]]).double()
    size, directions = torch.linalg.eigh(difference.T @ difference / len(difference))
    size = (1 - PAIR_SMOOTHING) * size.clamp(min=0) + PAIR_SMOOTHING * size.mean()
    return (directions * size.rsqrt()).float()


def normalised(features: torch.Tensor, mean: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """`comparable` features after learn_comparison: with less of what light and phone change, and of length 1 again."""
    return F.normalize((features - mean) @ matrix, dim=1)


def similar_map(photos: torch.Tensor, gallery: torch.Tensor, where: torch.Tensor, cells: torch.Tensor, how: dict) -> torch.Tensor:
    """Heat map from the training photos that look most similar: a spot around each one, stronger if it is more similar.

    photos and gallery (the training photos) are `comparable` or `normalised` features, where = positions of the training photos,
    how = one of the settings in SIMILAR.
    """
    similarity, i = (photos @ gallery.T).topk(min(N_SIMILAR, len(gallery)), dim=1)
    spots = (-(torch.cdist(where, cells) ** 2) / (2 * how["metres"] ** 2)).softmax(1)
    return ((similarity / how["temperature"]).softmax(1)[..., None] * spots[i]).sum(1)


def equal_say(heat: torch.Tensor, where: torch.Tensor, cells: torch.Tensor, how: dict) -> torch.Tensor:
    """Experiment 15: give places with few training photos about the same say in the heat map as places with many.

    The network has seen the crowded places more often, so it expects new photos there too. Every cell is divided by the share
    of the training photos around it, to the power how["equal_say"]: 0 changes nothing, 1 takes the whole advantage away.
    where = positions of the training photos.
    """
    spots = (-(torch.cdist(where, cells) ** 2) / (2 * how["metres"] ** 2)).softmax(1)
    heat = heat / (spots.mean(0) + 1e-5) ** how.get("equal_say", 0)  # older files and experiment 14 do without it
    return heat / heat.sum(1, keepdim=True)


def combine_maps(heat: torch.Tensor, similar: torch.Tensor, how: dict) -> torch.Tensor:
    """Multiply the two heat maps. The small numbers keep a zero in one map from deciding alone."""
    return ((heat + 1e-9).log() + how["weight"] * (similar + 1e-4).log()).softmax(1)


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
        self.how = saved.get("similar", SIMILAR["14"])  # older files don't hold these settings: they all used the first ones
        self.networks = []  # one per random seed
        if self.tuned:
            self.positions = saved["positions"].to(self.device)
            blocks = {k.split(".")[1] for k in saved["networks"][0]["blocks"] if k.startswith("blocks.")}
            last = LastBlocks(self.backbone, len(blocks))  # older files hold 4 blocks
            for n in saved["networks"]:
                blocks = copy.deepcopy(last)
                blocks.load_state_dict(n["blocks"])  # stored in half precision, used in full precision
                rest = {k: v.float().to(self.device) for k, v in n.items() if k.startswith("gallery")}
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
            f = net["blocks"](tokens, patch_positions(self.backbone, x), x.shape[3] // 16)
            f = f[:, : len(self.mean)]  # experiment 14 and older files do without left_minus_right
            photo = comparable(f, net["gallery_light"], net["gallery_centre"])
            if "gallery_matrix" in net:  # learned from pairs of photos of one place
                photo = normalised(photo, net["gallery_mean"], net["gallery_matrix"])
            heat.append(self.scores(net["head"], f))
            similar.append(similar_map(photo, net["gallery"], self.positions, self.cells, self.how))
        heat = equal_say(torch.stack(heat).mean(0), self.positions, self.cells, self.how)
        return combine_maps(heat, torch.stack(similar).mean(0), self.how)

    def predict_en(self, image: np.ndarray) -> tuple[float, float]:
        """Position in metres east and north of geo.ORIGIN."""
        east, north = centre_of_map(self.heat_map(image), self.cells)[0].tolist()
        return east, north
