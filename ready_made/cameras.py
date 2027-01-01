"""Depth Anything 3, a ready-made model of ByteDance: several photos of one place -> where every camera stood relative to the others.

It knows nothing about GPS or the campus, and its answer has no scale and no north: on_the_map.py lays it on the map.
Everything runs on this computer, no photo is sent anywhere.
"""
from __future__ import annotations

import io
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from geoloc.model import MEAN, STD

WEIGHTS = {"small": "weights_small", "base": "weights_base", "large": "weights"}  # folders next to its program
PHOTO = (378, 504)  # (width, height) of an upright photo inside the model, multiples of 14


class Cameras(NamedTuple):
    """Groups x photos. Coordinates on the ground, without a scale and turned in any way."""

    place: torch.Tensor  # groups x photos x 2
    yaw: torch.Tensor  # where the camera looked, radians
    bad: torch.Tensor  # how badly the answer fits a real camera, radians


def load(folder: Path, size: str, device: str = "cuda", tuned: Path | None = None) -> nn.Module:
    """The model with the downloaded weights. tuned: file of fine_tune.py with the layers that learned from our photos."""
    sys.path[:0] = [str(folder / "code" / "src")]
    sys.path.append(str(folder / "libs"))
    if not hasattr(torch.jit, "script"):  # the newest PyTorch no longer has it; it only made things faster
        torch.jit.script = lambda f=None, *a, **k: f if f is not None else (lambda g: g)
    from depth_anything_3.cfg import create_object, load_config
    from safetensors.torch import load_file

    net = create_object(load_config(str(folder / "code" / "src" / "depth_anything_3" / "configs" / f"da3-{size}.yaml")))
    weights = load_file(str(folder / WEIGHTS[size] / "model.safetensors"))
    result = net.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=False)
    assert not result.unexpected_keys and all("output_conv2_aux" in k for k in result.missing_keys), "not the weights of this model"
    if tuned:
        layers, learned = dict(net.named_parameters()), torch.load(tuned, map_location="cpu", weights_only=True)
        assert learned and set(learned) <= set(layers)
        with torch.no_grad():
            for name, weight in learned.items():
                layers[name].copy_(weight)
    net.backbone.to(torch.bfloat16 if device == "cuda" else torch.float32)
    return net.eval().to(device)


class Photos:
    """The 640-pixel copies that the training notebook made (GPS_runs/photos/*.zip). Whole photos: no crop, no zoom."""

    def __init__(self, data: Path):
        self.where, self.files, self.store = {}, {}, {}
        for path in sorted((data / "GPS_runs" / "photos").glob("*.zip")):
            self.files[path] = zipfile.ZipFile(path)
            self.where |= {n.removesuffix(".jpg"): (path, n) for n in self.files[path].namelist() if n != "meta.json"}

    def many(self, names) -> torch.Tensor:
        return torch.stack([self.one(n) for n in names])

    def one(self, name: str) -> torch.Tensor:
        """Upright photo as 3 x 504 x 378, 0 to 255."""
        if name not in self.store:
            path, inside = self.where[name]
            im = Image.open(io.BytesIO(self.files[path].read(inside))).convert("RGB")
            im = im.resize(PHOTO if im.height > im.width else PHOTO[::-1], Image.LANCZOS)
            self.store[name] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
        return self.store[name]


def to_ground(centre: torch.Tensor, rotation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Places and looking directions on the ground. Phones are held almost upright, so the average "up" of a group is the real one."""
    up = F.normalize(-rotation[..., :, 1].mean(1), dim=1)
    first = F.normalize(torch.linalg.cross(up, torch.tensor([1.0, 0, 0], device=up.device).expand_as(up)) + 1e-9, dim=1)
    ground = torch.stack([first, torch.linalg.cross(up, first)], 2)
    look = rotation[..., :, 2] @ ground
    return centre @ ground, torch.atan2(look[..., 0], look[..., 1])


def ray_map(net: nn.Module, features: list, height: int, width: int, chunk: int = 10):
    """For every point of the photos: in which direction it is seen, from where, and how sure the model is.

    This is the model's own head without its depth part, which is not needed here. That makes it several times faster.
    """
    h, s = net.head, net.head.scratch
    groups, photos, patches, size = features[0][0].shape
    rows, columns = height // h.patch_size, width // h.patch_size
    layers, out = [x[0].reshape(groups * photos, patches, size) for x in features], []
    for a in range(0, groups * photos, chunk):
        maps = []
        for k, t in enumerate(h.intermediate_layer_idx):
            x = h.norm(layers[t][a : a + chunk].float()).permute(0, 2, 1).reshape(-1, size, rows, columns)
            x = h.projects[k](x)
            maps.append(h.resize_layers[k](h._add_pos_embed(x, width, height) if h.pos_embed else x))
        maps = [getattr(s, f"layer{k + 1}_rn")(x) for k, x in enumerate(maps)]
        x = s.refinenet4_aux(maps[3], size=maps[2].shape[2:])
        x = s.refinenet3_aux(x, maps[2], size=maps[1].shape[2:])
        x = s.refinenet2_aux(x, maps[1], size=maps[0].shape[2:])
        x = s.output_conv1_aux[-1](s.refinenet1_aux(x, maps[0]))
        x = h._add_pos_embed(x, width, height) if h.pos_embed else x
        out.append(s.output_conv2_aux[-1](x).float())
    out = torch.cat(out).unflatten(0, (groups, photos))
    return out[:, :, :3], out[:, :, 3:6], h._apply_activation_single(out[:, :, 6], h.conf_activation)


def fit_cameras(direction, origin, sure, focal, height: int, width: int, rounds: int = 8):
    """One camera for every photo: its centre is the average of the origins, its rotation and focal length fit the directions best.

    Everything is groups x photos (x 3) x rows x columns. focal: first guess, in pixels.
    Returns centre, rotation (camera to world), focal length and how far the directions are off on average (radians).
    """
    groups, photos, _, rows, columns = direction.shape
    n, dev = groups * photos, direction.device
    weight = sure.reshape(n, -1).float()
    centre = (origin.reshape(n, 3, -1).float() * weight[:, None]).sum(2) / weight.sum(1, keepdim=True)
    seen = F.normalize(direction.reshape(n, 3, -1).float(), dim=1)
    v, u = torch.meshgrid(
        (torch.arange(rows, device=dev) + 0.5) / rows * height - height / 2,
        (torch.arange(columns, device=dev) + 0.5) / columns * width - width / 2,
        indexing="ij",
    )
    u, v, f, w = u.reshape(-1), v.reshape(-1), focal.reshape(-1).float().clone(), weight
    for _ in range(rounds):
        camera = torch.stack([u[None] / f[:, None], v[None] / f[:, None], torch.ones_like(u)[None].expand(n, -1)], 1)
        camera = F.normalize(camera, dim=1)
        U, _, Vh = torch.linalg.svd(((seen * w[:, None]) @ camera.transpose(1, 2)).double())
        one = torch.ones(n, device=dev)
        mirror = torch.diag_embed(torch.stack([one, one, torch.sign(torch.linalg.det(U @ Vh)).float()], 1)).double()
        rotation = (U @ mirror @ Vh).float()
        back = rotation.transpose(1, 2) @ seen
        off = (back - camera).norm(dim=1)
        w = weight / (1 + (off / 0.03) ** 2)  # points that don't fit count less in the next round
        z = back[:, 2].clamp(min=0.2)
        per_pixel = (w * (back[:, 0] / z * u + back[:, 1] / z * v)).sum(1) / (w * (u**2 + v**2)).sum(1)
        f = 1 / per_pixel.clamp(1 / 2000, 1 / 150)
    off = (weight * off).sum(1) / weight.sum(1)
    return centre.reshape(groups, photos, 3), rotation.reshape(groups, photos, 3, 3), f.reshape(groups, photos), off.reshape(groups, photos)


@torch.no_grad()
def look(net: nn.Module, photos: torch.Tensor) -> Cameras:
    """photos: groups x photos x 3 x height x width, 0 to 255."""
    from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri

    device = next(net.parameters()).device
    half = device.type == "cuda"
    x = ((photos.to(device).float() / 255) - MEAN.to(device)) / STD.to(device)
    height, width = x.shape[-2:]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=half):
        x = x.to(torch.bfloat16) if half else x
        features, _ = net.backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
        direction, origin, sure = ray_map(net, features, height, width)
    with torch.autocast(device.type, enabled=False):
        _, lens = pose_encoding_to_extri_intri(net.cam_dec(features[-1][1].float()), (height, width))  # only for the first guess
        centre, rotation, _, bad = fit_cameras(direction, origin, sure, lens[..., 0, 0], height, width)
    return Cameras(*to_ground(centre, rotation), bad)


def cool_down(limit: int = 86, until: int = 70, most: int = 45) -> None:
    """A short break when the graphics card is hot (laptops). It changes no result."""
    ask = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    degrees = lambda: int(subprocess.run(ask, capture_output=True, text=True).stdout.split()[0])  # noqa: E731
    if torch.cuda.is_available() and degrees() >= limit:
        start = time.time()
        while degrees() > until and time.time() - start < most:
            time.sleep(3)
