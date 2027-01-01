"""Step 4: the last blocks of the ready-made model learn from groups of our own training photos.

They learn from the positions (places.py) and the compass of the training photos of one part. The left-out photos are never used here.
The downloaded files stay as they are: only the trained layers are saved, in a file of their own.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from geoloc.model import MEAN, STD
from ready_made.cameras import Photos, cool_down, load, to_ground
from ready_made.common import Folders, K, load_part, number_format, similarity, walks, whole
from ready_made.groups import look_at
from ready_made.on_the_map import turned, wrap

BLOCKS = {"large": 8}  # how many of the last blocks learn. Half of them in the smaller versions; 8 of 24 is what fits in 8 GB
EPOCHS, LR, GROUPS_PER_STEP = 2, 2e-5, 4


def keep_aside(where: np.ndarray, walk: np.ndarray, share: float = 0.14) -> tuple[np.ndarray, np.ndarray]:
    """Some training photos never take part in the fine-tuning: one walk in some squares of 20 m. The certainty is set on them later.

    Returns two masks: photos kept aside, and photos to learn from. Photos of the same walk right next to the first are in neither.
    """
    corner = np.floor(where / 20).astype(int)
    square = corner[:, 0] * 1000 + corner[:, 1]
    rng, aside = np.random.default_rng(1), np.zeros(len(where), dtype=bool)
    for s in rng.permutation(np.unique(square)):
        here = np.where(square == s)[0]
        choices = np.unique(walk[here])
        if len(choices) > 1:
            aside[here[walk[here] == rng.choice(choices)]] = True
        if aside.sum() >= share * len(where):
            break
    metres = np.hypot(where[:, None, 0] - where[None, :, 0], where[:, None, 1] - where[None, :, 1])
    next_to = ((metres < 12) & (walk[:, None] == walk[None]) & aside[None]).any(1)
    return aside, ~aside & ~next_to


@torch.no_grad()
def fit(place, yaw, where, compass, use, size: float = 20.0):
    """The turn, size (metres per unit) and shift that lay one whole group on the map best. Single wrong positions hardly matter.

    Tries 72 turns and the turn of every compass. use: photos that count. Also returns which photos have a compass that counts.
    """
    turn = wrap(compass - yaw)
    has = torch.isfinite(turn) & use
    tries = torch.cat([torch.linspace(0, 2 * math.pi, 73, device=place.device)[:-1], turn[has]])

    def size_and_shift(y):
        w = use.float().expand(len(y), -1)
        for _ in range(12):
            share = w / w.sum(1, keepdim=True).clamp(min=1e-6)
            middle, target = (share[..., None] * y).sum(1), (share[..., None] * where).sum(1)
            dy, dp = y - middle[:, None], where - target[:, None]
            s = ((w * (dy * dp).sum(2)).sum(1) + 9 / size) / ((w * (dy**2).sum(2)).sum(1) + 9 / size**2)
            s = s.clamp(min=2.0)
            r = (target[:, None] + s[:, None, None] * dy - where).norm(dim=2)
            w = use / (1 + (r / 8) ** 2)
        return s, middle, target, r

    r = size_and_shift(turned(place.expand(len(tries), -1, -1), tries))[3]
    d = torch.where(has, wrap(turn - tries[:, None]), torch.zeros((), device=place.device))
    cost = (use * torch.log1p((r / 8) ** 2)).sum(1) + (has * torch.log1p((d / 0.2) ** 2)).sum(1)
    north = tries[int(cost.argmin())]
    close = has & (wrap(turn - north).abs() < 0.6)
    if close.sum() >= 2:
        north = north + wrap(turn[close] - north).median()
    s, middle, target, _ = size_and_shift(turned(place[None], north[None]))
    return north, s[0], target[0] - s[0] * middle[0], has


def huber(x: torch.Tensor) -> torch.Tensor:
    return F.huber_loss(x, torch.zeros_like(x), reduction="none")


def group_loss(place, yaw, where, compass) -> torch.Tensor:
    """All photos of a group should fit the map together, and the first one should stand right when only the others fix the group,
    as for a new photo. place, yaw: the answer of the model for one group. where, compass: what we know about these photos."""
    use = (where - where[0]).norm(dim=1) < 45  # further away: not the same place, or a wrong position
    unit = 4 + 0.15 * (where - where[use].mean(0)).norm(dim=1)  # metres that count as one; positions are no more exact than that
    north, s, shift, has = fit(place.detach(), yaw.detach(), where, compass, use)
    r = ((s * turned(place[None], north[None])[0] + shift - where).pow(2).sum(1) + 1e-4).sqrt()
    together = (huber(r / unit) * use).sum() / use.sum().clamp(min=1)
    d = wrap(yaw + north - compass)
    d = torch.where(has, d, torch.zeros_like(d)) / 0.17  # about 10 degrees
    direction = (huber(d) * has).sum() / has.sum().clamp(min=1)
    first, others = together, use.clone()
    others[0] = False
    if others.sum() >= 3:
        unknown = compass.clone()
        unknown[0] = float("nan")
        north, s, shift, _ = fit(place.detach(), yaw.detach(), where, unknown, others)
        r = ((s * turned(place[None], north[None])[0][0] + shift - where[0]).pow(2).sum() + 1e-4).sqrt()
        first = huber(r / unit[0])
    return 0.6 * together + 0.5 * direction + 0.4 * first


def other_light(photos: torch.Tensor, rng: np.random.Generator, device: str) -> torch.Tensor:
    """Small random changes of light and colour. The whole photo stays: no crop, no zoom."""
    x = photos.to(device).float() / 255

    def one(low, high):
        return torch.tensor(rng.uniform(low, high, len(x)), device=device, dtype=torch.float32)[:, None, None, None]

    x = x ** one(0.75, 1.35) * one(0.75, 1.2)
    mean = x.mean((2, 3), keepdim=True)
    x = (x - mean) * one(0.85, 1.15) + mean
    gray = x.mean(1, keepdim=True)
    return (((x - gray) * one(0.7, 1.3) + gray).clamp(0, 1) - MEAN.to(device)) / STD.to(device)


def short_answer(net, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Places and looking directions from the one token per photo in which the model sums up its camera.

    It needs far less memory than the rays that `look` uses. Both come out of the same blocks, so the rays get better with it.
    """
    from depth_anything_3.model.utils.transform import pose_encoding_to_extri_intri

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=number_format("cuda") == torch.bfloat16):
        features, _ = net.backbone(x, cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
    with torch.autocast("cuda", enabled=False):
        camera, _ = pose_encoding_to_extri_intri(net.cam_dec(features[-1][1].float()), x.shape[-2:])
    return to_ground(camera[..., :3, 3].float(), camera[..., :3, :3].float())


def train(net, size: str, photos: Photos, names, alike, learn, where, compass, steps: int | None = None) -> list[str]:
    """Trains the last blocks of `net` and puts the average of their weights in place. Returns the names of the trained layers.

    names, where, compass: of the training photos. alike: for each of them the 24 most similar ones it may learn with.
    learn: the photos to learn from (numbers in these lists).
    """
    vit = net.backbone.pretrained
    count = BLOCKS.get(size, len(vit.blocks) // 2)
    slow, fast = [*vit.blocks[-count:], vit.norm], net.cam_dec
    net.requires_grad_(False)
    for module in (*slow, fast):
        module.float().requires_grad_(True)
    net.head.cpu()  # not needed for the short answer, and the memory is
    torch.cuda.empty_cache()
    groups = [{"params": [p for m in slow for p in m.parameters()], "lr": LR}, {"params": list(fast.parameters()), "lr": 2 * LR}]
    params = groups[0]["params"] + groups[1]["params"]
    steps = steps or EPOCHS * len(learn)
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1, (s + 1) / 30) * (0.02 + 0.98 * (1 + math.cos(math.pi * min(1, s * GROUPS_PER_STEP / steps))) / 2),
    )
    average = [p.detach().cpu().clone() for p in params]
    rng, step, history = np.random.default_rng(0), 0, []
    while step < steps:
        for i in rng.permutation(learn):
            others = alike[i][:K] if rng.random() < 0.4 else rng.choice(alike[i][:20], K, replace=False)
            group = np.r_[i, others]
            place, yaw = short_answer(net, other_light(photos.many(names[group]), rng, "cuda")[None])
            loss = group_loss(place[0], yaw[0], where[group], compass[group])
            (loss / GROUPS_PER_STEP).backward()
            history.append(loss.item())
            step += 1
            if step % GROUPS_PER_STEP == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                done = step // GROUPS_PER_STEP
                if done % 5 == 0:
                    keep = min(0.996, done / (done + 10)) ** 5
                    for a, p in zip(average, params):
                        a.lerp_(p.detach().cpu(), 1 - keep)
            if step % 60 == 0:
                cool_down(until=72)
            if step % 300 == 0 or step == steps:
                print(f"   step {step} of {steps}: loss {np.mean(history[-300:]):.4f}", flush=True)
            if step >= steps:
                break
    with torch.no_grad():
        for p, a in zip(params, average):
            p.copy_(a.to(p.device))
    return [n for n, p in net.named_parameters() if p.requires_grad]


def run(folders: Folders, size: str, name: str) -> None:
    """name: "folds" or a visit. Saves the trained layers, and the answers of the tuned model for the photos kept aside."""
    file = folders.file("tuned", size, name, end="pt")
    if folders.file("aside", size, name).exists():
        return
    table, part = folders.table(), load_part(folders, name)
    assert not table.test.to_numpy()[part.train].any() and not set(part.train) & set(part.new)
    walk = walks(table, part.train)
    aside, learn = keep_aside(part.where, walk)
    like = similarity(np.load(folders.file("features", end="npy")), part.train, part, table, "cuda").cpu().numpy()
    like[walk[:, None] == walk[None]] = -9
    like[:, ~learn] = -9
    alike = np.argsort(-like, axis=1, kind="stable")[:, :24]
    photos, names = Photos(folders.data), table.name.to_numpy()
    print(f"{size}, {name}: learns from {learn.sum()} of {len(learn)} training photos, {aside.sum()} are kept aside", flush=True)
    if not file.exists():
        net = load(folders.da3, size)
        where = torch.tensor(np.load(folders.file("places", name))["where"], device="cuda", dtype=torch.float32)
        compass = torch.tensor(np.radians(table.compass.to_numpy())[part.train], device="cuda", dtype=torch.float32)
        layers = train(net, size, photos, names[part.train], alike, np.where(learn)[0], where, compass)
        weights = dict(net.named_parameters())
        with whole(file) as f:
            torch.save({n: weights[n].detach().half().cpu() for n in layers}, f)
        del net, weights
        torch.cuda.empty_cache()
    rows = np.c_[part.train[aside], part.train[alike[aside][:, :K]]]
    answers = look_at(load(folders.da3, size, tuned=file), photos, names, rows)
    with whole(folders.file("aside", size, name)) as f:
        np.savez(f, **answers)
