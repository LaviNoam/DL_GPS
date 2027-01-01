"""Lays groups of cameras on the campus map.

The ready-made model says how the photos of a group stand relative to each other. The recorded positions and the compasses of the
training photos in the group say where the whole group is. Single wrong positions are expected, so nothing here trusts one photo alone.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

DEGREE = np.pi / 180


class Laid(NamedTuple):
    """The photo in question of every group."""

    place: torch.Tensor  # metres east and north
    north: torch.Tensor  # how far the group had to be turned, radians
    size: torch.Tensor  # metres per unit of the ready-made model
    misfit: torch.Tensor  # how far the other photos are from their recorded positions, metres
    agree: torch.Tensor  # share of the recorded positions that fit, 0 to 1
    off: torch.Tensor  # how far the compasses are from the common north, degrees
    support: torch.Tensor  # how many compasses agree
    far: torch.Tensor  # distance from the middle of the group, metres
    spread: torch.Tensor  # calculated error of the place, metres
    good: torch.Tensor  # False: too few photos to lay the group at all

    def doubt(self) -> torch.Tensor:
        """Rough size of the error in metres, larger when positions or compasses disagree."""
        return self.spread * (1 + 2 * (1 - self.agree)) * (1 + torch.nan_to_num(self.off, nan=45.0) / 15)


def wrap(angle: torch.Tensor) -> torch.Tensor:
    """Any angle -> between -180 and 180 degrees (in radians)."""
    return torch.remainder(angle + np.pi, 2 * np.pi) - np.pi


def turned(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Turn every group of points (groups x photos x 2) clockwise, like a compass."""
    c, s = angle[:, None].cos(), angle[:, None].sin()
    return torch.stack([points[..., 0] * c + points[..., 1] * s, -points[..., 0] * s + points[..., 1] * c], -1)


def lay(place, yaw, where, compass, use, who, noise, size=20.0, size_range=1.0, cut=3.0, rounds=25) -> Laid:
    """Place the photo number `who` of every group by the other photos of its group.

    place (groups x photos x 2) and yaw (groups x photos): the answer of the ready-made model.
    where (metres) and compass (radians, NaN = unknown): what is recorded. use: photos whose recorded position may be used.
    The recorded position and compass of the photo `who` itself are never used.
    noise: usual error of every recorded position, metres. size: usual metres per unit, size_range: how much it varies (share).
    cut: a position further off than this many times its noise loses most of its weight.
    """
    row, nothing = torch.arange(len(yaw), device=yaw.device), torch.full_like(yaw, float("nan"))
    use = use.clone()
    use[row, who] = False
    where = torch.where(use[..., None], where, torch.zeros_like(where))

    # 1. North: start from the compass that agrees best with the others, then average those that agree.
    turn = wrap(compass - yaw)
    has = torch.isfinite(turn) & use
    turn = torch.where(has, turn, torch.zeros_like(turn))
    apart = wrap(turn[:, :, None] - turn[:, None, :]).abs().clamp(max=0.5) * has[:, :, None]
    north = turn.gather(1, (apart.sum(1) + 1e6 * ~has).argmin(1, keepdim=True))[:, 0]
    for _ in range(10):
        d = wrap(turn - north[:, None])
        w = has / (1 + (d / (8 * DEGREE)) ** 2)
        north = north + (w * d).sum(1) / w.sum(1).clamp(min=1e-6)
    d = wrap(turn - north[:, None]).abs()
    support = (has / (1 + (d / (8 * DEGREE)) ** 2)).sum(1)
    off = torch.where(has, d, nothing).nanmedian(1).values / DEGREE
    y = turned(place, north)

    # 2. Size and shift: the best fit to the recorded positions, in rounds. Positions that don't fit count less in the next round.
    trust = torch.where(has, 1 / (1 + (d / (15 * DEGREE)) ** 2), torch.full_like(d, 0.6)) * use
    sure, size_sd = 1 / noise**2, size_range * size

    def fit(w):
        share = (w * sure) / (w * sure).sum(1, keepdim=True).clamp(min=1e-9)
        middle, target = (share[..., None] * y).sum(1), (share[..., None] * where).sum(1)
        dy, dp = y - middle[:, None], where - target[:, None]
        firm = (w * sure * (dy**2).sum(2)).sum(1) + 1 / size_sd**2
        s = ((w * sure * (dy * dp).sum(2)).sum(1) + size / size_sd**2) / firm
        return s.clamp(min=0.05 * size), middle, target, firm

    def distance(s, middle, target):
        return (target[:, None] + s[:, None, None] * (y - middle[:, None]) - where).norm(dim=2)

    def weights(r):
        return trust / (1 + (r / (cut * noise)) ** 2)

    def from_medians():
        """A start that a few wrong positions cannot pull away."""
        middle = torch.where(use[..., None], y, nothing[..., None]).nanmedian(1).values
        target = torch.where(use[..., None], where - size * (y - middle[:, None]), nothing[..., None]).nanmedian(1).values
        return weights(distance(torch.full_like(north, size), middle, target))

    best = None
    for w in (from_medians(), trust):  # two starts, and the better end of the two
        for _ in range(rounds):
            s, middle, target, firm = fit(w)
            r = distance(s, middle, target)
            w = weights(r)
        cost = (trust * torch.log1p((r / (cut * noise)) ** 2)).sum(1) + 0.5 * ((s - size) / size_sd) ** 2
        end = (cost, s, middle, target, firm, r, w)
        if best is not None:
            better = cost < best[0]
            end = tuple(torch.where(better.reshape(-1, *[1] * (a.ndim - 1)), a, b) for a, b in zip(end, best))
        best = end
    _, s, middle, target, firm, r, w = best

    # 3. The photo in question, and how far off it may be: shift, size, north, and the ready-made model itself.
    step = y[row, who] - middle
    far = step.norm(dim=1)
    variance = 1 / (w * sure).sum(1).clamp(min=1e-9) + far**2 / firm
    variance = variance + (6 * DEGREE / support.clamp(min=0.5).sqrt() * s * far) ** 2 + (0.10 * s * far) ** 2
    return Laid(
        place=target + s[:, None] * step,
        north=north,
        size=s,
        misfit=(trust * r.clamp(max=30)).sum(1) / trust.sum(1).clamp(min=1e-6),
        agree=w.sum(1) / trust.sum(1).clamp(min=1e-6),
        off=off,
        support=support,
        far=s * far,
        spread=variance.sqrt(),
        good=(has.sum(1) >= 1) & (use.sum(1) >= 3),
    )
