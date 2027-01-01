"""How many metres is an answer of the ready-made model probably off?

Learned from the training photos: each of them is placed by photos of other visits or phones, so its error is honest.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn

from ready_made.on_the_map import Laid

Certainty = Callable[[torch.Tensor], torch.Tensor]  # signs of an answer -> metres that it is probably off


def signs(laid: Laid, bad: torch.Tensor) -> torch.Tensor:
    """What can tell a good answer from a bad one. bad: groups x photos, from cameras.py (radians)."""

    def between(x, low, high):
        return torch.nan_to_num(x, nan=high).clamp(low, high)

    bad = bad * 57.3
    return torch.stack(
        [
            between(laid.spread, 1, 60).log(),
            between(laid.off, 0, 45) / 15,
            laid.agree,
            between(laid.support, 0, 9) / 4,
            between(laid.misfit, 0, 30).add(1).log(),
            between(laid.far, 0, 80).add(1).log(),
            (between(laid.size, 2, 200) / 23).log(),
            between(bad[:, 0], 0, 20).add(0.3).log(),
            between(bad.median(1).values, 0, 20).add(0.3).log(),
            *torch.zeros(3, len(bad)),  # left empty: how similar the photos look did not help
        ],
        1,
    ).float()


def loss(scale: torch.Tensor, error: torch.Tensor) -> torch.Tensor:
    """Errors are expected to spread like a round Laplace spot, so a few huge ones don't decide. scale: logarithm of its width."""
    return error.clamp(max=120) * (-scale).exp() + 2 * scale


def learn(x: torch.Tensor, error: torch.Tensor, seeds: int = 2, steps: int = 300) -> Certainty:
    """x: signs of training photos, error: how far their answers are from the recorded position (metres)."""
    mean, std, nets = x.mean(0), x.std(0) + 1e-6, []
    for seed in range(seeds):
        torch.manual_seed(seed)
        layers = [nn.Linear(x.shape[1], 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1)]
        net = nn.Sequential(*layers).to(x.device)
        nn.init.zeros_(net[-1].weight)
        nn.init.constant_(net[-1].bias, 2.0)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            i = torch.randint(len(x), (256,), device=x.device)
            scale = net((x[i] - mean) / std)[:, 0].clamp(0.5, 5)
            total = loss(scale, error[i]).mean() + 0.02 * scale.var()
            opt.zero_grad()
            total.backward()
            opt.step()
            sched.step()
        nets.append(net.eval())

    @torch.no_grad()
    def metres(y):
        return torch.stack([net((y - mean) / std)[:, 0].clamp(0.5, 5) for net in nets]).mean(0).exp() * 2

    return metres


def adjust(before: Certainty, x: torch.Tensor, error: torch.Tensor) -> Certainty:
    """After the fine-tuning the answers are better, also on photos it never saw, so the certainty is set again.

    x, error: photos that were kept aside from the fine-tuning. They are few, so only two numbers are learned.
    """
    shift, stretch = torch.zeros(1, requires_grad=True), torch.ones(1, requires_grad=True)
    opt = torch.optim.Adam([shift, stretch], lr=0.03)
    old = (before(x) / 2).log()
    for _ in range(400):
        scale = (shift + stretch * old).clamp(0, 5)
        total = loss(scale, error).sum() + 2 * shift[0] ** 2 + 8 * (stretch[0] - 1) ** 2
        opt.zero_grad()
        total.backward()
        opt.step()
    a, b = shift.detach(), stretch.detach()
    return lambda y: (a + b * (before(y) / 2).log()).clamp(0, 5).exp() * 2
