"""Step 3: better positions of the training photos, for the fine-tuning only.

The recorded positions are several metres off, and photos taken shortly after each other are off in the same direction. The ready-made
model gives every photo a second opinion from groups with photos of other visits. Both are solved together: all photos at once, in rounds.
Our own model did not get better from these positions. For the ready-made model they helped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ready_made.common import TUNED_PARTS, Folders, Part, load_part, walks, whole
from ready_made.on_the_map import lay

RANDOM, SHARED, MINUTES = 2.5, 4.5, 5  # error of a phone's position: on its own, shared with the photos before it (metres), for how long
GROUP = {"size": 23.0, "size_range": 0.6, "cut": 2.0}  # settings of `lay` for groups of training photos


def usual_error(table: pd.DataFrame) -> np.ndarray:
    """Metres, by the way the position was found: by hand, corrected from the walk, or recorded by the phone."""
    galaxy = table.phone.str.contains("Galaxy")
    return np.select([table.by_hand, table.corrected, galaxy], [5.0, 6.0, 8.0], 5.0)


def better_places(table: pd.DataFrame, part: Part, groups: dict, device: str = "cpu", rounds: int = 6) -> np.ndarray:
    """Positions of part.train. Only positions of this part's training photos are used. groups: from groups.training_groups."""
    k = torch.tensor(part.train, device=device)
    here = torch.full((len(table),), -1, dtype=torch.long, device=device)  # row number of the table -> number in the training list
    here[k] = torch.arange(len(k), device=device)
    known = here >= 0
    recorded = torch.zeros(len(table), 2, device=device)
    recorded[k] = torch.tensor(part.where, device=device, dtype=torch.float32)
    compass = torch.tensor(np.radians(table.compass.to_numpy()), device=device, dtype=torch.float32)
    noise = torch.tensor(usual_error(table), device=device, dtype=torch.float32)

    # How the errors of the recorded positions hang together
    when = pd.to_datetime(table.time, format="%Y:%m:%d %H:%M:%S")
    t = torch.tensor((when - when.min()).dt.total_seconds().to_numpy(), device=device, dtype=torch.float64)[k]
    walk = torch.tensor(walks(table, np.arange(len(table))), device=device)[k]
    fixed = torch.tensor((table.by_hand | table.corrected).to_numpy(), device=device)[k]  # these are off on their own
    together = (walk[:, None] == walk[None]) & ~fixed[:, None] & ~fixed[None]
    C = torch.where(together, SHARED**2 * torch.exp(-(t[:, None] - t[None]).abs() / (60 * MINUTES)), 0.0).double()
    C.diagonal().copy_(torch.where(fixed, noise[k].double() ** 2, SHARED**2 + RANDOM**2))
    C = torch.linalg.inv(C)

    rows = torch.tensor(groups["rows"], device=device)
    n, size = rows.shape
    g = torch.arange(n, device=device).repeat_interleave(size)  # every photo of every group is placed by the others
    who, photo = torch.arange(size, device=device).repeat(n), rows.reshape(-1)
    place, yaw = (torch.tensor(groups[c], device=device)[g] for c in ("place", "yaw"))
    where = recorded.clone()
    for _ in range(rounds):
        o = lay(place, yaw, where[rows][g], compass[rows][g], known[rows][g], who, noise[rows][g], **GROUP)
        doubt = o.doubt()
        ok = o.good & (doubt < 12) & known[photo]
        w = ok / (doubt**2 + 4) / (1 + ((o.place - where[photo]).norm(dim=1) / (2.5 * doubt.clamp(min=3))) ** 2)
        opinions = torch.zeros(len(table), device=device).index_add_(0, photo, ok.float()).clamp(min=1)
        w = (w / opinions[photo].sqrt()).double()[ok]  # opinions about one photo are not independent of each other
        to = here[photo[ok]]
        total = torch.zeros(len(k), dtype=torch.float64, device=device).index_add_(0, to, w)
        asked = torch.zeros(len(k), 2, dtype=torch.float64, device=device).index_add_(0, to, w[:, None] * o.place[ok].double())
        where[k] = torch.linalg.solve(torch.diag(total) + C, asked + C @ recorded[k].double()).float()
    return where[k].cpu().numpy()


def run(folders: Folders) -> None:
    table, groups = folders.table(), dict(np.load(folders.file("training", "large")))
    for name in TUNED_PARTS:
        file, part = folders.file("places", name), load_part(folders, name)
        if file.exists():
            continue
        where = better_places(table, part, groups, "cuda" if torch.cuda.is_available() else "cpu")
        with whole(file) as f:
            np.savez(f, where=where)
        print(f"{name}: positions of {len(where)} photos moved by {np.hypot(*(where - part.where).T).mean():.1f} m on average")
