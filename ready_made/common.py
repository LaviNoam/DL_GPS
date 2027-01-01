"""Folders, parts and the comparison of photos: what all the steps share."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from geoloc.model import comparable, learn_comparison, normalised, remove_light

K = 9  # similar training photos that the ready-made model sees together with a photo
SIZES = ("small", "base", "large")  # the three versions of the ready-made model
FOLDS = ("fold1", "fold2", "fold3", "fold4")  # the usual validation photos
VISITS = ("2026-12-15 day", "2026-12-22 night", "2026-12-30 night")  # whole visits that are left out of training
PARTS = FOLDS + VISITS
TUNED_PARTS = ("folds", *VISITS)  # one fine-tuning serves all four folds: it learns only from photos that are in none of them


@dataclass(frozen=True)
class Folders:
    data: Path  # GPS_local: holds GPS_DATA and GPS_runs, as for the training notebook
    da3: Path  # the downloaded ready-made model

    def file(self, *words: str, end: str = "npz") -> Path:
        """A file of this test: file("new", "base", "fold1") is GPS_runs/ready_made/new__base__fold1.npz."""
        folder = self.data / "GPS_runs" / "ready_made"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{'__'.join(words).replace(' ', '_')}.{end}"

    def table(self) -> pd.DataFrame:
        """One row per photo. All other files refer to photos by their row number here."""
        return pd.read_csv(self.file("photos", end="csv"), dtype={"name": str, "visit": str, "phone": str})


@dataclass(frozen=True)
class Part:
    train: np.ndarray  # row numbers of the training photos
    where: np.ndarray  # their positions, metres east and north, as our model used them
    new: np.ndarray  # row numbers of the photos that are left out


@contextmanager
def whole(file: Path) -> Iterator[BinaryIO]:
    """A file to write to. It gets its real name only when it is complete, so a stop can't leave half a file that looks finished."""
    part = file.with_name(file.name + ".tmp")
    with open(part, "wb") as f:
        yield f
    part.replace(file)


def number_format(device: str) -> torch.dtype:
    """bfloat16 on graphics cards that have it (RTX 30 series and newer), otherwise full precision, for example on Colab's T4."""
    fast = device == "cuda" and torch.cuda.get_device_capability() >= (8, 0)
    return torch.bfloat16 if fast else torch.float32


def tuned_part(part: str) -> str:
    return "folds" if part in FOLDS else part


def load_part(folders: Folders, name: str) -> Part:
    """A part saved by prepare.py. "folds": the training photos that all four folds have in common, and all 452 validation photos."""
    if name != "folds":
        z = np.load(folders.file("ours", name))
        return Part(z["train"], z["where"], z["new"])
    parts = [load_part(folders, f) for f in FOLDS]
    train = reduce(np.intersect1d, [p.train for p in parts])
    where = [p.where[np.searchsorted(p.train, train)] for p in parts]
    assert all(np.allclose(where[0], w) for w in where)
    return Part(train, where[0], np.concatenate([p.new for p in parts]))


def walks(table: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """A number for every walk: one visit with one phone."""
    return np.unique((table.visit + "|" + table.phone).to_numpy(dtype=str)[rows], return_inverse=True)[1]


@torch.no_grad()
def similarity(features: np.ndarray, ask: np.ndarray, part: Part, table: pd.DataFrame, device: str) -> torch.Tensor:
    """How much each photo `ask` looks like every training photo, with little influence of light and phone, as in experiment 15.

    features: of DINOv3 before any training of ours, one row per photo of the table.
    """
    known, new = (torch.tensor(features[rows], device=device).float() for rows in (part.train, ask))
    night = torch.tensor(table.night.to_numpy(dtype=bool)[part.train], device=device)
    light = F.normalize(known[night].mean(0) - known[~night].mean(0), dim=0)
    centre = remove_light(known, light).mean(0)
    known, new = comparable(known, light, centre), comparable(new, light, centre)
    walk = torch.tensor(walks(table, part.train), device=device)
    where = torch.tensor(part.where, device=device, dtype=torch.float32)
    mean, matrix = known.mean(0), learn_comparison(known, where, walk[:, None] != walk[None])
    return normalised(new, mean, matrix) @ normalised(known, mean, matrix).T
