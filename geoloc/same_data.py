"""Does this computer, or the shared Drive, hold the data that the model in use was trained on?

results/split.csv lists the photos of the last full training, and the part of each one (TEST, fold1 to fold4 or TRAIN).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SPLIT_IN_USE = Path(__file__).resolve().parents[1] / "results" / "split.csv"


def part_of_every_photo(t: pd.DataFrame) -> pd.Series:
    """Names -> parts. The second copy of a photo is called "a (1).jpg" on Drive and "a(1).jpg" elsewhere: the same photo."""
    part = t.fold.where(~t.aside.astype(bool), t.fold + ", blurry")
    return part.set_axis(t.name.str.replace(" (", "(", regex=False))


def data_differences(photos: pd.DataFrame, path: str | Path = SPLIT_IN_USE) -> list[str]:
    """What differs from the data of the model in use, in words. An empty list means: the same photos in the same parts.

    photos has the columns name, fold (its part) and aside (set aside as blurry), like split.csv.
    Blurry photos are compared too, because the model learns from them.
    """
    old, new = (part_of_every_photo(t) for t in (pd.read_csv(path), photos))
    both = old.index.intersection(new.index)
    groups = {
        "photos are missing": old.index.difference(new.index),
        "photos are new": new.index.difference(old.index),
        "photos are in another part": both[old[both].to_numpy() != new[both].to_numpy()],
    }
    return [f"{len(names)} {what}, for example {', '.join(names[:3])}" for what, names in groups.items() if len(names)]
