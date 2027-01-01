"""Step 6: our heat map together with the answers of the ready-made model, and the error with and without it. Processor only.

Everything that is learned here (certainty, missing directions) comes from the training photos of the part that is being predicted.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from geoloc.model import centre_of_map
from ready_made.certainty import Certainty, adjust, learn, signs
from ready_made.common import FOLDS, PARTS, VISITS, Folders, tuned_part, whole
from ready_made.on_the_map import Laid, lay

RESULTS = Path(__file__).resolve().parents[1] / "results"  # of the repository: the errors and the costs that we measured
GPS_NOISE = 5.0  # usual error of a recorded position, metres
CELL = 6.0**2  # size of a cell of our heat map, square metres
RUNS = (("base", "small"), ("large", "base", "small"))  # versions that are used together
ALONE, TOGETHER = 1.0, 0.75  # how much the spot of every version counts when it is the only one, and when there are several


def on_map(groups: dict, where: np.ndarray, compass: np.ndarray, known: np.ndarray) -> Laid:
    """The first photo of every group, placed by the others. where, compass, known: one row per photo of the table."""
    rows = groups["rows"]
    place, yaw = torch.tensor(groups["place"]), torch.tensor(groups["yaw"])
    there, north = (torch.tensor(a[rows], dtype=torch.float32) for a in (where, compass))
    return lay(place, yaw, there, north, torch.tensor(known[rows]), torch.zeros(len(rows), dtype=torch.long), torch.full(rows.shape, GPS_NOISE))


def directions(groups: dict, where, compass, known) -> tuple[np.ndarray, np.ndarray]:
    """Where the training photos looked, from groups that lie well on the map. Returns sums of (cos, sin) and of their weights."""
    rows, o = groups["rows"], on_map(groups, where, compass, known)
    well = (o.good & (o.off < 8) & (o.support >= 2)).numpy()
    angle = groups["yaw"] + o.north.numpy()[:, None]
    weight = well[:, None] * known[rows] * (groups["bad"] < 0.06) * np.nan_to_num(o.support.numpy())[:, None]
    total, weights = np.zeros((len(known), 2)), np.zeros(len(known))
    np.add.at(total, rows, weight[..., None] * np.stack([np.cos(angle), np.sin(angle)], -1))
    np.add.at(weights, rows, weight)
    return total, weights


def fill_compass(compass: np.ndarray, known: np.ndarray, found: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Directions for training photos whose phone saved none, where the groups agree."""
    total, weights = sum(t for t, _ in found), sum(w for _, w in found)
    agree = (weights > 0) & (np.hypot(*total.T) > 0.85 * np.maximum(weights, 1e-6))
    return np.where(~np.isfinite(compass) & known & agree, np.arctan2(total[:, 1], total[:, 0]), compass)


def learn_certainty(groups: dict, aside: dict | None, where, compass, known) -> Certainty:
    """From the groups of training photos. aside: answers of the fine-tuned model for photos that it never learned from."""

    def honest(g, rows):
        o = on_map(g, where, compass, known)
        error = (o.place - torch.tensor(where[rows], dtype=torch.float32)).norm(dim=1)
        use = o.good & torch.tensor(known[rows])
        return signs(o, torch.tensor(g["bad"]))[use], error[use]

    metres = learn(*honest(groups, groups["rows"][:, 0]))
    return adjust(metres, *honest(aside, aside["rows"][:, 0])) if aside else metres


def combine(heat: torch.Tensor, cells: torch.Tensor, answers: list[tuple[torch.Tensor, torch.Tensor]], weight: float) -> torch.Tensor:
    """Our heat map times a soft spot around the place of every version: small if it is sure, wide if not. Returns places.

    answers: (place, metres that it is probably off) of every version. A spot never rules out the rest of the map.
    """
    score = heat.clamp(min=1e-12).log()
    for place, metres in answers:
        width = (metres * 0.75)[:, None]
        spot = (-torch.cdist(place, cells) / width).exp() * CELL / (2 * np.pi * width**2)
        score = score + weight * (0.7 * spot + 0.3 / len(cells)).log()
    return centre_of_map(score.softmax(1), cells)


def predict(folders: Folders, part: str, sizes: tuple[str, ...], tuned: bool) -> pd.DataFrame:
    """One row per left-out photo: our place alone ("ours"), with every version, and with all of them ("+")."""
    table, z = folders.table(), np.load(folders.file("ours", part))
    known, where = np.zeros(len(table), dtype=bool), np.zeros((len(table), 2))
    known[z["train"]], where[z["train"]] = True, z["where"]
    compass = np.where(known, np.radians(table.compass.to_numpy()), np.nan)
    groups = {s: dict(np.load(folders.file("training", s))) for s in sizes}
    compass = fill_compass(compass, known, [directions(g, where, compass, known) for g in groups.values()])
    heat, cells, answers = torch.tensor(z["map"]), torch.tensor(z["cells"]), {}
    for s in sizes:
        new = dict(np.load(folders.file("new", s + "_tuned" * tuned, part)))
        aside = dict(np.load(folders.file("aside", s, tuned_part(part)))) if tuned else None
        assert (new["rows"][:, 0] == z["new"]).all() and known[new["rows"][:, 1:]].all() and not known[z["new"]].any()
        certainty = learn_certainty(groups[s], aside, where, compass, known)
        o = on_map(new, where, compass, known)
        metres = torch.where(o.good, certainty(signs(o, torch.tensor(new["bad"]))), 99.0)
        answers[s] = (torch.nan_to_num(o.place, nan=1e5), metres)
    places = {"ours": centre_of_map(heat, cells)} | {s: combine(heat, cells, [a], ALONE) for s, a in answers.items()}
    if len(sizes) > 1:
        places["+".join(sizes)] = combine(heat, cells, list(answers.values()), TOGETHER)
    info = table.iloc[z["new"]][["name", "block", "good", "east", "north"]].assign(part=part).reset_index(drop=True)
    error = {k: np.hypot(*(p.numpy() - info[["east", "north"]].to_numpy()).T) for k, p in places.items()}
    return info.drop(columns=["east", "north"]).assign(**error)


def chance_range(change: np.ndarray, block: np.ndarray, draws: int = 4000) -> np.ndarray:
    """95% range of the average change when whole blocks of campus are drawn again and again."""
    number = np.unique(block, return_inverse=True)[1]
    total, count = np.bincount(number, change), np.bincount(number)
    i = np.random.default_rng(0).integers(0, len(count), (draws, len(count)))
    return np.percentile(total[i].sum(1) / count[i].sum(1), [2.5, 97.5])


def compare(rows: pd.DataFrame, versions: str, tuned: bool, check: str) -> dict:
    """One line of the results table: the same photos with our model alone and together with `versions`."""
    a, b, good = rows.ours.to_numpy(), rows[versions].to_numpy(), rows.good.to_numpy(dtype=bool)
    low, high = chance_range(b - a, rows.block.to_numpy())
    numbers = {
        "mean_ours": a.mean(), "mean": b.mean(), "change": (b - a).mean(), "change_low": low, "change_high": high,
        "median_ours": np.median(a), "median": np.median(b), "within_10m_ours": (a < 10).mean(), "within_10m": (b < 10).mean(),
        "good_position_ours": a[good].mean(), "good_position": b[good].mean(),
    }  # fmt: skip
    return {"check": check, "ready_made": versions, "fine_tuned": tuned, "photos": len(rows)} | {k: round(float(v), 3) for k, v in numbers.items()}


def short_table(results: Path = RESULTS / "ready_made_model.csv") -> pd.DataFrame:
    """One row per version: mean error in metres before and after its fine-tuning, seconds per photo and weight of all files."""
    rows, costs = pd.read_csv(results), pd.read_csv(RESULTS / "ready_made_cost.csv").set_index("ready_made")
    table = pd.DataFrame(index=costs.index)
    for check, name in (("validation", "validation"), ("visits", "unseen visits")):
        here = rows[rows.check == check]
        for tuned, when in ((False, "before"), (True, "after")):
            table[f"{name}, {when}"] = here[here.fine_tuned == tuned].set_index("ready_made")["mean"]
        table.loc["our model alone", f"{name}, before"] = here.mean_ours.iloc[0]
    return table.round(1).join(costs)


def run(folders: Folders) -> pd.DataFrame:
    torch.set_num_threads(6)
    lines = []
    for tuned in (False, True):
        done = set()
        for sizes in RUNS:
            rows = pd.concat([predict(folders, part, sizes, tuned) for part in PARTS], ignore_index=True)
            checks = {"validation": rows[rows.part.isin(FOLDS)], "visits": rows[rows.part.isin(VISITS)]} | {v: rows[rows.part == v] for v in VISITS}
            for versions in [v for v in (*sizes, "+".join(sizes)) if v not in done]:
                done.add(versions)
                lines += [compare(r, versions, tuned, check) for check, r in checks.items()]
    results = pd.DataFrame(lines)
    with whole(folders.file("results", end="csv")) as f:
        f.write(results.to_csv(index=False).encode())
    return results
