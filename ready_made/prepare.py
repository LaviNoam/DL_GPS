"""Step 1: what the other steps need from the project itself.

Runs the cells of the training notebook up to the one that defines train_predict, so the photos, the split and the corrected positions
are exactly those of our model. Then it trains the model in use (experiment 15) once for every part that is left out, and saves for
each photo of that part our heat map and the training photos that look most like it.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from geoloc.model import (
    MEAN,
    STD,
    TUNED_SIZE,
    GpsModel,
    combine_maps,
    comparable,
    equal_say,
    half_precision,
    normalised,
    patch_positions,
    similar_map,
)
from ready_made.common import FOLDS, PARTS, Folders, K, whole

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "train_gps_local.ipynb"
EXPERIMENT = "15_dinov3_corrected_gps"


def run_notebook(data: Path) -> dict:
    """The variables of the notebook after the cell that defines train_predict."""
    os.environ["GPS_LOCAL"] = str(data)  # read by the notebook
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(NOTEBOOK.parent)
    nb = {"__name__": "notebook", "display": lambda *a, **k: None}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            exec(compile(source, NOTEBOOK.name, "exec"), nb)
            if "def train_predict" in source:
                return nb
    raise RuntimeError("train_predict is not in the notebook")


def compass(data: Path, names) -> np.ndarray:
    """Where the camera looked, degrees clockwise from north, out of the original files. NaN where the phone did not save it."""
    files = {p.name: p for p in (data / "GPS_DATA").resolve().rglob("*") if p.is_file()}
    out = np.full(len(names), np.nan)
    for i, name in enumerate(names):
        with Image.open(files[name]) as im:
            out[i] = float(im.getexif().get_ifd(0x8825).get(17, np.nan))  # GPSInfo, GPSImgDirection
    return out


def photo_table(nb: dict, data: Path) -> pd.DataFrame:
    """One row per photo, in the order of the notebook."""
    sys.path.append(str(NOTEBOOK.parents[1] / "scripts"))  # Colab may have another package with the name "scripts"
    from make_report import load_photos

    meta = nb["meta"]
    table = meta[["name", "phone", "time", "visit", "block", "east", "north"]].copy()
    table["part"], table["test"] = nb["fold"], (nb["fold"] == "TEST") | (nb["home"] == "TEST")
    table["night"], table["by_hand"], table["corrected"] = nb["NIGHT"], nb["BY_HAND"], nb["CORRECTED"]
    table["compass"] = compass(data, table.name)
    wrong = load_photos(data / "GPS_runs").wrong.reindex(table.name)
    table["good"] = (wrong == "").to_numpy()  # the recorded position is not known to be wrong
    return table


def left_out(nb: dict, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Training photos and left-out photos of a part. "final": only the test set is left out."""
    fold, visit = nb["fold"], nb["visit"]
    if part in FOLDS:
        return nb["train_indices"](part, True), np.where(fold == part)[0]
    train = nb["train_indices"]("TEST", True)
    if part == "final":
        return train, np.array([], dtype=int)
    return train[visit[train] != part], np.where((visit == part) & ~np.isin(fold, ["TEST", "ASIDE"]))[0]


def used_for_training(nb: dict, train: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The photos that experiment 15 really learns from, and their positions: the same rule as in train_predict."""
    safe = nb["safe_corrections"](new)
    train = train[(safe | ~(nb["STALE"] | nb["JUMPED"] | nb["BY_HAND"]))[train]]
    return train, np.where(safe[:, None], nb["WALK_EN"], nb["EN"])[train].astype(np.float32)


def as_model(trained: dict) -> GpsModel:
    """What train_predict left behind, as the model that predict_gps would load."""
    saved = {k: trained[k] for k in ("backbone", "mean", "std", "cells", "light", "similar")}
    saved |= {"networks": [{"head": trained["state_dict"], **trained["tuned"]}], "positions": trained["train_positions"]}
    file = io.BytesIO()
    torch.save(saved, file)
    file.seek(0)
    return GpsModel(file)


@torch.no_grad()
def ask(model: GpsModel, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Our heat map for one photo, and its K most similar training photos (numbers in the training list)."""
    im = Image.open(path).convert("RGB")
    size = TUNED_SIZE if im.height >= im.width else TUNED_SIZE[::-1]
    x = torch.from_numpy(np.asarray(im.resize(size, Image.BICUBIC)).copy()).permute(2, 0, 1).float() / 255
    x, net = ((x - MEAN) / STD)[None].to(model.device), model.networks[0]
    with half_precision(model.device):
        tokens = model.backbone.forward_features(x).float()
    f = net["blocks"](tokens, patch_positions(model.backbone, x), x.shape[3] // 16)
    photo = comparable(f, net["gallery_light"], net["gallery_centre"])
    photo = normalised(photo, net["gallery_mean"], net["gallery_matrix"])
    heat = equal_say(model.scores(net["head"], f), model.positions, model.cells, model.how)
    similar = similar_map(photo, net["gallery"], model.positions, model.cells, model.how)
    nearest = (photo @ net["gallery"].T)[0].topk(K).indices
    return combine_maps(heat, similar, model.how)[0].cpu().numpy(), nearest.cpu().numpy()


def run(folders: Folders, nb: dict | None = None) -> None:
    """nb: the variables of the training notebook if it is open, as on Colab. Otherwise its cells are run first."""
    nb = nb or run_notebook(folders.data)
    train, where = used_for_training(nb, *left_out(nb, "final"))
    final = folders.file("ours", "final")
    if not final.exists():
        with whole(folders.file("photos", end="csv")) as f:
            f.write(photo_table(nb, folders.data).to_csv(index=False).encode())
        with whole(folders.file("features", end="npy")) as f:
            np.save(f, nb["TUNED_VIEWS"][:, 0].half().numpy())  # DINOv3 before our training
        with whole(final) as f:
            np.savez(f, train=train, where=where, new=np.array([], dtype=int))
    table, old = folders.table(), np.load(final)
    now = (nb["meta"].name.tolist(), list(nb["fold"]), train.tolist())
    if (table.name.tolist(), table.part.tolist(), old["train"].tolist()) != now or not np.allclose(old["where"], where, atol=0.01):
        raise ValueError(f"The photos have changed since this test was started. To start again, move {final.parent} away.")
    for part in PARTS:
        file = folders.file("ours", part)
        if file.exists():
            continue
        allowed, new = left_out(nb, part)
        train, where = used_for_training(nb, allowed, new)
        assert not table.test.to_numpy()[np.r_[train, new]].any() and not set(train) & set(new)
        nb["train_predict"](EXPERIMENT, allowed, new, 0)
        assert nb["TRAINED"]["train_names"] == table.name.to_numpy()[train].tolist()
        model = as_model(nb["TRAINED"])
        maps, nearest = zip(*(ask(model, nb["LOCAL"] / "images" / (n + ".jpg")) for n in table.name.to_numpy()[new]))
        cells = model.cells.cpu().numpy()
        with whole(file) as f:
            np.savez(f, train=train, where=where, new=new, map=np.stack(maps), similar=train[np.stack(nearest)], cells=cells)
        print(f"{part}: our model learned from {len(train)} photos and was asked about {len(new)}", flush=True)
