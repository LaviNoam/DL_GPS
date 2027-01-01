"""Checks on the two training notebooks: the wrong-GPS rules work, and Colab and local train the same way."""
import ast
import builtins
import io
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from tqdm import tqdm

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
NAMES = ["train_gps_colab.ipynb", "train_gps_local.ipynb"]


def functions(name: str) -> dict[str, str]:
    """Source of every top-level function in a notebook."""
    found = {}
    for cell in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "\n!" in "\n" + source or "\n%" in "\n" + source:
            continue  # shell and magic commands are not Python
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                found[node.name] = ast.get_source_segment(source, node)
    return found


@pytest.mark.parametrize("name", NAMES)
def test_age_of_a_repeated_position(name):
    # Phone A stands still in the data for 12 s, then updates. Phone B is separate. Rows are not in time order.
    photos = [("A", 12, 1.0), ("A", 0, 1.0), ("A", 4, 1.0), ("A", 15, 2.0), ("B", 6, 1.0), ("B", 7, 1.0)]
    meta = pd.DataFrame({"phone": [p for p, _, _ in photos], "visit": "2026-12-15 day"})
    space = {
        "np": np,
        "meta": meta,
        "when": pd.Series(pd.Timestamp("2026-12-15 14:00") + pd.to_timedelta([s for _, s, _ in photos], unit="s")),
        "EN": np.array([[x, 0.0] for _, _, x in photos]),
    }
    exec(functions(name)["seconds_since_gps_update"], space)
    assert space["seconds_since_gps_update"]().tolist() == [12, 0, 4, 0, 0, 1]


@pytest.mark.parametrize("name", NAMES)
def test_which_photos_may_train(name):
    """Set-aside (blurry) photos join only on request, and never next to a held-out photo or inside the test set."""
    rows = [  # part of its block, set aside, east (m), seconds, visit
        ("fold1", False, 0, 0, "day 1"),       # 0 held out
        ("TRAIN", False, 3, 300, "day 1"),     # 1 same visit, within 5 m of photo 0
        ("TRAIN", False, 50, 10, "day 1"),     # 2 an ordinary training photo
        ("TEST", False, 90, 900, "day 1"),     # 3 locked
        ("fold1", True, 1, 500, "day 1"),      # 4 blurry, in the held-out block
        ("TEST", True, 91, 950, "day 1"),      # 5 blurry, in a test block
        ("TRAIN", True, 30, 40, "day 1"),      # 6 blurry, taken 40 s after photo 0
        ("TRAIN", True, 30, 400, "day 1"),     # 7 blurry, fine for training
        ("TRAIN", True, 1, 90000, "day 2"),    # 8 the same place on another visit
    ]
    home, aside, east, seconds, visit = (np.array(c, dtype=object) for c in zip(*rows))
    aside = aside.astype(bool)
    space = {
        "np": np, "home": home, "ASIDE": aside, "visit": visit, "BUFFER_M": 5, "RETAKE_S": 60,
        "fold": np.where(aside, "ASIDE", home),
        "EN": np.stack([east.astype(float), np.zeros(len(rows))], 1),
        "when": pd.Series(pd.Timestamp("2026-12-15 10:00") + pd.to_timedelta(seconds.astype(int), unit="s")),
    }
    exec(functions(name)["train_indices"], space)
    assert space["train_indices"]("fold1").tolist() == [2]
    assert space["train_indices"]("fold1", aside=True).tolist() == [2, 7, 8]
    assert 5 not in space["train_indices"]("TEST", aside=True)


@pytest.mark.parametrize("name", NAMES)
def test_corrected_photos_never_give_away_a_held_out_photo(name):
    """Photo 0 is held out and photo 1 is in the test set. Every other photo has a corrected position."""
    unknown = (np.nan, np.nan)
    rows = [  # recorded position, probable position, visit, the photos this position comes from
        ((50, 50), unknown, "day 1", (-1, -1)),      # 0 held out
        ((200, 50), (215, 50), "day 1", (-1, -1)),   # 1 test
        ((90, 90), (70, 90), "day 1", (8, 9)),       # 2 fine
        ((90, 90), (57, 57), "day 1", (8, 9)),       # 3 moved into the square of photo 0 (45 to 60 m)
        ((90, 90), (44, 51), "day 1", (8, 9)),       # 4 moved to the next square, but only 6 m from photo 0: fine
        ((90, 90), (50, 44.9), "day 1", (8, 9)),     # 5 also in the next square, 5.1 m away: fine
        ((90, 90), (50, 61), "day 1", (0, 9)),       # 6 corrected with the position of photo 0
        ((90, 90), (218, 53), "day 1", (8, 9)),      # 7 within 5 m of where photo 1 probably was
        ((90, 90), (100, 20), "day 1", (8, 9)),      # 8 shows the same view as photo 1
        ((90, 90), (52, 52), "day 2", (8, 9)),       # 9 the same place on another visit: fine
        ((90, 90), (44.5, 50), "day 1", (8, 9)),     # 10 fine, unless photos closer than 6 m are left out
        ((90, 90), (120, 20), "day 1", (-1, -1)),    # 11 placed by hand, taken 40 s after photo 0
        ((90, 90), (120, 20), "day 1", (-1, -1)),    # 12 placed by hand, taken 90 s after photo 0: fine
        ((90, 90), (120, 20), "day 2", (-1, -1)),    # 13 placed by hand, on another visit: fine
    ]
    recorded, probable, visit, source = zip(*rows)
    seconds = [0, 5000] + [20] * 9 + [40, 90, 0]
    space = {
        "np": np, "BUFFER_M": 5, "SQUARE_M": 15, "RETAKE_S": 60, "meta": range(len(rows)), "visit": np.array(visit, dtype=object),
        "fold": np.array(["fold1", "TEST"] + ["TRAIN"] * 12, dtype=object), "CORRECTED": np.arange(len(rows)) > 1,
        "when": pd.Series(pd.Timestamp("2026-12-15 10:00") + pd.to_timedelta(seconds, unit="s")), "BY_HAND": np.arange(len(rows)) > 10,
        "EN": np.array(recorded, dtype=float), "WALK_EN": np.array(probable, dtype=float),
        "WALK": pd.DataFrame(source, columns=["before", "after"]), "LOOK_ALIKES": np.array([[8, 1]]),
    }
    exec(functions(name)["safe_corrections"], space)
    safe = lambda held: np.where(space["safe_corrections"](np.array(held, dtype=int)))[0].tolist()
    assert safe([0]) == [2, 4, 5, 9, 10, 12, 13]
    assert safe([]) == [2, 3, 4, 5, 6, 9, 10, 11, 12, 13]  # the test photo counts as held out in every run
    space["BUFFER_M"] = 6
    assert safe([0]) == [2, 4, 9, 12, 13]


@pytest.mark.parametrize("name", NAMES)
def test_which_positions_an_experiment_trains_on(name):
    """Photos 0 to 6: good, old, old and corrected, jumped, corrected but too close to the held-out photo, held out,
    and placed by hand but too close to the held-out photo."""
    used = {}
    space = {
        "np": np, "torch": torch, "DEVICE": "cpu", "EPOCHS": 1, "TRAINED": {}, "MODELS": {"dinov2": ""}, "BACKBONE": {},
        "FEATURES": {"dinov2": torch.rand(7, 4)}, "NIGHT": np.zeros(7, dtype=bool), "LIGHT_REMOVED": set(),
        "FRESH_ONLY": {"14"}, "CORRECTED_GPS": {"15"}, "meta": pd.DataFrame({"name": list("abcdefg")}),
        "EN": np.arange(14.0).reshape(7, 2), "WALK_EN": np.arange(14.0).reshape(7, 2) + 100, "BY_HAND": np.arange(7) == 6,
        "STALE": np.array([0, 1, 1, 0, 1, 0, 0], dtype=bool), "JUMPED": np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool),
        "safe_corrections": lambda held: np.isin(np.arange(7), [2] if len(held) else [2, 4, 6]),
        "METHODS": dict.fromkeys(["8", "14", "15"], lambda d: used.update(tr=d["tr"].tolist(), P=d["P"].tolist()) or d["Zv"]),
    }
    exec(functions(name)["train_predict"], space)

    def train(exp, held_out):
        space["train_predict"](exp, np.array([0, 1, 2, 3, 4, 6]), np.array(held_out), 0)
        assert space["TRAINED"]["train_names"] == [space["meta"].name[i] for i in used["tr"]]
        return dict(zip(used["tr"], used["P"]))

    assert train("8", [5]) == {i: [2 * i, 2 * i + 1] for i in [0, 1, 2, 3, 4, 6]}
    assert train("14", [5]) == {0: [0, 1], 3: [6, 7], 6: [12, 13]}
    assert train("15", [5]) == {0: [0, 1], 2: [104, 105]}
    assert train("15", [0]) == {0: [0, 1], 2: [104, 105], 4: [108, 109], 6: [112, 113]}  # step 8 predicts a training photo: nothing is held out


def constants(name: str) -> dict[str, str]:
    """Every top-level setting written in capitals, such as CELL_M, with its value as source text."""
    found = {}
    for cell in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code" or "\n!" in "\n" + source or "\n%" in "\n" + source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper():
                found.setdefault(node.targets[0].id, ast.get_source_segment(source, node.value))
    return found


def test_both_notebooks_use_the_same_settings():
    colab, local = (constants(n) for n in NAMES)
    for k in ["BUFFER_M", "SEEDS", "EPOCHS", "N_COPIES", "COPY_SHARE", "INPUT_DROPOUT", "MAX_GPS_AGE_S", "CELL_M", "HEAT_M",
              "SQUARE_M", "CORRECTED", "CORRECTED_GPS", "HAND_FILE",
              "WIDE_CELL_M", "WIDE_HEAT_M", "RETAKE_S", "METHODS", "FRESH_ONLY", "LIGHT_REMOVED", "WITH_ASIDE", "UNSEEN",
              "FINAL_EXPERIMENT", "TUNED_EPOCHS", "TUNED_LR", "TUNED_COPIES", "TUNED_SEEDS", "TUNED", "BACKBONE", "TOKEN_SCALE",
              "PLACE_WEIGHT", "EXPERIMENTS", "CHOSEN", "ONLY_MODEL"]:
        assert colab[k] == local[k], f"{k} differs between the notebooks"


@pytest.mark.parametrize("name", NAMES)
def test_run_all_trains_the_model_in_use(name):
    """Without a change in the settings, a teammate gets the model of predict_gps and its error, and the test set stays locked."""
    values = constants(name)
    assert ast.literal_eval(values["EXPERIMENTS"]) == [ast.literal_eval(values["FINAL_EXPERIMENT"])]
    assert ast.literal_eval(values["ONLY_MODEL"]) is False
    assert ast.literal_eval(values["RUN_FINAL_TEST"]) is False


def cell(name: str, cell_id: str) -> str:
    """Source of one cell."""
    cells = json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]
    return next("".join(c["source"]) for c in cells if c["id"] == cell_id)


@pytest.mark.parametrize("name", NAMES)
def test_only_the_model(name, tmp_path):
    """ONLY_MODEL = True trains the two networks of the final model and nothing else. If the run is stopped in the second one,
    the next start keeps the first."""
    trained, stop_at, TRAINED = [], [1], {}

    def train_predict(exp, tr, va, seed):
        if seed in stop_at:
            raise ConnectionError  # Colab disconnects
        trained.append(seed)
        TRAINED.update(experiment=exp, mean=torch.zeros(2), train_names=["a", "b"], train_positions=torch.zeros(2, 2),
                       state_dict={"w": torch.tensor([float(seed)])}, tuned={"blocks": {"b": torch.ones(2)}})

    exp = ast.literal_eval(constants(name)["FINAL_EXPERIMENT"])
    space = {
        "np": np, "pd": pd, "torch": torch, "json": json, "io": io, "time": time, "os": os, "tqdm": tqdm, "OUT": tmp_path,
        "display": lambda *a, **k: SimpleNamespace(update=lambda *a, **k: None), "duration": str, "write_status": print,
        "ONLY_MODEL": False, "CHOSEN": [exp], "FOLDS": ["fold1", "fold2"], "seeds": lambda e: [0, 1], "DINOV3": [""] * 3 + [exp],
        "FINGERPRINT": "abc", "WITH_ASIDE": {exp}, "TUNED": {exp}, "TRAINED": TRAINED, "train_predict": train_predict,
        "fold": np.array(["TRAIN", "fold1", "fold2", "TEST"]), "visit": np.array(["day 1", "day 1", "day 2", "day 2"]),
        "meta": pd.DataFrame({"name": list("abcd")}), "train_indices": lambda held_out, aside: np.array([0, 1, 2]),
    }
    exec(functions(name)["save_atomic"], space)
    (tmp_path / "models").mkdir()
    train = cell(name, "c13")
    train = train[train.index("runs = ") :]  # after the settings id
    exec(train.splitlines()[0], space)
    assert len(space["runs"]) == 4  # 2 folds x 2 random starts

    space["ONLY_MODEL"] = True
    for source in [train] + [cell(name, c) for c in ["local-curves"] * ("local" in name) + ["c15", "unseen-visit-code", "c17"]]:
        exec(source, space)
    assert trained == [] and not list(tmp_path.glob("*.*"))  # no table and no plot that could be taken for a result
    with pytest.raises(ConnectionError):
        exec(cell(name, "save-model-code"), space)
    assert not (tmp_path / "gps_model.pt").exists() and len(list((tmp_path / "models").iterdir())) == 1
    stop_at.clear()
    exec(cell(name, "save-model-code"), space)
    assert trained == [0, 1]
    saved = torch.load(tmp_path / "gps_model.pt", weights_only=True)
    assert [n["head"]["w"].item() for n in saved["networks"]] == [0, 1]
    assert (saved["photos"], saved["settings"], saved["positions"].shape) == (2, "abc", (2, 2)) and "train_names" not in saved
    assert not list((tmp_path / "models").iterdir())


@pytest.mark.parametrize("name", NAMES)
def test_the_option_only_shows_its_results(name, tmp_path, monkeypatch):
    """Run all shows the results of the option with a ready-made model. It starts nothing, downloads nothing and writes nothing."""
    order = [c["id"] for c in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]]
    assert order.index("ready-made-code") > order.index("save-model-code")  # the model in use is complete before it
    text = cell(name, "ready-made-text")
    assert "not in use" in text.splitlines()[0]
    from ready_made import __main__ as test

    started, shown = [], []
    monkeypatch.setattr(test, "in_notebook", lambda nb, data, da3: started.append((data, da3)))
    space = {"OUT": tmp_path / "GPS_runs", "LOCAL": tmp_path / "work", "display": shown.append}
    source = cell(name, "ready-made-code")
    exec(source, space)
    assert not started and not list(tmp_path.iterdir())
    for version, when in (("our model alone", "before"), ("base", "after"), ("large+base+small", "after")):  # the text has the same numbers
        assert " | {:.1f} m | {:.1f} m |\n".format(*(shown[0].loc[version, f"{c}, {when}"] for c in ("validation", "unseen visits"))) in text
    if "colab" in name:
        exec(source.replace("RUN_READY_MADE = False", "RUN_READY_MADE = True"), space)
        assert started == [(tmp_path, tmp_path / "work" / "depth_anything_3")]  # the folder that holds GPS_DATA and GPS_runs


@pytest.mark.parametrize("name", NAMES)
def test_the_option_finds_what_it_needs_in_the_notebook(name):
    """ready_made/prepare.py takes variables of the open notebook: nb["..."]."""
    needed = set(re.findall(r'nb\["(\w+)"\]', (NOTEBOOKS.parent / "ready_made" / "prepare.py").read_text(encoding="utf-8"))) - {"cells"}
    defined = set()
    for c in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code" and "\n!" not in "\n" + "".join(c["source"]):
            for node in ast.parse("".join(c["source"])).body:  # only what the notebook itself defines, not its functions
                names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                defined |= {node.name} if isinstance(node, ast.FunctionDef) else names
    assert len(needed) > 12 and needed <= defined


def test_both_notebooks_train_the_same_way():
    colab, local = (functions(n) for n in NAMES)
    same = ["assign_split", "train_indices", "seconds_since_gps_update", "load_view", "train_predict", "pick_copies",
            "dinov3_direct", "dinov3_heatmap", "dinov3_wide_map", "dinov3_combined", "direct_regression",
            "anchor_regression", "light_direction", "remove_light", "random_copies", "map_cells", "map_target", "map_loss",
            "is_sideways", "get_tokens", "tuned_features", "seeds", "get_look_alikes", "safe_corrections"]
    for f in same:
        assert colab[f] == local[f], f"{f} differs between the notebooks"
    progress = "        if ON_EPOCH:\n            ON_EPOCH(epoch + 1, TUNED_EPOCHS, history[-1])\n"  # only on your own computer
    assert colab["dinov3_tuned"] == local["dinov3_tuned"].replace(progress, "")


@pytest.mark.parametrize("name", NAMES)
def test_photos_are_never_cropped(name):
    assert ".crop(" not in functions(name)["load_view"]


@pytest.mark.parametrize("name", NAMES)
def test_every_name_is_defined(name):
    """A name that is used but never defined would stop a long training run half-way."""
    used, defined = set(), set(dir(builtins)) | {"display", "get_ipython"}
    for cell in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = re.sub(r"(?m)^(\s*)[!%].*", r"\1pass", "".join(cell["source"]))  # shell and magic commands
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Name):
                (used if isinstance(node.ctx, ast.Load) else defined).add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.arg):
                defined.add(node.arg)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                defined.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                defined.add(node.name)
    assert sorted(used - defined) == []
