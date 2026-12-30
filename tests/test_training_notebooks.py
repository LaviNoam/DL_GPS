"""Checks on the two training notebooks: the old-GPS rule works, and Colab and local train the same way."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
              "WIDE_CELL_M", "WIDE_HEAT_M", "RETAKE_S", "METHODS", "FRESH_ONLY", "LIGHT_REMOVED", "WITH_ASIDE", "UNSEEN",
              "FINAL_EXPERIMENT", "TUNED_EPOCHS", "TUNED_LR", "TUNED_COPIES", "TUNED_SEEDS", "TUNED", "BACKBONE", "TOKEN_SCALE"]:
        assert colab[k] == local[k], f"{k} differs between the notebooks"


def test_both_notebooks_train_the_same_way():
    colab, local = (functions(n) for n in NAMES)
    same = ["assign_split", "train_indices", "seconds_since_gps_update", "load_view", "train_predict", "pick_copies",
            "dinov3_direct", "dinov3_heatmap", "dinov3_wide_map", "dinov3_combined", "direct_regression",
            "anchor_regression", "light_direction", "remove_light", "random_copies", "map_cells", "map_target", "map_loss",
            "is_sideways", "get_tokens", "tuned_features", "seeds"]
    for f in same:
        assert colab[f] == local[f], f"{f} differs between the notebooks"
    progress = "        if ON_EPOCH:\n            ON_EPOCH(epoch + 1, TUNED_EPOCHS, history[-1])\n"  # only on your own computer
    assert colab["dinov3_tuned"] == local["dinov3_tuned"].replace(progress, "")


@pytest.mark.parametrize("name", NAMES)
def test_photos_are_never_cropped(name):
    assert ".crop(" not in functions(name)["load_view"]
