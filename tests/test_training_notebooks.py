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
              "WIDE_CELL_M", "WIDE_HEAT_M", "METHODS", "FRESH_ONLY", "LIGHT_REMOVED", "UNSEEN", "FINAL_EXPERIMENT"]:
        assert colab[k] == local[k], f"{k} differs between the notebooks"


def test_both_notebooks_train_the_same_way():
    colab, local = (functions(n) for n in NAMES)
    same = ["assign_split", "train_indices", "seconds_since_gps_update", "load_view", "train_predict", "pick_copies",
            "dinov3_direct", "dinov3_heatmap", "dinov3_wide_map", "dinov3_combined", "direct_regression",
            "anchor_regression", "light_direction", "remove_light"]
    for f in same:
        assert colab[f] == local[f], f"{f} differs between the notebooks"


@pytest.mark.parametrize("name", NAMES)
def test_photos_are_never_cropped(name):
    assert ".crop(" not in functions(name)["load_view"]
