"""predict_gps with a tiny made-up model: right output, clear errors, and the same steps as the training notebooks."""
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402
from geoloc import model as gps  # noqa: E402
from geoloc.geo import latlon_to_en  # noqa: E402
from test_training_notebooks import NAMES, constants, functions  # noqa: E402

CELLS = torch.tensor([[-60.0, 10.0], [0.0, -20.0], [90.0, 5.0]])


class TinyBackbone(torch.nn.Module):
    """Stands in for DINOv3: 1 whole-image token, 1 extra token and 4 patches, all made from the average colour."""

    num_prefix_tokens = 2

    def forward_features(self, x):
        return x.mean((2, 3))[:, None].repeat(1, 6, 1) * torch.arange(1, 7)[None, :, None]


def weights(winner: int) -> dict:
    """A network that always gives cell number `winner` almost all of the score."""
    bias = torch.full((3,), -30.0)
    bias[winner] = 30.0
    return {"1.0.weight": torch.zeros(4, 6), "1.0.bias": torch.zeros(4), "1.3.weight": torch.zeros(3, 4), "1.3.bias": bias}


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: TinyBackbone())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "gps_model.pt"
    torch.save({"backbone": "tiny", "mean": torch.zeros(6), "std": torch.ones(6), "cells": CELLS,
                "networks": [weights(2), weights(2)]}, path)
    monkeypatch.setenv("GPS_MODEL", str(path))
    monkeypatch.setattr(predict, "_MODEL", None)
    return path


@pytest.mark.parametrize("shape", [(400, 300, 3), (300, 400, 3), (3024, 4032, 3)])
def test_predict_gps_returns_the_position_of_the_best_cell(model_file, shape):
    out = predict.predict_gps(np.random.RandomState(0).randint(0, 256, shape, dtype=np.uint8))
    predict.check_output(out)
    assert np.allclose(latlon_to_en(*out.astype(float)), CELLS[2], atol=0.5)  # float32 degrees are about 0.2 m


def test_missing_model_file_is_explained(monkeypatch, tmp_path):
    monkeypatch.setenv("GPS_MODEL", str(tmp_path / "nothing.pt"))
    monkeypatch.setattr(predict, "_MODEL", None)
    with pytest.raises(FileNotFoundError, match="step 8"):
        predict.predict_gps(np.zeros((40, 30, 3), dtype=np.uint8))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("size", [(1600, 1200), (1200, 1600), (480, 640)])
def test_photo_is_prepared_as_in_training(name, size, tmp_path):
    """The notebook stores a small JPEG copy of the photo (prepare) and reads it again (load_view)."""
    photo = Image.fromarray(np.random.RandomState(1).randint(0, 256, (30, 40, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)
    (tmp_path / "raw").mkdir()
    (tmp_path / "images").mkdir()
    info = types.SimpleNamespace(has_gps=True, width=size[0], height=size[1], lat=0, lon=0, model="", datetime_original="",
                                 h_accuracy_m=1)
    space = {"torch": torch, "np": np, "io": io, "Image": Image, "MEAN": gps.MEAN, "STD": gps.STD, "LOCAL": tmp_path,
             "LONG_SIDE": int(constants(name)["LONG_SIDE"]), "read_bytes": lambda path: b"", "is_four_by_three": lambda w, h: True,
             "read_photo": lambda path: (photo.copy(), info)}
    for f in ("prepare", "load_view"):
        exec(functions(name)[f], space)
    (tmp_path / "images" / "a.jpg").write_bytes(space["prepare"](Path("a"))[1])
    assert torch.equal(gps.prepare(np.asarray(photo)), space["load_view"]("a", 0))


@pytest.mark.parametrize("name", NAMES)
def test_features_and_map_centre_are_the_same_as_in_training(name, model_file):
    space = {"torch": torch, "F": torch.nn.functional, "DEVICE": "cpu"}
    exec("@torch.no_grad()\n" + functions(name)["embed"].removeprefix("@torch.no_grad()\n"), space)
    x = torch.rand(2, 3, 64, 48)
    assert torch.equal(gps.GpsModel(model_file).features(x), space["embed"](TinyBackbone(), "dinov3", x))
    lines = functions(name)["dinov3_heatmap"].split("est = w @ cells")[1]  # the notebook's own loop
    w = torch.rand(5, 3).softmax(1)
    space = {"torch": torch, "w": w, "cells": CELLS, "est": w @ CELLS}
    exec("if True:" + lines.replace("return est", "pass"), space)
    assert torch.equal(gps.centre_of_map(w, CELLS), space["est"])


@pytest.mark.parametrize("name", NAMES)
def test_light_is_removed_as_in_training(name):
    space = {"torch": torch, "F": torch.nn.functional}
    for f in ("light_direction", "remove_light"):
        exec(functions(name)[f], space)
    x, night = torch.rand(40, 6), torch.arange(40) < 15
    light = space["light_direction"](x, night)
    clean = gps.remove_light(x, light)
    assert torch.equal(clean, space["remove_light"](x, light))
    assert torch.allclose(clean[night].mean(0), clean[~night].mean(0), atol=1e-6)  # day and night now look alike on average
    assert not space["light_direction"](x, torch.ones(40, dtype=torch.bool)).any()  # only night photos: nothing to remove


def test_model_file_with_a_light_direction(model_file, monkeypatch):
    """The network answers cell 0 because of one feature direction, and its usual cell 2 once that direction is removed."""
    image = np.full((40, 30, 3), 255, dtype=np.uint8)
    saved = torch.load(model_file, weights_only=True)
    seen = gps.GpsModel(model_file).features(gps.prepare(image)[None])[0]
    direction = seen / seen.norm()
    net = weights(2) | {"1.0.weight": direction.repeat(4, 1), "1.3.weight": torch.tensor([[100.0] * 4, [0.0] * 4, [0.0] * 4])}
    for light, cell in ((None, 0), (direction, 2)):
        torch.save({**saved, "networks": [net]} | ({} if light is None else {"light": light}), model_file)
        assert np.allclose(gps.GpsModel(model_file).predict_en(image), CELLS[cell], atol=0.01)
