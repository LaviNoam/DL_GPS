"""predict_gps with a tiny made-up model: right output, clear errors, and the same steps as the training notebooks."""
import ast
import copy
import hashlib
import io
import json
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageEnhance

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict  # noqa: E402
from geoloc import model as gps  # noqa: E402
from geoloc.geo import latlon_to_en  # noqa: E402
from test_training_notebooks import NAMES, NOTEBOOKS, constants, functions  # noqa: E402

CELLS = torch.tensor([[-60.0, 10.0], [0.0, -20.0], [90.0, 5.0]])
CREATE_MODEL = timm.create_model
ALL_TUNED = max(gps.TUNED_BLOCKS.values())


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


# --- Experiments 14 and 15: the last blocks of DINOv3 are trained too ---


def small_dinov3():
    """The structure of DINOv3 with random weights, only much smaller. init_values=1: untrained blocks also change something."""
    torch.manual_seed(0)
    size = dict(embed_dim=32, depth=ALL_TUNED + 1, num_heads=2, init_values=1.0)
    return CREATE_MODEL("vit_small_patch16_dinov3", pretrained=False, num_classes=0, dynamic_img_size=True, **size).eval()


@pytest.mark.parametrize("count", gps.TUNED_BLOCKS.values())
@torch.no_grad()
def test_cutting_dinov3_in_two_changes_nothing(count):
    whole, x = small_dinov3(), torch.rand(2, 3, 64, 48)
    frozen = copy.deepcopy(whole)
    last = gps.LastBlocks(frozen, count)
    assert len(frozen.blocks) == ALL_TUNED + 1 - count and len(last.blocks) == count
    tokens, n, columns = whole.forward_features(x), whole.num_prefix_tokens, x.shape[3] // 16
    expected = torch.cat([gps.join_tokens(tokens, n), gps.left_minus_right(tokens[:, n:], columns)], 1)
    assert torch.allclose(last(frozen.forward_features(x), gps.patch_positions(frozen, x), columns), expected, atol=1e-5)


def test_using_less_memory_does_not_change_what_is_learned(monkeypatch):
    """While learning, the blocks run through checkpoint. Features and gradients must be those of a plain run."""
    frozen, x = small_dinov3(), torch.rand(2, 3, 64, 48)
    last = gps.LastBlocks(frozen).train()
    tokens, positions, found = frozen.forward_features(x).detach(), gps.patch_positions(frozen, x), []
    calls = []
    for run in (gps.checkpoint, lambda block, *a, use_reentrant, **k: calls.append(block) or block(*a, **k)):
        monkeypatch.setattr(gps, "checkpoint", run)
        last.zero_grad()
        features = last(tokens, positions, 3)
        (features * torch.arange(features.shape[1])).sum().backward()
        found.append([features.detach(), *(p.grad.clone() for p in last.parameters() if p.grad is not None)])
    assert len(calls) == ALL_TUNED and len(found[0]) == len(found[1]) > ALL_TUNED
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(*found))


def test_mirror_images_differ_in_left_minus_right():
    photo = torch.rand(1, 4, 6, 8)  # 4 rows of 6 patches
    side, mirrored = (gps.left_minus_right(p.flatten(1, 2), 6) for p in (photo, photo.flip(2)))
    assert torch.allclose(side, -mirrored, atol=1e-5) and side.norm().item() == pytest.approx(1)
    photo = torch.zeros(1, 4, 6, 2)
    photo[:, :, :3, 0] = photo[:, :, 3:, 1] = 1  # the first feature only on the left, the second only on the right
    assert torch.allclose(gps.left_minus_right(photo.flatten(1, 2), 6), torch.tensor([[1.0, -1.0]]) / 2**0.5)


def test_similar_photos_pull_the_map_to_where_they_were_taken():
    where = torch.tensor([[-60.0, 10.0], [90.0, 5.0]])
    flat = torch.full((1, 3), 1 / 3)
    for how in gps.SIMILAR.values():
        similar = gps.similar_map(torch.tensor([[0.0, 1.0]]), torch.eye(2), where, CELLS, how)  # looks like the second training photo
        assert similar.argmax() == 2 and similar.sum().item() == pytest.approx(1)
        assert gps.combine_maps(flat, similar, how).argmax() == 2  # the network has no opinion: similar photos decide
        assert gps.combine_maps(torch.tensor([[0.98, 0.01, 0.01]]), flat, how).argmax() == 0  # and the other way round


def test_places_with_few_photos_get_a_say():
    """30 training photos lie at cell 0, 3 at cell 1 and one at cell 2. The network prefers cell 0, because it has seen it more often."""
    where = CELLS[[0] * 30 + [1] * 3 + [2]]
    heat = torch.tensor([[0.6, 0.01, 0.39], [0.98, 0.01, 0.01]])
    same = gps.equal_say(heat, where, CELLS, {"metres": 10.0})  # a file from before this step
    assert torch.allclose(same, heat)
    fair = gps.equal_say(heat, where, CELLS, gps.SIMILAR["15"])
    assert torch.allclose(fair.sum(1), torch.ones(2)) and (fair[:, 2] > heat[:, 2]).all()
    assert fair[0].argmax() == 2 and fair[1].argmax() == 0  # a clear answer stays what it was
    assert torch.allclose(gps.equal_say(heat, CELLS, CELLS, gps.SIMILAR["15"]), heat, atol=1e-3)  # the same number everywhere


def test_learned_comparison_finds_the_same_place_in_another_light():
    """40 places, photographed on two visits. The light changes the features of a photo more than the place does."""
    torch.manual_seed(0)
    place, light = torch.randn(40, 16), torch.randn(3, 16)
    photos = lambda n: torch.nn.functional.normalize(place.repeat(n, 1) + torch.randn(40 * n, 3) @ light, dim=1)
    known, new = photos(2), photos(1)
    where = torch.arange(40.0)[:, None].repeat(2, 2) * 100
    visit = torch.arange(80) < 40
    matrix = gps.learn_comparison(known, where, visit[:, None] != visit[None])
    found = lambda a, b: ((a @ b.T).argmax(1) % 40 == torch.arange(40)).float().mean().item()
    after = [gps.normalised(x, known.mean(0), matrix) for x in (new, known)]
    assert found(new, known) < 0.5 and found(*after) > 0.9
    assert torch.allclose(after[0].norm(dim=1), torch.ones(40))
    assert torch.equal(gps.learn_comparison(known, where, torch.zeros(80, 80, dtype=torch.bool)), torch.eye(16))  # one visit, one phone
    assert torch.equal(gps.learn_comparison(known, torch.arange(80.0)[:, None] * 15, visit[:, None] != visit[None]), torch.eye(16))  # too far


def test_photos_of_one_place_learn_to_look_alike():
    """Photo 1 shows the place of the new photo on another visit, photo 0 on the same visit, and photo 2 another place."""
    metres, other, known = torch.tensor([[1.0, 2.0, 90.0]]), torch.tensor([[False, True, True]]), torch.eye(3)
    loss = [gps.same_place_loss(known[[i]], known, metres, other).item() for i in range(3)]
    assert loss[1] < 0.1 and loss[2] > 5
    assert 0.5 < loss[0] < 1  # like photo 0 only: that says nothing, so both others are equally likely
    photo = torch.rand(1, 3, requires_grad=True)
    gps.same_place_loss(photo, known, metres, other & (metres > 50)).backward()  # its place was photographed only once
    assert not photo.grad.any()


@pytest.mark.parametrize("exp", ["14_dinov3_tuned", "15_dinov3_corrected_gps"])
@pytest.mark.parametrize("name", NAMES)
def test_a_trained_model_gives_the_same_position_in_predict_gps(name, exp, tmp_path, monkeypatch):
    """Train it briefly on made-up photos with the notebook's code, save it with step 8, and load it in GpsModel."""
    rng, train, new = np.random.RandomState(0), np.arange(10), np.arange(10, 14)
    (tmp_path / "images").mkdir()
    photos = []
    for i in range(14):  # every fourth photo is sideways
        size = (200, 150) if i % 4 == 0 else (150, 200)
        photos.append(np.asarray(Image.fromarray(rng.randint(0, 256, (4, 4, 3), dtype=np.uint8)).resize(size, Image.BICUBIC)))
        Image.fromarray(photos[i]).save(tmp_path / "images" / f"p{i}.jpg", quality=gps.JPEG_QUALITY)
    space = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "pd": pd, "io": io, "os": os, "json": json,
             "copy": copy, "hashlib": hashlib, "Image": Image, "ImageEnhance": ImageEnhance, "DEVICE": "cpu",
             "ThreadPoolExecutor": ThreadPoolExecutor, "tqdm": lambda x, **k: x, "write_status": print, "ON_EPOCH": None,
             "LOCAL": tmp_path, "OUT": tmp_path, "FINGERPRINT": "test", "TRAINED": {}, "UNSEEN": [exp],
             "FINAL_EXPERIMENT": exp, "MEAN": gps.MEAN, "STD": gps.STD,
             "meta": pd.DataFrame({"name": [f"p{i}" for i in range(14)], "aside": False, "phone": "A"}),
             "visit": np.array([f"day {i // 7}" for i in range(14)], dtype=object),  # every place on two visits
             "EN": np.tile(rng.uniform(0, 100, (7, 2)), (2, 1)) + rng.uniform(0, 5, (14, 2)), "NIGHT": np.arange(14) % 3 == 0, "STALE": np.arange(14) == 9}
    space |= {"WALK_EN": space["EN"] + 20, "JUMPED": np.zeros(14, dtype=bool), "BY_HAND": np.zeros(14, dtype=bool), "safe_corrections": lambda held: np.arange(14) == 9}
    space |= {"CORRECTED_GPS": {exp} - {"14_dinov3_tuned"}, "FRESH_ONLY": {exp} & {"14_dinov3_tuned"}}
    for k in ("N_SIMILAR", "SIMILAR", "TUNED_BLOCKS", "TUNED_SIZE", "LastBlocks", "centre_of_map", "combine_maps", "comparable",
              "equal_say", "half_precision", "learn_comparison", "normalised", "patch_positions", "same_place_loss", "similar_map"):
        space[k] = getattr(gps, k)
    for k in ("COPY_SHARE", "INPUT_DROPOUT", "WIDE_CELL_M", "WIDE_HEAT_M", "TUNED_LR", "TUNED_COPIES", "TOKEN_SCALE", "EPOCHS",
              "PLACE_WEIGHT"):
        space[k] = float(constants(name)[k]) if "." in constants(name)[k] or "e" in constants(name)[k] else int(constants(name)[k])
    space |= {"TUNED_EPOCHS": 2, "TUNED_SEEDS": 1, "SEEDS": [0], "NO_SEED": set(), "WITH_ASIDE": set()}
    space |= {k: {exp} for k in ("TUNED", "LIGHT_REMOVED")}
    backbone = {"14": "dinov3_small", "15": "dinov3_sides"}[exp[:2]]
    space |= {"BACKBONE": {exp: backbone}, "MODELS": dict.fromkeys(("dinov3_small", "dinov3_sides"), "small")}
    for f in ("short_hash", "save_atomic", "load_view", "is_sideways", "get_tokens", "mlp", "random_copies", "pick_copies",
              "map_cells", "map_target", "map_loss", "light_direction", "remove_light", "tuned_features", "dinov3_tuned",
              "seeds", "train_predict"):
        exec(functions(name)[f], space)
    methods = ast.parse(constants(name)["METHODS"], mode="eval").body
    space["METHODS"] = {k.value: eval(ast.unparse(v), space) for k, v in zip(methods.keys, methods.values) if k.value == exp}

    # The notebook's preparation, training and step 8. The only change: it also predicts photos 10 to 13.
    monkeypatch.setattr(timm, "create_model", lambda *a, **k: small_dinov3())
    cells = ["".join(c["source"]) for c in json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))["cells"]]
    prepare = next(c for c in cells if "UNTRAINED = LastBlocks(frozen)" in c).split("# drop_path_rate")[1]
    step_8 = next(c for c in cells if "predict.py can only load" in c)
    exec("#" + prepare, space | {"timm": timm, "FEATURES": space.setdefault("FEATURES", {})}, space)
    predicted, train_predict = [], space["train_predict"]
    space["train_predict"] = lambda exp, tr, va, s: predicted.append(train_predict(exp, tr, new, s))
    space["train_indices"] = lambda part, aside=False: train
    exec(step_8, space)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = gps.GpsModel(tmp_path / "gps_model.pt")
    assert np.allclose([model.predict_en(photos[i]) for i in new], predicted[0], atol=0.2)
    saved = torch.load(tmp_path / "gps_model.pt", weights_only=True)
    where = space["EN"][train]
    where[9] += 20  # photo 9 has an old position: experiment 14 leaves it out, experiment 15 corrects it
    where = where[:9] if exp == "14_dinov3_tuned" else where
    assert "p0" not in str(saved.keys()) and saved["photos"] == len(where)
    assert np.allclose(saved["positions"], where, atol=1e-3)
    assert len(saved["mean"]) == small_dinov3().num_features * (3 if exp[:2] == "15" else 2)  # only experiment 15 tells left from right
    assert saved["similar"] == gps.SIMILAR[exp[:2]] and ("gallery_matrix" in saved["networks"][0]) == (exp[:2] == "15")
    start, learned = gps.LastBlocks(small_dinov3()).state_dict(), saved["networks"][0]["blocks"]
    changed = {int(k.split(".")[1]) for k, v in learned.items() if k.startswith("blocks.") and not torch.equal(v, start[k].to(v.dtype))}
    assert changed == set(range(ALL_TUNED - gps.TUNED_BLOCKS[exp[:2]], ALL_TUNED))
    if exp == "14_dinov3_tuned":  # a file from before the settings were saved, which holds only the 4 trained blocks, gives the same answer
        old = {k: v for k, v in saved.items() if k != "similar"} | {"networks": [{**n, "blocks": {}} for n in saved["networks"]]}
        for net, n in zip(old["networks"], saved["networks"]):
            for k, v in n["blocks"].items():
                part, number, *rest = k.split(".")
                if part != "blocks" or int(number) in changed:
                    net["blocks"][".".join([part, str(int(number) - min(changed)), *rest]) if part == "blocks" else k] = v
        torch.save(old, tmp_path / "old.pt")
        assert np.allclose(gps.GpsModel(tmp_path / "old.pt").predict_en(photos[10]), model.predict_en(photos[10]), atol=0.2)
