"""The logic of the option with a ready-made model. Needs neither the photos nor the downloaded model."""
import hashlib
from functools import partial

import numpy as np
import pandas as pd
import pytest
import torch

from ready_made import download, evaluate, prepare
from ready_made.cameras import fit_cameras, to_ground
from ready_made.certainty import adjust, learn
from ready_made.common import Folders, Part, load_part, number_format, whole
from ready_made.evaluate import combine, fill_compass
from ready_made.fine_tune import group_loss, keep_aside
from ready_made.on_the_map import lay, turned, wrap
from ready_made.places import better_places


def a_group(seed=0, photos=10, size=20.0):
    """A group as the ready-made model would answer it without any error: turned, shifted and without a scale."""
    rng = np.random.default_rng(seed)
    where = torch.tensor(rng.uniform(-15, 15, (1, photos, 2)) + [100, -50], dtype=torch.float32)
    compass = torch.tensor(rng.uniform(-np.pi, np.pi, (1, photos)), dtype=torch.float32)
    north = torch.tensor([float(rng.uniform(-3, 3))])
    place = turned((where - where.mean(1, keepdim=True)) / size, -north) + 0.7
    return place, wrap(compass - north[:, None]), where, compass


def place_first(place, yaw, where, compass, use=None):
    use = torch.ones(yaw.shape, dtype=torch.bool) if use is None else use
    return lay(place, yaw, where, compass, use, torch.zeros(len(yaw), dtype=torch.long), torch.full(yaw.shape, 5.0))


def test_a_photo_is_placed_by_the_others():
    place, yaw, where, compass = a_group()
    o = place_first(place, yaw, where, compass)
    assert o.good.all()
    assert (o.place - where[:, 0]).norm() < 0.5


def test_single_wrong_positions_and_compasses_hardly_matter():
    place, yaw, where, compass = a_group(1)
    wrong_where, wrong_compass = where.clone(), compass.clone()
    wrong_where[0, 3] += 60
    wrong_compass[0, 5] += 2
    wrong_compass[0, 7] = float("nan")
    o = place_first(place, yaw, wrong_where, wrong_compass)
    assert (o.place - where[:, 0]).norm() < 1.5
    assert o.agree[0] < place_first(place, yaw, where, compass).agree[0]


def test_the_position_of_the_photo_itself_is_never_used():
    place, yaw, where, compass = a_group(2)
    before = place_first(place, yaw, where, compass)
    other_where, other_compass = where.clone(), compass.clone()
    other_where[0, 0] += 500
    other_compass[0, 0] = 1.0
    after = place_first(place, yaw, other_where, other_compass)
    assert torch.equal(before.place, after.place) and torch.equal(before.spread, after.spread)


def test_photos_that_may_not_be_used_change_nothing():
    """In the evaluation these are photos outside the training list of the part."""
    place, yaw, where, compass = a_group(3)
    use = torch.ones(1, 10, dtype=torch.bool)
    use[0, 6:] = False
    other = where.clone()
    other[0, 6:] = 9999
    assert torch.equal(place_first(place, yaw, where, compass, use).place, place_first(place, yaw, other, compass, use).place)
    use[0, 3:] = False
    assert not place_first(place, yaw, where, compass, use).good.any()  # two photos are not enough


def test_cameras_are_found_from_their_rays():
    height, width, focal = 504, 378, 400.0
    angle = torch.tensor([0.0, 0.8])
    rotation = torch.stack([torch.tensor([[a.cos(), 0, a.sin()], [0, 1, 0], [-a.sin(), 0, a.cos()]]) for a in angle])
    v, u = torch.meshgrid((torch.arange(36) + 0.5) * 14 - 252, (torch.arange(27) + 0.5) * 14 - 189, indexing="ij")
    rays = torch.stack([u / focal, v / focal, torch.ones_like(u)]).reshape(3, -1)
    direction = (rotation @ rays).reshape(1, 2, 3, 36, 27) * 3  # their length says nothing
    centre = torch.tensor([[1.0, 2.0, 3.0], [-4.0, 0.0, 1.0]])
    origin = centre[None, :, :, None, None].expand(1, 2, 3, 36, 27)
    got = fit_cameras(direction, origin, torch.ones(1, 2, 36, 27), torch.full((1, 2), 550.0), height, width)
    assert torch.allclose(got[0][0], centre, atol=1e-4) and torch.allclose(got[1][0], rotation, atol=1e-3)
    assert torch.allclose(got[2], torch.tensor(focal), atol=1.0) and got[3].max() < 0.001


def test_on_the_ground_only_the_horizontal_part_counts():
    upright = torch.eye(3).expand(1, 3, 3, 3)
    centre = torch.tensor([[[0.0, 0, 0], [3.0, 5.0, 4.0], [3.0, -7.0, 4.0]]])  # the second axis points down
    place, yaw = to_ground(centre, upright)
    assert torch.allclose((place[0, 1] - place[0, 0]).norm(), torch.tensor(5.0)) and torch.allclose(place[0, 1], place[0, 2])
    assert torch.allclose(yaw, yaw[:, :1].expand(1, 3))


def test_certainty_knows_good_answers_from_bad_ones():
    torch.manual_seed(0)
    sign = torch.rand(600, 1)
    error = (1 + 20 * sign[:, 0]) * torch.rand(600) * 2
    metres = learn(sign, error)
    assert metres(torch.tensor([[0.9]])) > 3 * metres(torch.tensor([[0.05]]))
    better = adjust(metres, sign, error / 3)  # the same photos after a fine-tuning
    assert better(torch.tensor([[0.9]])) < 0.6 * metres(torch.tensor([[0.9]]))


def test_a_sure_answer_moves_our_place_and_an_unsure_one_hardly():
    axis = torch.arange(0.0, 120, 6)
    cells = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    ours, other = torch.tensor([[30.0, 30.0]]), torch.tensor([[60.0, 30.0]])
    heat = (-torch.cdist(ours, cells) / 12).softmax(1)
    sure, unsure = (combine(heat, cells, [(other, torch.tensor([m]))], 1.0) for m in (2.0, 99.0))
    assert (sure - other).norm() < 8 and (unsure - ours).norm() < 3
    far_off = combine(heat, cells, [(torch.tensor([[1e5, 1e5]]), torch.tensor([99.0]))], 1.0)  # a group that could not be laid
    assert (far_off - ours).norm() < 1


def test_missing_directions_come_only_from_groups_that_agree():
    compass, known = np.array([0.5, np.nan, np.nan, np.nan]), np.array([True, True, True, False])
    total = np.array([[0, 2.0], [0, 2.0], [0.1, 0], [0, 2.0]])  # sums of (cos, sin): photo 2 was seen in all directions
    got = fill_compass(compass, known, [(total, np.full(4, 2.0))])
    assert got[0] == 0.5 and got[1] == pytest.approx(np.pi / 2) and np.isnan(got[2:]).all()


def test_photos_kept_aside_are_not_learned_from():
    rng = np.random.default_rng(0)
    where, walk = rng.uniform(0, 200, (600, 2)), rng.integers(0, 4, 600)
    aside, learned = keep_aside(where, walk)
    assert 0.1 < aside.mean() < 0.2 and not (aside & learned).any()
    metres = np.hypot(*(where[aside][:, None] - where[learned][None]).transpose(2, 0, 1))
    assert metres[walk[aside][:, None] == walk[learned][None]].min() >= 12


def test_the_fine_tuning_rewards_a_group_that_fits_the_map():
    place, yaw, where, compass = (x[0] for x in a_group(4))
    right = group_loss(place, yaw, where, compass)
    off = place.clone()
    off[0] += 1.0  # the first photo 20 m off
    off.requires_grad_(True)
    wrong = group_loss(off, yaw, where, compass)
    wrong.backward()
    assert right < 0.01 < wrong and torch.isfinite(off.grad).all() and off.grad[0].norm() > off.grad[1:].norm(dim=1).max()


def test_better_places_use_only_the_training_photos_of_the_part():
    n = 12
    rng = np.random.default_rng(5)
    real = rng.uniform(-12, 12, (n, 2))
    recorded = real + rng.normal(0, 4, (n, 2))
    compass = rng.uniform(0, 360, n)
    table = pd.DataFrame({"phone": "iPhone", "visit": [f"day {i}" for i in range(n)], "time": "2026:12:15 10:00:00", "compass": compass})
    table["by_hand"] = table["corrected"] = False
    rows = np.stack([np.r_[i, np.delete(np.arange(n), i)] for i in range(n)])
    groups = {"rows": rows, "place": (real[rows] / 23).astype(np.float32), "yaw": np.radians(compass[rows]).astype(np.float32)}
    part = Part(np.arange(n - 2), recorded[: n - 2].astype(np.float32), np.array([n - 2, n - 1]))
    got = better_places(table, part, groups)
    assert got.shape == (n - 2, 2)
    assert np.hypot(*(got - real[: n - 2]).T).mean() < 0.8 * np.hypot(*(recorded - real)[: n - 2].T).mean()
    table.loc[n - 2 :, "compass"] = 0.0  # what is recorded for the left-out photos must not matter
    assert np.allclose(got, better_places(table, part, groups))


def test_one_fine_tuning_leaves_out_all_four_folds(tmp_path):
    from ready_made.common import FOLDS, Folders

    folders = Folders(tmp_path, tmp_path)
    for k, fold in enumerate(FOLDS):  # every fold trains on the photos of the other three
        train = np.array([i for i in range(20) if i % 5 != k])
        np.savez(folders.file("ours", fold), train=train, where=np.c_[train, train].astype(float), new=np.arange(k, 20, 5))
    part = load_part(folders, "folds")
    assert part.train.tolist() == [4, 9, 14, 19] and part.where[:, 0].tolist() == [4, 9, 14, 19]
    assert sorted(part.new) == [i for i in range(20) if i % 5 != 4]


def test_half_written_files_never_look_finished(tmp_path):
    file = tmp_path / "answers.npz"
    with pytest.raises(ConnectionError), whole(file) as f:
        f.write(b"half")
        raise ConnectionError  # Colab disconnects
    assert not file.exists()
    with whole(file) as f:
        np.savez(f, a=np.arange(3))
    assert np.load(file)["a"].tolist() == [0, 1, 2] and [x.name for x in tmp_path.iterdir()] == ["answers.npz"]


def test_number_format_fits_the_graphics_card(monkeypatch):
    for card, expected in (((8, 9), torch.bfloat16), ((7, 5), torch.float32)):  # an RTX 40 card and Colab's T4
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, card=card: card)
        assert number_format("cuda") == expected
    assert number_format("cpu") == torch.float32


def test_a_download_is_kept_only_if_it_is_the_right_file(tmp_path, monkeypatch):
    pages = tmp_path / "pages" / "DA3" / "resolve" / "v1"
    pages.mkdir(parents=True)
    (pages / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(download, "PAGES", (tmp_path / "pages").as_uri())
    target = tmp_path / "weights" / "model.safetensors"
    for right in ("0" * 64, hashlib.sha256(b"weights").hexdigest()):
        monkeypatch.setattr(download, "FILES", {"small": ("DA3", "v1", right)})
        if right.startswith("0000"):
            with pytest.raises(ValueError):
                download.fetch(target, partial(download.weights, "small"))
            assert not target.exists()
        else:
            download.fetch(target, partial(download.weights, "small"))
    assert target.read_bytes() == b"weights"
    download.fetch(target, lambda part: pytest.fail("it is there already"))


def test_step_1_does_not_mix_two_lists_of_photos(tmp_path, monkeypatch):
    """New photos change the row numbers in all files of the test, so it has to be started again in an empty folder."""
    table = pd.DataFrame({"name": ["a", "b"], "visit": "v", "phone": "p", "part": ["TRAIN", "fold1"]})
    monkeypatch.setattr(prepare, "photo_table", lambda nb, data: table)
    monkeypatch.setattr(prepare, "left_out", lambda nb, part: (np.array([0]), np.array([1])))
    monkeypatch.setattr(prepare, "used_for_training", lambda nb, train, new: (train, nb["EN"][train]))
    monkeypatch.setattr(prepare, "PARTS", ())
    nb = {"meta": table[["name"]], "fold": table.part.to_numpy(), "TUNED_VIEWS": torch.zeros(2, 1, 4), "EN": np.zeros((2, 2))}
    folders = Folders(tmp_path, tmp_path)
    prepare.run(folders, nb)
    prepare.run(folders, nb)  # the same photos: goes on
    for change in ({"fold": np.array(["TRAIN", "fold2"])}, {"EN": np.ones((2, 2))}):  # another split, a corrected position
        with pytest.raises(ValueError, match="start again"):
            prepare.run(folders, {**nb, **change})


def test_table_of_results_in_short():
    table = evaluate.short_table()
    rows = pd.read_csv(evaluate.RESULTS / "ready_made_model.csv")
    assert set(table.index) == {"our model alone", *rows.ready_made}
    row = rows[(rows.check == "visits") & (rows.ready_made == "base") & rows.fine_tuned].iloc[0]
    assert table.loc["base", "unseen visits, after"] == round(row["mean"], 1) and table.loc["base", "weight_gb"] > 0
    assert table.drop(index="our model alone").notna().all(axis=None)
