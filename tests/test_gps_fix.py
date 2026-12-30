"""Checks on the corrected positions of experiment 15."""
import cv2
import numpy as np
import pandas as pd
import pytest

from geoloc.gps_fix import correct_positions, gps_jumps, look_alikes, positions_on_walk, same_view, view_points


def test_gps_jumps_are_positions_nobody_could_walk_to():
    seconds = np.array([0, 10, 20, 24, 25, 30, 40, 50])
    walk = np.array([[0, 0], [10, 0], [20, 0], [24, 3], [24, 3], [30, 0], [40, 0], [40, 0]], dtype=float)  # 1 m/s east
    assert not gps_jumps(walk, seconds, speed=2, noise=10).any()
    jump = walk.copy()
    jump[3:5] = [24, 110]  # two photos in the middle, with the same wrong position
    jump[0] = [0, -80]  # and the first photo
    assert gps_jumps(jump, seconds, speed=2, noise=10).tolist() == [True, False, False, True, True, False, False, False]
    assert not gps_jumps(jump, seconds * 100, speed=2, noise=10).any()  # with enough time it is an ordinary walk
    assert gps_jumps(np.zeros((0, 2)), np.zeros(0), speed=2, noise=10).tolist() == []


def test_positions_between_two_updates():
    """The owner walks 1 m/s east. The phone writes a new position every 20 s, and it is 10 s old by then."""
    seconds = np.arange(0, 70, 5.0)
    recorded = np.stack([np.floor(seconds / 20) * 20 - 10, np.zeros(len(seconds))], 1)
    trusted = seconds % 20 == 0
    place, before, after = positions_on_walk(recorded, seconds, trusted, delay=10, max_gap=30)
    known = seconds < 50  # the last position was found at 60 s, and shows where the phone was at 50 s
    assert np.isfinite(place[:, 0]).tolist() == known.tolist()
    walking = (seconds >= 10) & known  # until 10 s the first position counts as the start of the walk
    assert np.allclose(place[walking], np.stack([seconds, np.zeros(len(seconds))], 1)[walking])
    assert before[known].tolist() == [0, 0, 4, 4, 4, 4, 8, 8, 8, 8] and after[known].tolist() == [4, 4, 8, 8, 8, 8, 12, 12, 12, 12]
    assert set(before[~known]) == set(after[~known]) == {-1}
    assert np.isnan(positions_on_walk(recorded, seconds, trusted, delay=10, max_gap=15)[0]).all()  # too far apart
    assert np.isnan(positions_on_walk(recorded, seconds, trusted & False)[0]).all()  # nothing to go by


def test_only_wrong_positions_of_slow_phones_are_corrected():
    seconds = [0, 10, 20, 30, 40, 50, 60]
    east = [0, 0, 20, 20, 20, 50, 50]  # new positions at 0, 20 and 50 s
    rows = [(phone, s, e, 0.0) for phone in ("Galaxy S24", "iPhone 16") for s, e in zip(seconds, east)]
    rows[4] = ("Galaxy S24", 40, 20, 300.0)  # and a jump at 40 s
    order = np.random.RandomState(0).permutation(len(rows))  # the photos are not in order of time
    m = pd.DataFrame(rows, columns=["phone", "s", "east", "north"]).iloc[order].reset_index(drop=True)
    when = pd.Timestamp("2026-12-15 14:00") + pd.to_timedelta(m.s, unit="s")
    old = m.s.isin([10, 30, 60]) | ((m.s == 40) & (m.phone == "iPhone 16"))
    out = correct_positions(m[["east", "north"]].values, when, m.phone, ["day 1"] * len(m), old)
    assert m[out.jumped][["phone", "s"]].values.tolist() == [["Galaxy S24", 40]]
    assert sorted(m[out.corrected][["phone", "s"]].values.tolist()) == [["Galaxy S24", s] for s in (10, 30)]
    now = out.assign(s=m.s, phone=m.phone).query("corrected").set_index("s")
    # The phone was at 20 m at 10 s and at 50 m at 40 s, so at 30 s it was at 40 m. The jump is never used.
    assert now.north.tolist() == [0, 0] and now.east[30] == pytest.approx(40) and now.east[10] == pytest.approx(20)
    assert m.s[now.before].tolist() == [20, 20] and m.s[now.after].tolist() == [50, 50]
    assert out.east[m.phone == "iPhone 16"].isna().all()


def picture(seed: int) -> np.ndarray:
    """A made-up scene with many distinctive points."""
    rng = np.random.RandomState(seed)
    image = np.full((600, 700), 128, dtype=np.uint8)
    for _ in range(250):
        x, y = int(rng.randint(700)), int(rng.randint(600))
        cv2.rectangle(image, (x, y), (x + int(rng.randint(8, 60)), y + int(rng.randint(8, 60))), int(rng.randint(256)), -1)
    return image


def test_photos_of_the_same_view(tmp_path):
    scene, other = picture(0), picture(1)
    images = [scene[:480, :640], scene[60:540, 40:680], other[:480, :640], np.full((480, 640), 90, dtype=np.uint8)]
    paths = [tmp_path / f"p{i}.jpg" for i in range(4)]  # 0 and 1: one step aside. 2: another place. 3: a blank wall
    for path, image in zip(paths, images):
        cv2.imwrite(str(path), image)
    points = [view_points(p) for p in paths]
    assert same_view(points[0], points[1])
    assert not same_view(points[0], points[2]) and not same_view(points[0], points[3])

    features = np.array([[1, 0.1], [1, 0.2], [0.9, 0.3], [1, 0]])
    day, blocks = np.array(["day 1"] * 4, dtype=object), np.array(list("abcd"), dtype=object)
    assert look_alikes([0], [1, 2, 3], features, day, blocks, paths).tolist() == [[0, 1]]
    assert len(look_alikes([0], [1, 2, 3], features, np.array(["day 1", "day 2", "day 1", "day 1"], dtype=object), blocks, paths)) == 0
    assert len(look_alikes([0], [1], features, day, np.array(list("aacd"), dtype=object), paths)) == 0  # one block
    assert look_alikes([], [1, 2], features, day, blocks, paths).shape == (0, 2)
