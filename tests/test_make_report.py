"""Checks on the HTML report: photos with a wrong recorded position are marked, and never silently moved."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_report as mr  # noqa: E402

from geoloc.geo import en_to_latlon, latlon_to_en  # noqa: E402
from ready_made.evaluate import RESULTS  # noqa: E402


def photos(rows: list[tuple]) -> pd.DataFrame:
    """rows = (name, phone, seconds, east, north), all from one visit."""
    lat, lon = en_to_latlon(np.array([r[3] for r in rows], dtype=float), np.array([r[4] for r in rows], dtype=float)).T
    when = pd.Timestamp("2026-12-22 18:00") + pd.to_timedelta([r[2] for r in rows], unit="s")
    return pd.DataFrame({"phone": [r[1] for r in rows], "visit": "2026-12-22 night", "lat": lat, "lon": lon,
                         "time": when.strftime("%Y:%m:%d %H:%M:%S")}, index=pd.Index([r[0] for r in rows], name="name"))


def test_wrong_positions(tmp_path):
    meta = photos([
        ("walk_1.jpg", "Galaxy S24 Ultra", 0, 0, 0),
        ("walk_2.jpg", "Galaxy S24 Ultra", 20, 0, 0),    # the phone repeats an old position
        ("walk_3.jpg", "Galaxy S24 Ultra", 40, 40, 0),
        ("ok_1.jpg", "iPhone 16", 0, 5, 5),
        ("ok_2.jpg", "iPhone 16", 3, 6, 5),
        ("jump.jpg", "iPhone 16", 6, 150, 5),            # 144 m in 3 s
        ("ok_3.jpg", "iPhone 16", 9, 8, 5),
    ])
    out = mr.wrong_positions(meta, tmp_path / "no_such_file.csv")
    assert (out.wrong != "").tolist() == [False, True, False, False, False, True, False]
    assert out.wrong["walk_2.jpg"] != out.wrong["jump.jpg"]
    assert 0 < out.right_east["walk_2.jpg"] < 40 and np.isnan(out.right_east["jump.jpg"])  # only Samsung photos are moved

    lat, lon = en_to_latlon(np.array([9.0, 70.0]), np.array([6.0, 80.0])).T
    pd.DataFrame({"name": ["jump.jpg", "ok_3.jpg"], "lat": lat, "lon": lon}).to_csv(tmp_path / "by_hand.csv", index=False)
    out = mr.wrong_positions(meta, tmp_path / "by_hand.csv")
    assert np.allclose(out.loc[["jump.jpg", "ok_3.jpg"], ["right_east", "right_north"]], [[9, 6], [70, 80]], atol=0.05)
    assert out.wrong["ok_3.jpg"] != ""
    assert np.allclose(latlon_to_en(meta.lat, meta.lon)[6], [8, 5], atol=0.05)  # the recorded position stays as it is


def test_largest_errors_are_measured_from_the_right_place():
    nan = np.nan
    meta = pd.DataFrame({"wrong": ["", "old", "jumped"], "right_east": [nan, 0.0, nan], "right_north": [nan, 0.0, nan]}, index=["ok", "moved", "lost"])
    predictions = pd.DataFrame({"east": 3.0, "north": 4.0, "err": [30.0, 70.0, 90.0]}, index=meta.index)
    real = mr.real_errors(meta, predictions)
    assert real.err.to_dict() == {"ok": 30.0, "moved": 5.0}  # the right place of the third photo is not known


def test_visits_table_compares_the_same_photos(tmp_path):
    rows = [("old visit", "14_x", "a", 30.0), ("old visit", "15_y", "a", 20.0),
            ("new visit", "15_y", "b", 90.0)]  # only the newer experiment measured this visit
    pd.DataFrame(rows, columns=["visit", "experiment", "name", "err"]).to_csv(tmp_path / "unseen_visit_id.csv", index=False)
    page = mr.unseen_visits(tmp_path, "id").replace("<wbr>", "")
    assert page.index("15_y") < page.index("14_x")  # the newest first
    assert "<td>90.0</td><td>–</td>" in page
    assert "<td>1</td><td>20.0</td><td>30.0</td>" in page.split('class="best"')[1]  # the last row: only what both measured


def test_the_option_is_shown_with_its_numbers_and_not_as_the_model_in_use():
    page = mr.ready_made_option()
    assert "זה לא המודל הרשמי" in page
    rows = pd.read_csv(RESULTS / "ready_made_model.csv").set_index(["check", "ready_made", "fine_tuned"])
    lines = page.split("<tr class=")[1:]
    assert len(lines) == len(mr.VERSIONS) and 'class="best"' in page and lines[0].startswith('"best"')  # the model in use stands out
    for line, version in zip(lines[1:], list(mr.VERSIONS)[1:]):
        means = [rows.loc[(check, version, tuned), "mean"] for check in ("validation", "visits") for tuned in (False, True)]
        assert "".join(f"<td>{x:.1f}</td>" for x in means) in line


def test_experiments_from_two_runs(tmp_path):
    (tmp_path / "results").mkdir()
    runs = [("4_a", "old", ["p", "q"], 9.0), ("14_b", "old", ["p", "q"], 8.0), ("15_c", "old", ["p", "q"], 7.0),
            ("3_d", "old", ["p", "gone"], 6.0),  # measured on other photos, so it can't be compared
            ("15_c", "new", ["p", "q"], 5.0)]
    for i, (e, run, names, err) in enumerate(runs):
        f = tmp_path / "results" / f"{e}__fold1__seed0__{run}.json"
        f.write_text(json.dumps({"experiment": e, "seed": 0, "names": names, "error_m": [err] * 2, "pred": [[0, 0]] * 2}))
        os.utime(f, (i + 1, i + 1))
    rows, settings = mr.load_results(tmp_path)
    assert settings == "new"
    assert rows.groupby("experiment").err.mean().to_dict() == {"4_a": 9.0, "14_b": 8.0, "15_c": 5.0}

    def visits(run, photos):
        pd.DataFrame(photos, columns=["visit", "experiment", "name", "err"]).to_csv(tmp_path / f"unseen_visit_{run}.csv", index=False)

    visits("new", [("v", "15_c", "a", 20.0)])
    visits("old", [("v", "14_b", "a", 30.0)])
    assert "30.0" in mr.unseen_visits(tmp_path, "new")
    visits("old", [("v", "14_b", "a", 30.0), ("v", "14_b", "b", 30.0)])  # one more photo
    assert "30.0" not in mr.unseen_visits(tmp_path, "new")
