import json
import os

import pytest

from scripts.collect_results import END, START, collect

HEADER = "experiment,mean,seed std,median,p90,<5m %,<10m %,<20m %,day,night\n"


def fake_runs(tmp_path, final=True):
    runs = tmp_path / "GPS_runs"
    runs.mkdir()
    (runs / "split.csv").write_text(
        "name,fold,block,visit,phone,time\n"
        "a,TEST,b1,v1,p,t\nb,fold1,b2,v1,p,t\nc,fold2,b3,v2,p,t\nd,TRAIN,b4,v2,p,t\n")
    old = runs / "summary_old11111.csv"
    old.write_text(HEADER + "1_mean,99,,99,99,0,0,0,99,99\n")
    os.utime(old, (1, 1))  # older than the next one
    (runs / "summary_new22222.csv").write_text(  # the notebook sorts by name, so 10 comes before 5
        HEADER + "10_dinov3_combined,12.3,0.1,9.9,20.0,20.0,50.0,80.0,11,14\n"
                 "1_mean,40.2,,35.0,80.1,2.0,10.5,30.0,38,45\n"
                 "5_retrieval_residual,9.84,0.31,7.2,18.0,30.1,61.6,90.2,9,12\n")
    if final:
        (runs / "FINAL_TEST.json").write_text(json.dumps({
            "summary": {"experiment": "5_retrieval_residual", "photos": 170, "settings": "new22222",
                        "mean": 10.43, "median": 7.9, "p90": 19.0,
                        "<5m %": 28.0, "<10m %": 58.2, "<20m %": 89.0},
            "names": ["a"], "error_m": [[1.0]]}))
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n## Results\n{START}\nNo results yet.\n{END}\n\n## Tests\n")
    return runs, readme


def test_collect_copies_files_and_fills_readme(tmp_path):
    runs, readme = fake_runs(tmp_path)
    out = collect(runs, results=tmp_path / "results", readme=readme)
    assert out == {"settings": "new22222", "experiments": 3, "split": True, "final": True}

    res = tmp_path / "results"
    assert (res / "split.csv").read_text() == (runs / "split.csv").read_text()
    assert "5_retrieval_residual" in (res / "validation_summary.csv").read_text()  # newest summary
    final = json.loads((res / "final_test.json").read_text())
    assert final["photos"] == 170 and "names" not in final  # summary only

    text = readme.read_text(encoding="utf-8")
    assert "No results yet" not in text
    assert "settings `new22222`" in text and "the 2 validation photos" in text
    assert "| `5_retrieval_residual` | 9.8 | 7.2 | 18.0 | 30% | 62% | 90% | 0.3 |" in text
    assert "| `1_mean` | 40.2 |" in text and "| – |" in text  # no seed std for 1_mean
    assert "Lowest mean error: **`5_retrieval_residual`**, 9.8 m." in text
    assert text.index("| `1_mean`") < text.index("| `5_retrieval_residual`") < text.index("| `10_dinov3_combined`")
    assert "**Final test**" in text and "58% within 10 m" in text
    assert text.startswith("# Title") and text.endswith("## Tests\n")

    collect(runs, results=res, readme=readme)  # running again replaces, never duplicates
    assert readme.read_text(encoding="utf-8").count(START) == 1 and readme.read_text(encoding="utf-8").count("**Final test**") == 1


def test_experiments_from_two_runs(tmp_path):
    runs, readme = fake_runs(tmp_path, final=False)
    (runs / "summary_new22222.csv").write_text(
        "experiment,settings,mean\n1_mean,old11111,40.2\n10_dinov3_combined,new22222,12.3\n")
    collect(runs, "new22222", results=tmp_path / "results", readme=readme)
    text = readme.read_text(encoding="utf-8")
    assert "settings `old11111` and `new22222`" in text
    assert "| `1_mean` | `old11111` | 40.2 |" in text and "| `10_dinov3_combined` | `new22222` | 12.3 |" in text


def test_a_run_of_one_experiment_keeps_the_others(tmp_path):
    runs, readme = fake_runs(tmp_path, final=False)
    res = tmp_path / "results"
    collect(runs, "new22222", results=res, readme=readme)
    (runs / "summary_one33333.csv").write_text(HEADER + "5_retrieval_residual,8.1,0.2,6.0,15.0,40.0,70.0,95.0,7,9\n")
    out = collect(runs, "one33333", results=res, readme=readme)
    text = readme.read_text(encoding="utf-8")
    assert out["experiments"] == 3 and "settings `new22222` and `one33333`" in text
    assert "| `1_mean` | `new22222` | 40.2 |" in text and "| `10_dinov3_combined` | `new22222` | 12.3 |" in text
    assert "| `5_retrieval_residual` | `one33333` | 8.1 |" in text and "9.8" not in text  # trained again: only the new row

    # With other validation photos the errors can't be compared, so the old rows go
    (runs / "split.csv").write_text((runs / "split.csv").read_text().replace("b,fold1", "b,fold2"))
    assert collect(runs, "one33333", results=res, readme=readme)["experiments"] == 1
    assert "`1_mean`" not in readme.read_text(encoding="utf-8")


def test_choose_summary_and_no_final_yet(tmp_path):
    runs, readme = fake_runs(tmp_path, final=False)
    out = collect(runs, "old11111", results=tmp_path / "results", readme=readme)
    assert out["settings"] == "old11111" and not out["final"]
    assert "Final test: not run yet." in readme.read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        collect(runs, "missing", results=tmp_path / "results", readme=readme)


def test_repo_readme_has_results_block():
    from scripts.collect_results import README
    text = README.read_text(encoding="utf-8")
    assert text.count(START) == 1 and text.count(END) == 1
