"""scripts/run_training.py: the record of a run."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

pytest.importorskip("nbformat")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_training.py"
HEAD = "experiment,mean,seed std,median,p90,<5m %,<10m %,<20m %\n"


@pytest.mark.parametrize("measured", [True, False])
def test_the_results_table_is_from_this_run(measured, tmp_path, monkeypatch):
    """With ONLY_MODEL = True the notebook measures nothing, and the table of an older run must not be reported as the result."""
    spec = importlib.util.spec_from_file_location("run_training", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "GPS_runs"
    (tmp_path / "GPS_DATA").mkdir()
    out.mkdir()
    (out / "split.csv").write_text("name,fold\n")
    (out / "summary_old.csv").write_text(HEAD + "15,99,0,0,0,0,0,0\n")
    os.utime(out / "summary_old.csv", (1, 1))

    def run_once(nb, on_cell):
        if measured:
            (out / "summary_new.csv").write_text(HEAD + "15,12,0,0,0,0,0,0\n")
            (out / "learning_curves_new.png").write_bytes(b"")

    monkeypatch.setattr(script, "run_once", run_once)
    monkeypatch.setenv("GPS_LOCAL", "")  # the script changes both; this restores them after the test
    monkeypatch.setenv("PATH", os.environ["PATH"])
    assert script.main(["--data", str(tmp_path)]) == 0
    folder = next((out / "reports").iterdir())
    report = json.loads((folder / "report.json").read_text())
    assert report["state"] == "finished" and (folder / "split.csv").exists()
    assert [r["mean"] for r in report.get("results", [])] == ([12] if measured else [])
    assert (folder / "summary.csv").exists() == measured
