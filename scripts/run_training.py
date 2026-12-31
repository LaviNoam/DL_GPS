"""Run notebooks/train_gps_local.ipynb without opening Jupyter, and keep a record of the run.

The notebook saves its progress after every step, so if it crashes (for example, the GPU runs
out of memory) it is started again and continues from the last saved step.

Every start creates its own folder, GPS_local/GPS_runs/reports/<date_time>/:
  report.json           state, times, attempts, errors and the results table (updated while running)
  executed.ipynb/.html  the notebook with all its output
  history.jsonl         every status message of this run, with GPU memory use
  summary.csv, learning_curves.png, split.csv    copies of the final results (with ONLY_MODEL only split.csv)

Usage:
    python scripts/run_training.py --data /path/to/GPS_local
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "train_gps_local.ipynb"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def save_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def results_table(summary: Path) -> list[dict]:
    """The overall columns of the notebook's summary table, best experiment first."""
    import pandas as pd

    table = pd.read_csv(summary)
    columns = ["experiment", "mean", "seed std", "median", "p90", "<5m %", "<10m %", "<20m %"]
    rows = table[columns].sort_values("mean").round(2)
    return json.loads(rows.to_json(orient="records"))


def run_once(nb, on_cell) -> None:
    from nbclient import NotebookClient

    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK.parent)}},
                            on_cell_start=lambda cell, cell_index, **_: on_cell(cell_index))
    client.execute()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("GPS_LOCAL", Path.home() / "GPS_local")),
                    help="folder that holds GPS_DATA; results go to GPS_runs inside it")
    ap.add_argument("--attempts", type=int, default=3, help="how many times to start before giving up")
    args = ap.parse_args(argv)

    import nbformat

    data = args.data.resolve()
    if not (data / "GPS_DATA").is_dir():
        ap.error(f"no GPS_DATA folder in {data}")
    os.environ["GPS_LOCAL"] = str(data)  # read by the notebook
    # Use this Python for the notebook, whatever other Jupyter kernels are installed.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

    out = data / "GPS_runs"
    folder = out / "reports" / time.strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    history = out / "history.jsonl"
    history_start = history.stat().st_size if history.exists() else 0
    started = time.time()
    report = {"state": "running", "started": now(), "python": sys.version.split()[0], "attempts": []}

    def save_history() -> None:
        if history.exists():
            with open(history, "rb") as f:
                f.seek(history_start)
                (folder / "history.jsonl").write_bytes(f.read())

    print("Report folder:", folder, flush=True)
    for number in range(1, args.attempts + 1):
        attempt = {"number": number, "started": now(), "cell": None, "error": None}
        report["attempts"].append(attempt)
        save_json(folder / "report.json", report)

        def on_cell(index: int) -> None:
            attempt["cell"] = index
            report["minutes"] = round((time.time() - started) / 60, 1)
            save_json(folder / "report.json", report)
            save_history()

        nb = nbformat.read(NOTEBOOK, 4)
        try:
            run_once(nb, on_cell)
            report["state"] = "finished"
        except KeyboardInterrupt:
            report["state"], attempt["error"] = "stopped by the user", "KeyboardInterrupt"
        except Exception as exc:  # an error in a cell, or the kernel died
            report["state"], attempt["error"] = "failed", f"{type(exc).__name__}: {exc}"[-4000:]
        attempt["ended"] = now()
        nbformat.write(nb, folder / "executed.ipynb")
        save_history()
        save_json(folder / "report.json", report)
        print(f"{now()}  attempt {number}: {report['state']}", flush=True)
        if report["state"] != "failed":
            break
        print(attempt["error"][-1500:], flush=True)
        if "AssertionError" in attempt["error"]:
            break  # a setup problem, such as missing photos: starting again won't help
        time.sleep(5)

    report["ended"], report["minutes"] = now(), round((time.time() - started) / 60, 1)
    if report["state"] == "finished":
        shutil.copy(out / "split.csv", folder / "split.csv")
        new = [p for p in out.glob("summary_*.csv") if p.stat().st_mtime >= started]
        if new:  # with ONLY_MODEL = True nothing is measured, and an older table is not the result of this run
            summary = max(new, key=lambda p: p.stat().st_mtime)
            settings = summary.stem.split("_")[-1]
            report["settings"], report["results"] = settings, results_table(summary)
            shutil.copy(summary, folder / "summary.csv")
            shutil.copy(out / f"learning_curves_{settings}.png", folder / "learning_curves.png")
    else:
        (out / "status.txt").write_text(f"{now()}  {report['state'].upper()}: see {folder}\n", encoding="utf-8")
    save_json(folder / "report.json", report)
    try:
        from nbconvert import HTMLExporter

        html, _ = HTMLExporter().from_filename(str(folder / "executed.ipynb"))
        (folder / "executed.html").write_text(html, encoding="utf-8")
    except Exception as exc:  # the report is complete without it
        print("Could not write executed.html:", exc)
    return 0 if report["state"] == "finished" else 1


if __name__ == "__main__":
    sys.exit(main())
