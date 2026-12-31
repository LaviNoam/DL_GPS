"""Copy a training run's small result files from Drive into the repo, and
update the results table in README.md.

The training notebook saves everything to GPS_Project/GPS_runs/ on Drive.
Only three small files from there belong in git:

    GPS_runs/split.csv           -> results/split.csv
    GPS_runs/summary_<id>.csv    -> results/validation_summary.csv
    GPS_runs/FINAL_TEST.json     -> results/final_test.json  (summary only; once it exists)

Photos, features and per-run files stay on Drive. Nothing on Drive is changed.
Experiments that the run did not train keep their rows in the table, if the
validation photos are the same.

Usage (point --runs at GPS_runs: a Google Drive for desktop path, or a folder
you downloaded those files into):
    python scripts/collect_results.py --runs "G:/My Drive/GPS_Project/GPS_runs"
    python scripts/collect_results.py --runs downloads/ --summary 1a2b3c4d
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"

# summary columns shown in the README, with their headings
COLUMNS = [("mean", "Mean (m)"), ("median", "Median (m)"), ("p90", "90th pct (m)"),
           ("<5m %", "< 5 m"), ("<10m %", "< 10 m"), ("<20m %", "< 20 m"),
           ("seed std", "Seed std (m)")]


def pick_summary(runs: Path, settings_id: str | None) -> Path:
    if settings_id:
        path = runs / f"summary_{settings_id}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        return path
    found = sorted(runs.glob("summary_*.csv"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(f"No summary_*.csv in {runs}: has the notebook finished step 6?")
    return found[-1]  # newest


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validation_photos(split: Path) -> set[tuple[str, str]]:
    """The validation photos in a split.csv, each with its fold."""
    return {(r["name"], r["fold"]) for r in read_rows(split) if r["fold"].startswith("fold") and r.get("aside") != "True"}


def all_experiments(rows: list[dict], sid: str, runs: Path, results: Path) -> list[dict]:
    """The rows of this run, and those of the experiments it did not train from the table that is in the repository.

    Errors on other validation photos can't be compared, so then only the rows of this run are left.
    """
    rows = [{**r, "settings": r.get("settings") or sid} for r in rows]
    new, old = runs / "split.csv", results / "split.csv"
    table = results / "validation_summary.csv"
    if all(p.exists() for p in (new, old, table)) and validation_photos(new) == validation_photos(old):
        trained = {r["experiment"] for r in rows}
        rows += [r for r in read_rows(table) if r["experiment"] not in trained and r.get("settings")]
    return rows


def _fmt(value: str, percent: bool) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "–"
    if x != x:  # NaN, e.g. seed std of a method with one seed
        return "–"
    return f"{x:.0f}%" if percent else f"{x:.1f}"


def results_markdown(summary_rows: list[dict], settings_id: str, split_counts: dict[str, int],
                     final: dict | None) -> str:
    n_val = sum(v for k, v in split_counts.items() if k.startswith("fold"))
    over = f"the {n_val} validation photos" if n_val else "the validation photos"
    best = min(summary_rows, key=lambda r: float(r["mean"]))
    # a "settings" column in the summary: some experiments come from an earlier run (they were not repeated with new photos)
    ids = sorted({r.get("settings") or settings_id for r in summary_rows}, key=lambda s: (s == settings_id, s))
    columns = ([("settings", "Settings")] if len(ids) > 1 else []) + COLUMNS
    lines = [f"Validation results, settings {' and '.join(f'`{s}`' for s in ids)}, collected {date.today():%Y-%m-%d}. "
             f"Errors are averaged over {over} of all folds and every seed.",
             "",
             f"Lowest mean error: **`{best['experiment']}`**, {float(best['mean']):.1f} m.",
             "",
             "| Experiment | " + " | ".join(h for _, h in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for r in sorted(summary_rows, key=lambda r: int(r["experiment"].split("_")[0])):
        cells = [f"`{r.get(c) or settings_id}`" if c == "settings" else _fmt(r.get(c), c.endswith("%")) for c, _ in columns]
        lines.append(f"| `{r['experiment']}` | " + " | ".join(cells) + " |")
    if split_counts:
        lines += ["", "Split: " + ", ".join(f"{k} {v}" for k, v in sorted(split_counts.items()))
                  + " photos (see `results/split.csv`)."]
    if final:
        lines += ["", f"**Final test** (`{final['experiment']}`, {final['photos']} locked test photos, "
                  f"run once): mean {final['mean']:.1f} m, median {final['median']:.1f} m, "
                  f"{final['<10m %']:.0f}% within 10 m."]
    else:
        lines += ["", "Final test: not run yet."]
    return "\n".join(lines)


def update_readme(markdown: str, readme: Path = README) -> None:
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise ValueError(f"README.md has no {START} ... {END} block")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{markdown}\n{END}{tail}", encoding="utf-8")


def collect(runs: Path, settings_id: str | None = None, results: Path = RESULTS,
            readme: Path = README) -> dict:
    results.mkdir(exist_ok=True)
    summary = pick_summary(runs, settings_id)
    sid = summary.stem.removeprefix("summary_")
    rows = all_experiments(read_rows(summary), sid, runs, results)
    columns = dict.fromkeys(["experiment", "settings", *(c for r in rows for c in r)])  # every column once
    with open(results / "validation_summary.csv", "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, columns, lineterminator="\n")
        table.writeheader()
        table.writerows(rows)

    counts: dict[str, int] = {}
    if (runs / "split.csv").exists():
        shutil.copyfile(runs / "split.csv", results / "split.csv")
        for r in read_rows(runs / "split.csv"):
            part = "set aside" if r.get("aside") == "True" else r["fold"]
            counts[part] = counts.get(part, 0) + 1

    final = None
    if (runs / "FINAL_TEST.json").exists():
        final = json.loads((runs / "FINAL_TEST.json").read_text(encoding="utf-8"))["summary"]
        (results / "final_test.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")

    update_readme(results_markdown(rows, sid, counts, final), readme)
    return {"settings": sid, "experiments": len(rows), "split": bool(counts), "final": final is not None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="the GPS_runs folder (or a copy of its files)")
    ap.add_argument("--summary", default=None,
                    help="settings id of the summary to use (default: the newest summary_*.csv)")
    args = ap.parse_args(argv)
    out = collect(args.runs, args.summary)
    print(f"collected settings {out['settings']}: {out['experiments']} experiments, "
          f"split {'copied' if out['split'] else 'missing'}, "
          f"final test {'copied' if out['final'] else 'not run yet'}")
    print("updated results/ and the Results section of README.md. Review, then commit.")


if __name__ == "__main__":
    main()
