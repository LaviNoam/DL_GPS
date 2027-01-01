# results/

Small result files from the training notebook, copied here from `GPS_Project/GPS_runs/` on Drive by `scripts/collect_results.py`. Don't edit them by hand, except `REPORT.md` and `blur_decisions.csv`.

| File | What it is |
|---|---|
| `split.csv` | Every photo's role: `TEST`, `fold1`–`fold4` (validation) or `TRAIN`, plus its block, visit, phone and time. This is the exact split behind the numbers. `aside` = True marks photos set aside as blurry: they are never measured, and only experiments 13 and 15 train on them. |
| `blur_decisions.csv` | Photos that were checked by eye: `blurry` (left out), `light` (slightly blurry, usable) or `fine`. Edited by hand; it overrides the blur score. |
| `validation_summary.csv` | Validation error per experiment (mean, median, 90th percentile, % within 5/10/20 m, seed std), and the mean error by day/night, area and phone. `settings` is the run it comes from: experiments 1 to 14 were not repeated with the new photos of 30 December. |
| `final_test.json` | The one-time final test score of the chosen experiment. Appears only after the notebook's step 7 has been run. |
| `ready_made_model.csv` | An option that was tested on 1 January 2027 and is not in use: our model alone and together with a ready-made model, for every version and visit. `change_low` and `change_high` are the 95% range. See [`ready_made/`](../ready_made/README.md). |
| `ready_made_cost.csv` | The same option: seconds per photo on a graphics card and on a processor only, and the weight of all files. |
| `REPORT.md` | The report on all the model work: split, experiments, changes, and what was tried and left out. Written by hand. |
| `*.png` | Figures for the README and report (maps, error plots), if we add them. |

Photos, features, per-run predictions and model weights stay on Drive and are never committed.
