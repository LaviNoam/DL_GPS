# DL_GPS: notes for Claude

This team project for the BGU "Introduction to Deep Learning" course predicts a photo's campus GPS position (lat, lon) from a single image. Three teammates work on it, each with their own Claude. Follow these rules so everyone's work fits together. The README describes the approach, data and layout.

## Git workflow
- `main` must always work: tests pass, and the Colab notebooks run from it.
- Don't commit straight to `main`. Before changing anything, run `git pull` on `main`, then create a branch named `<name>/<topic>` (e.g. `dana/knn-baseline`).
- Commit in small steps with clear messages. Push the branch and open a pull request into `main`. Merge only after a teammate or the PR's author has looked at it.
- Before pushing, run `python -m pytest -q`; all tests must pass. Add a test when you add logic.
- Never force-push to `main` and never rewrite history that has been pushed.
- If `git pull` or a merge conflicts, stop and show the conflict to the person instead of choosing a side.

## Never commit
- Photos (`*.jpg`, `*.heic`, `*.png`, ...), datasets, model weights (`*.pt`, `*.pth`, `*.ckpt`), `.npy`/`.npz` feature caches or anything under `data/`, `dataset/`, `outputs/`, `runs/`, `checkpoints/`. `.gitignore` covers these; don't override it with `git add -f`.
- Course PDFs or `Course Materials/`.
- Tokens, passwords or API keys.
Our raw photos must not be shared with other teams.

## Data on Google Drive
- Everything lives in the shared Drive folder `GPS_Project/`: `GPS_DATA/` (raw photos, with `blur_review/` inside), `GPS_qc/` (reports) and `GPS_dataset/` (the built dataset).
- Each teammate reaches it at a different path, so notebooks and scripts must never hard-code `/content/drive/MyDrive/...`. Use `geoloc.drive.find_project_dir()` and `project_paths()`.
- Never delete photos. Scripts only *move* them (into `blur_review/` or a quarantine folder) so they can be restored.

## Code conventions
- Train and compute in local east/north metres (`geoloc/geo.py`). Convert to lat/lon only at the API boundary. Report error with `haversine_m`.
- The graded API is `predict.py:predict_gps(image)`: RGB uint8 `(H, W, 3)` in, float32 `[lat, lon]` of shape `(2,)` out. Don't change its signature.
- Training runs on Colab and must survive disconnects: checkpoint to Drive and support resuming.
- Accepted photos are 4:3 only (rule from the project brief).

## Course rule
The course forbids using AI to write long report text. Help with code, experiments, figures and checking. Don't draft report or presentation prose.
