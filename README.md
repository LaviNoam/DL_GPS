# Campus Image-to-GPS

Predict where on campus a photo was taken, as GPS latitude and longitude, from that single photo.
Final project for *Introduction to Deep Learning* (BGU).

> **Status:** work in progress. The data pipeline, the training notebooks and `predict_gps` work. The model will be trained again when we have more photos, and the final test has not been run yet. The sections below say which parts are done (✅), planned (🚧), or tested and left out (❌).

## Approach

| Component | What it does | Status |
|---|---|---|
| Data pipeline | Converts HEIC photos to JPEG, fixes orientation, reads GPS/heading/accuracy from EXIF, and writes `gt.csv` | ✅ |
| Local metric coordinates | Trains in east/north metres around a fixed campus origin and converts back to lat/lon at the output | ✅ |
| Retrieval baseline | DINOv2 embeddings, then nearest training images, then a kernel-weighted average of their GPS positions, then a residual correction head | ✅ experiments 3 and 5 |
| Image ↔ GPS contrastive model (main method) | An image encoder and a location encoder trained to agree. Prediction scores a 1 m grid over the area, which also gives a probability heatmap | ❌ tested: 21 to 24 m, against 17.5 m for experiment 12 |
| Heat-map model (used by `predict_gps`) | Scores every 6 m cell of campus from DINOv3 features. The last blocks of DINOv3 are trained on our photos, and the most similar training photos have a say | ✅ experiment 15, 12.0 m |
| Geometric re-ranking | Re-ranks the retrieved images by keypoint matches that agree geometrically (SuperPoint + LightGlue) | 🚧 no clear gain with SIFT or DINOv3 matches; SuperPoint + LightGlue not tried yet |
| Ready-made multi-view model (Depth Anything 3) | Sees the new photo together with the 9 most similar training photos, says where every camera stood, and has a say in the heat map | 🚧 tested option, not in use: 9.4 m instead of 12.0 m on validation, see [`ready_made/`](ready_made/README.md) |
| Attention pooling | Learned attention over patch tokens, so the model weights buildings over people and cars | ❌ tested: no gain |
| Night robustness | Real night photos plus synthetic low-light augmentation | ✅ experiments 8 to 15 |
| Multi-crop voting | Predicts from overlapping crops and combines them with a robust median, for robustness to occlusion | ❌ not used: we don't crop or zoom |
| Active data collection | Uses the model's uncertainty map to decide where to photograph next | 🚧 |
| Navigation demo | Shows the predicted spot, an uncertainty ellipse and a walking route to a chosen building | 🚧 |

Each component is evaluated with an ablation (the model with vs without it).

## Repository layout

```
geoloc/
  geo.py            lat/lon <-> local east/north metres, haversine distance
  exif.py           read photos (JPEG/HEIC) and their EXIF metadata
  quality.py        sharpness (blur) and brightness measures
  drive.py          find the shared GPS_Project folder on a mounted Drive
  model.py          the trained model behind predict_gps
  gps_fix.py        corrected GPS positions of training photos (experiment 15)
  same_data.py      is the data here the data that the model in use was trained on?
scripts/
  quality_check.py  screen raw photos: missing GPS, blur, aspect, zoom
  build_dataset.py  raw photos -> dataset_root/{images, gt.csv, meta.csv}
  collect_results.py  copy a run's results from Drive into results/, update README
  plot_results.py   draw the figures of results/REPORT.md from the validation summary
  run_training.py   run the local training notebook unattended and record the run
  make_report.py    one HTML page with the accuracy, data split and maps (private: contains photos)
notebooks/
  quality_check.ipynb    run the quality check on the Drive folder
  train_gps_colab.ipynb  split, train and compare the models (Google Colab)
  train_gps_local.ipynb  the same training on your own computer with an NVIDIA GPU
ready_made/         tested option: our model together with a ready-made model. Not used by predict_gps, see its README.md
results/            REPORT.md (all the experiments), results table, figures, split.csv, blur decisions
checkpoints/        put gps_model.pt here (not in git, see Inference)
predict.py          predict_gps(image) — the graded evaluation API
tests/              unit tests
```

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/RennenGal/DL_GPS.git
cd DL_GPS
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS/Colab: source .venv/bin/activate
pip install -r requirements.txt
```

On Colab, skip the venv and just run `pip install -r requirements.txt`.

### Working on the code (teammates)
One-time setup on each computer:
1. **Get push access.** Anyone can clone the repository, but pushing needs collaborator access. Accept the invitation GitHub sends you by email (or open github.com/RennenGal/DL_GPS/invitations).
2. **Install** [Git](https://git-scm.com/downloads), Python 3.10+ and [Claude Code](https://claude.com/claude-code).
3. **Sign in to GitHub from Git.** On Windows, Git includes Git Credential Manager: the first `git clone` or `git push` opens a browser window to sign in. On macOS or Linux, install the [GitHub CLI](https://cli.github.com) and run `gh auth login`; it also lets Claude open pull requests.
4. **Clone** the repository and set it up as in [Setup](#setup).

Claude Code reads [`CLAUDE.md`](CLAUDE.md) automatically. It holds the team rules: work on a branch named `<name>/<topic>`, run the tests, push and open a pull request into `main`, and never commit photos, data, weights or course PDFs. A typical request to Claude: *"pull main, make a branch for the kNN baseline, …, then commit, push and open a PR"*.

## Data

### Collecting photos
These rules come from the project brief:
- 4:3 aspect ratio. No zoom, and no portrait/night/panorama or other special camera modes.
- Location services on, so the GPS position is saved in the photo.
- Taken from chest–head height. No photos of the sky, rooftops, ground, or blank walls.
- Inside the predefined area only. Cover daytime and nighttime (08:00–20:00).
- Our raw photos are not shared with other teams.

The raw photos are in our shared Google Drive folder `GPS_Project/GPS_DATA` (see [Drive layout](#drive-layout)).

### Quality check
Before building the dataset, screen the raw photos:

```bash
python scripts/quality_check.py --raw /path/to/GPS_DATA --report data/qc
```

The script **rejects** photos with no GPS in their EXIF, photos that are blurry, photos that aren't 4:3 (the brief makes them invalid), and files it can't read. It **warns** about photos that used digital zoom or have a reported GPS error above 15 m.

Blur score: a sharp edge changes from dark to light within a few pixels, and blur spreads the same change over many. The script measures how steep the edges are, on a 640 px copy, which is close to the size the model sees.
- It checks eight directions and keeps the worst one, because camera shake smears a photo in one direction only.
- Light smoothing first removes the grain of night photos. The first version of this check mistook grain for sharp detail and let smeared night photos through.
- Each edge is compared with the contrast around it, so dark photos and plain walls aren't mistaken for blur.

Scores below 1.0 count as blurry. We set the cut-off by eye on our own photos. Of the 160 photos we judged clearly smeared, the score finds 151 (the first version found 132). It also flags 59 of the 1,786 good ones (the first version flagged 161), so a person should still look at the flagged photos. These counts come from the same photos that we used to set the cut-off, so expect slightly worse on new ones.

**Decisions by eye.** [`results/blur_decisions.csv`](results/blur_decisions.csv) lists the photos a person has already checked: `blurry` (left out), `light` (slightly blurry, usable) or `fine`. A decision always overrides the score, in the quality check, in `build_dataset.py` and in both training notebooks. To change one, edit the file.

It writes:
- `data/qc/qc_report.csv`: every photo's scores, flags and verdict.
- `data/qc/review.html`: thumbnails sorted from blurriest to sharpest. Open it to check that the blur threshold (default 1.0) sits between the blurry and the sharp photos, and rerun with `--blur-threshold N` if it doesn't.

To run the check directly on the Drive folder, open [`notebooks/quality_check.ipynb`](https://colab.research.google.com/github/RennenGal/DL_GPS/blob/main/notebooks/quality_check.ipynb) in Colab and choose Runtime → Run all.

Nothing is ever deleted. Photos are only moved, keeping their sub-folders, and never onto an existing file:
- `--blur-review` moves blurry photos into `GPS_DATA/blur_review/` for a person to check. Move any photo you want to keep back out. Photos still in `blur_review/` are skipped by later checks and left out of the dataset. The training notebooks never measure an error on them; only experiments 13 and 15 train on them.
- `--quarantine /path/to/GPS_DATA_rejected` moves every other rejected photo (no GPS, not 4:3, unreadable) out of the folder.

### Building the dataset
```bash
python scripts/build_dataset.py --raw /path/to/GPS_DATA --out data/dataset
```

This produces the required course format plus extra metadata files:

```
data/dataset/
├── images/       upright RGB JPEGs, long side ≤ 1600 px (--max-side 0 keeps full size)
├── gt.csv        image_name, Latitude, Longitude
├── meta.csv      east/north metres, GPS accuracy, compass heading, time, phone model, ...
└── skipped.csv   photos left out (no GPS fix, not 4:3, blurry, unreadable) and why
```

On Colab, mount Drive first. `find_project_dir()` locates the shared `GPS_Project` folder wherever it sits in your Drive (your My Drive, a shortcut to it, or a Shared drive), so the same code works for every teammate:

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/RennenGal/DL_GPS.git && cd DL_GPS && pip install -r requirements.txt
import sys; sys.path.insert(0, "DL_GPS")
from geoloc.drive import find_project_dir, project_paths
p = project_paths(find_project_dir())
!cd DL_GPS && python scripts/build_dataset.py --raw "{p['raw']}" --out "{p['dataset']}"
```

### Drive layout
Everything on Drive lives in one shared folder. If it was shared with you, add a shortcut to it (Google Drive → right-click → Organize → Add shortcut → My Drive) so Colab can see it.

```
GPS_Project/
├── GPS_DATA/       raw phone photos (blur_review/ inside holds photos set aside as blurry)
├── GPS_qc/         quality-check reports
├── GPS_dataset/    the built dataset (images/ + gt.csv)
└── GPS_runs/       everything the training notebook saves
    ├── photos/          small copies of the photos, in groups of 64
    ├── features/        saved DINOv2 and ResNet features
    ├── split.csv        which photos are in training, validation and test
    ├── results/         one file per finished run (predictions and errors)
    ├── models/          the trained network of every run
    ├── gps_model.pt     the model that predict_gps uses (copy it to checkpoints/)
    ├── summary_*.csv    comparison tables
    └── FINAL_TEST.json  final test score (written once)
```

Don't delete or rename anything in `GPS_runs/` while experiments are running: the notebook uses these files to continue after Colab disconnects.

### About the coordinates
**Latitude** is the angle north (+) or south (−) of the equator. **Longitude** is the angle east (+) or west (−) of the Greenwich meridian. Our campus is at roughly 31.26° N, 34.80° E.

Near that latitude, 0.00001° of latitude is about 1.11 m and 0.00001° of longitude is about 0.95 m. That difference is why we train in metres rather than in raw degrees. `geoloc/geo.py` handles the conversion on a local tangent plane, which is accurate to under a centimetre across the campus.

## Inference

`predict_gps` needs one file that is not in git: `gps_model.pt` (about 470 MB). Step 8 of the training notebook saves it in `GPS_runs/`. Copy it to `checkpoints/gps_model.pt` in this folder, or set the environment variable `GPS_MODEL` to its path. The DINOv3 weights (about 1.2 GB) are downloaded from Hugging Face on the first call, so that call needs internet.

```python
import numpy as np
from PIL import Image, ImageOps
from predict import predict_gps

photo = ImageOps.exif_transpose(Image.open("photo.jpg"))   # turns phone photos upright
image = np.array(photo.convert("RGB"))                     # (H, W, 3) uint8 RGB
lat, lon = predict_gps(image)                              # np.float32 array of shape (2,)
```

It uses experiment 15: the average heat map of two networks (one per random seed), multiplied by a map of where the most similar training photos were taken. Places with few training photos get about the same say as places with many, and how similar two photos are is judged by features that change little with light and phone. It was trained on the photos outside the test set, without those with a wrong GPS position that could not be corrected. The file holds the features and positions of those photos, but no images and no photo names. A photo takes about 0.1 s on an RTX 4070 Laptop GPU and 1.0 s on a CPU, after loading.

**Check.** On the 452 validation photos, each predicted by two networks that had not seen it and combined as in `predict_gps`, the mean error is 11.9 m. The training notebook gives 12.0 m, because it measures each network on its own instead of the average of both. These photos come from walks the model partly knows. When a whole visit was left out of training, the mean error was 15.5 m, so expect more than 11.9 m on a new day. On the photos of 30 December, before anything was trained on them, it was 14.0 m by day (148 photos) and 11.2 m at dusk and night (300). With experiment 14, photos reduced to 384–1600 px gave about the same error, and at 224 px it was 0.9 m higher (98 photos). The photo has to be upright: when the rotation stored in the photo was ignored, the error on 65 turned photos rose from 15.6 to 17.6 m.

🚧 A demo script for running inference on the train, validation and test images is still to come.

## Training and evaluation
There are two versions of the training notebook. The split, models and training settings are the same, so choose by where you want to run:

| | [`train_gps_colab.ipynb`](notebooks/train_gps_colab.ipynb) | [`train_gps_local.ipynb`](notebooks/train_gps_local.ipynb) |
|---|---|---|
| Runs on | Google Colab, T4 GPU | your computer, NVIDIA GPU |
| Photos | read from the shared Drive folder | `GPS_DATA` downloaded to `~/GPS_local/GPS_DATA` |
| Results | shared `GPS_Project/GPS_runs/` | `~/GPS_local/GPS_runs/`, on that computer only |
| Also has | | time left, `status.txt`, learning curves, a report of every run |

Both train experiment 15, the model that `predict_gps` uses. To train and compare all 15 experiments, set `EXPERIMENTS = []` in the first cell. To create only the model, set `ONLY_MODEL = True` there: it takes 2 training runs instead of 22, and the error is not measured. If you change the training code in one, change it in the other too. Small differences between the two are expected, because GPUs round differently.

**To get the model in use again**, `GPS_DATA/` must hold all the photos and `positions_by_hand.csv`. Step 2 compares them with `results/split.csv` and prints either `The same data as the model in use` or what is different. The settings id may still differ, because one photo exists twice, and Colab gives the second one a slightly different name.

### On Google Colab
Open [`notebooks/train_gps_colab.ipynb`](https://colab.research.google.com/github/RennenGal/DL_GPS/blob/main/notebooks/train_gps_colab.ipynb) in Colab, choose a T4 GPU, then Runtime → Run all. It reads the original photos from `GPS_DATA/` directly, never changes them, and saves everything to `GPS_Project/GPS_runs/`. Only one person should run it at a time. Always open it with this link: a copy that was saved in Drive does not get later changes.

Experiment 15 takes 22 training runs: 8 for the validation, 12 with a whole visit left out, and the 2 networks of the final model. On an RTX 4070 Laptop a run takes about 2.5 to 4.5 minutes. In full precision, which a T4 needs, it takes 8 to 16 minutes there, 4 to 5 hours in all, or about half an hour with `ONLY_MODEL = True`. A T4 is slower than that GPU (not measured), so expect more. Every finished run is saved, so the training can be done in parts. Leave `RUN_FINAL_TEST` off: the test set is for one single check at the very end.

### On your own computer
1. Install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/), then `pip install -r requirements.txt jupyterlab ipywidgets`.
2. Download `GPS_DATA` from Drive to `GPS_local/GPS_DATA` in your home folder. Keep it outside the repository: our photos must not be published. Training also needs about 7 GB of free disk space for temporary files.
3. Run `jupyter lab notebooks/train_gps_local.ipynb` and choose Run → Run All Cells. If it stops, do the same again and it continues from the last saved step.

To run without opening Jupyter, use this instead of step 3:

```bash
python scripts/run_training.py --data ~/GPS_local
```

It starts the notebook again after a crash (up to 3 attempts) and writes `GPS_runs/reports/<date_time>/`: `report.json` (state, errors and results table), `history.jsonl` (every step, with GPU memory use), the executed notebook, the summary table and the learning curves. `GPS_runs/status.txt` shows the current step.

### How it works
**Split.** Campus is divided into 15 × 15 m squares. All photos of a square from one visit (one date, day or night) stay on the same side, whichever phone took them, because the team often photographed the same spot together. Same-visit photos within 5 m of a held-out photo are dropped from training. The split is balanced by area, day/night and phone: about 15% of the photos are a locked test set, and four folds take turns as validation data.

**Experiments.** Average position, ResNet-50 + MLP, DINOv2 retrieval, DINOv2 + MLP, retrieval + learned residual, anchor regression, anchor regression + distance loss, DINOv3 + MLP trained with recoloured copies of the photos (colour, light, imitated night; never cropped or zoomed), the same without wrong GPS labels, its average with a heat-map model, a heat-map model alone with a wider target, the same without the day-night direction in the features, the same trained on the blurry photos too, a version that also trains the last blocks of DINOv3 and uses the most similar training photos, and that version with twice as many trained blocks, corrected positions, more photos, and a comparison of photos that ignores light and phone. In all but the last two the backbones are frozen, and features are computed once.

**Old GPS positions.** While walking, a phone sometimes keeps writing its previous position into new photos. Experiments 9 to 14 leave a photo out of training when its phone had repeated the same position for more than 5 seconds. The photos are not deleted, and validation and test keep all of theirs, so the experiments stay comparable.

**Corrected GPS positions.** Experiment 15 brings many of those photos back. It moves Samsung photos with an old position to the straight line between the phone's own positions before and after them, and leaves out photos whose position jumped (`geoloc/gps_fix.py`). A corrected position can still be some metres wrong, so a corrected photo is not used if it could give away a held-out photo of the same visit: in the same square, within 5 m, with the same view, or corrected with the position of that photo. Errors are always measured at the recorded positions. Under a roof every phone can be tens of metres off. Photos that show where they were taken, for example by a building sign, can be placed by hand in `positions_by_hand.csv` (name, lat, lon), next to the photos in `GPS_DATA/`. That file is private, like the photos, and the training works without it.

**Light and phone.** For many places we have photos from several visits or phones. Experiment 15 learns from them in two ways. In training, photos of one place are pulled together. After training, it learns which features differ between photos of one place, and those count less when a new photo is compared with the training photos.

**Places with few photos.** The network has seen some places in many more photos than others, and expects new photos there. Experiment 15 takes part of that advantage out of its heat map (`equal_say` in `geoloc/model.py`).

**Left and right.** The two sides of a courtyard can look like mirror images of each other. So the features of experiment 15 also say what is on the left and what is on the right of a photo. The photo is never cropped.

**Blurry photos.** Photos set aside as blurry are never used for validation or test. Experiment 13 checked whether they help in training, and at first they didn't. With the corrected positions of experiment 15 they do, a little, so it also learns from those whose position is right. The `aside` column of `split.csv` marks them.

**A new day.** The notebook also leaves out one whole visit at a time (one date, day or night) and measures the error on it. This is harder than the usual validation, and closer to a photo taken on a new day.

**An option that is not in use.** We also tested our model together with a ready-made model, Depth Anything 3 ([`ready_made/`](ready_made/README.md)). The last section of both notebooks shows the results. In the Colab notebook `RUN_READY_MADE = True` repeats the test, and on your own computer two commands do. The model in use stays as it is.

**Metrics.** Mean, median and 90th-percentile error in metres, the % of predictions within 5/10/20 m, and the mean error by day/night, area and phone.

🚧 Still to come: interactive maps of true vs predicted points.

**Outputs.** Everything the notebook saves goes to `GPS_Project/GPS_runs/` on Drive:

| In `GPS_runs/` | What it is | In git? |
|---|---|---|
| `photos/*.zip` | small (640 px) copies of the photos | no: photos stay on Drive |
| `features/*.npz` | DINOv2 / ResNet-50 features | no: large, and recomputed if missing |
| `results/*.json` | one file per run (experiment, fold, seed) with every photo's prediction | no |
| `gps_model.pt` | the model for `predict_gps`, without photos or photo names. Since experiment 14 it holds the positions of the training photos | no: model weights stay out of git |
| `unseen_visit_<id>.csv` | the errors on visits left out of training | no |
| `same_view_<id>.csv` | which corrected photos show the same view as a validation or test photo | no |
| `ready_made/` | all steps of the option with a ready-made model, if someone repeats that test | no: model weights and positions of photos |
| `split.csv` | each photo's role: test, fold 1–4 or train | yes, as `results/split.csv` |
| `summary_<id>.csv` | the validation results table | yes, as `results/validation_summary.csv` |
| `FINAL_TEST.json` | the one-time final test score | yes (summary only), as `results/final_test.json` |

After a run, copy the last three into the repo and refresh the [Results](#results) table with one command. Experiments that the run did not train keep their rows, if the validation photos are the same. Point `--runs` at `GPS_runs`: the Google Drive for desktop path, or a folder you downloaded those files into.

```bash
python scripts/collect_results.py --runs "G:/My Drive/GPS_Project/GPS_runs"
```

### If Colab disconnects
Reconnect and choose Run all again. Photos are saved every 64, features every 256, and results after every run, so only the step in progress is repeated.

## Results
The full report, with the split, every experiment and what changed: [`results/REPORT.md`](results/REPORT.md).

Experiments 1 to 14 were trained before the 448 photos of 30 December arrived, experiment 15 with them. The validation photos are the same for all.

<!-- results:start -->
Validation results, settings `6ae32835` and `e7e8b9c7`, collected 2026-12-31. Errors are averaged over the 452 validation photos of all folds and every seed.

Lowest mean error: **`15_dinov3_corrected_gps`**, 12.0 m.

| Experiment | Settings | Mean (m) | Median (m) | 90th pct (m) | < 5 m | < 10 m | < 20 m | Seed std (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_mean` | `6ae32835` | 46.9 | 41.3 | 88.1 | 5% | 6% | 28% | – |
| `2_resnet_mlp` | `6ae32835` | 25.5 | 22.4 | 48.4 | 5% | 16% | 43% | 0.2 |
| `3_retrieval` | `6ae32835` | 23.6 | 19.5 | 44.6 | 3% | 17% | 52% | – |
| `4_dino_mlp` | `6ae32835` | 21.3 | 18.4 | 37.1 | 6% | 21% | 54% | 0.1 |
| `5_retrieval_residual` | `6ae32835` | 25.6 | 22.4 | 48.0 | 4% | 16% | 44% | 0.2 |
| `6_anchors` | `6ae32835` | 24.7 | 20.4 | 45.1 | 3% | 12% | 49% | 0.4 |
| `7_anchors_spatial` | `6ae32835` | 23.3 | 19.8 | 42.0 | 3% | 14% | 51% | 0.2 |
| `8_dinov3` | `6ae32835` | 19.4 | 16.8 | 36.4 | 6% | 22% | 62% | 0.4 |
| `9_dinov3_fresh_gps` | `6ae32835` | 18.7 | 16.2 | 34.0 | 7% | 23% | 65% | 0.1 |
| `10_dinov3_combined` | `6ae32835` | 18.0 | 15.8 | 30.8 | 7% | 26% | 65% | 0.2 |
| `11_dinov3_wide_map` | `6ae32835` | 17.2 | 14.8 | 30.5 | 9% | 29% | 66% | 0.1 |
| `12_dinov3_light_removed` | `6ae32835` | 17.5 | 14.8 | 31.2 | 9% | 27% | 68% | 0.1 |
| `13_dinov3_blurry_too` | `6ae32835` | 17.4 | 14.5 | 31.8 | 8% | 28% | 66% | 0.0 |
| `14_dinov3_tuned` | `6ae32835` | 16.9 | 14.2 | 31.3 | 8% | 33% | 70% | 0.1 |
| `15_dinov3_corrected_gps` | `e7e8b9c7` | 12.0 | 8.6 | 26.1 | 21% | 58% | 85% | 0.0 |

Split: TEST 248, TRAIN 1388, fold1 98, fold2 131, fold3 102, fold4 121, set aside 455 photos (see `results/split.csv`).

Final test: not run yet.
<!-- results:end -->

## Tests
```bash
pytest
```
