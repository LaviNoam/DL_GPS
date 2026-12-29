# Model report: from the first experiments to now

One technical log for all the model work so far: the data split, every experiment, what changed in the code, and what we tried and left out. Errors are distances in metres on 462 validation photos. The locked test set has not been used. Last updated 29 December 2026.

![Mean error of every experiment](mean_error.png)

## Before and after

| | Best first experiment (`4_dino_mlp`) | Best now (`10_dinov3_combined`) |
|---|---:|---:|
| Mean error | 21.6 m | **18.1 m** |
| Median error | 19.0 m | **15.9 m** |
| 90th percentile | 37.8 m | **31.6 m** |
| Within 10 m | 21% | **26%** |
| Within 20 m | 54% | **65%** |

The mean error fell by 3.5 m, 95% range 1.9 to 5.2 (bootstrap over whole blocks). It fell in all four folds, and in every area, time of day and phone:

![Mean error by time of day, area and phone, before and after](error_by_group.png)

## Data split

All experiments use the same split (`split.csv`), so they can be compared directly.

| Part | Photos | Share | Day | Night | Galaxy S24 Ultra | iPhone 16 | iPhone 18 Pro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always in training | 949 | 57% | 684 | 265 | 455 | 296 | 198 |
| Validation, 4 folds | 462 | 28% | 254 | 208 | 229 | 126 | 107 |
| Test, locked | 257 | 15% | 169 | 88 | 124 | 75 | 58 |
| **All** | **1,668** | | **1,107** | **561** | **808** | **497** | **363** |

- Campus is divided into 15 × 15 m squares. Photos of a square from one visit (one date, day or night) always stay in the same part.
- The four validation folds take turns. While one is measured, the other three join the training photos.
- Same-visit photos within 5 m of a measured photo leave training, because they are almost the same picture.

## The work, step by step

| Step | What was added | Best mean error | Commits |
|---|---|---:|---|
| 1 | Training notebook for Colab: the split and experiments 1–7 | 21.6 m | `913356f` |
| 2 | The same notebook for a local NVIDIA GPU | 21.6 m | `623a94e` |
| 3 | DINOv3 with changed copies of the photos, unattended training, private HTML report | 19.2 m, with crops | `6f10840` |
| 4 | `results/` folder and `collect_results.py` | | `4500584`, `3d9d5d8` |
| 5 | Crops removed, old GPS positions skipped, heat-map model added, tests for both notebooks | **18.1 m** | `ba23633`, `6b8bb4c` |

The team's earlier run (`174a7a1c`) and the local run (`a3242f04`) agree on experiments 1–7 to within 0.05 m.

## All experiments

| Experiment | How it predicts the position | Mean error |
|---|---|---:|
| `1_mean` | Always the average training position | 46.9 m |
| `2_resnet_mlp` | ResNet-50 features and a small network | 25.9 m |
| `3_retrieval` | Average position of the five most similar photos (DINOv2) | 23.9 m |
| `4_dino_mlp` | DINOv2-Base features and a small network | 21.6 m |
| `5_retrieval_residual` | Experiment 3 with a learned correction | 26.2 m |
| `6_anchors` | Choice between 40 anchor points, with an offset | 24.7 m |
| `7_anchors_spatial` | Experiment 6 with a distance loss | 23.8 m |
| `8_dinov3` | DINOv3-Large features and recoloured training copies | 19.6 m |
| `9_dinov3_fresh_gps` | Experiment 8 without old GPS positions in training | 18.9 m |
| `10_dinov3_combined` | Average of experiment 9 and a heat-map network | **18.1 m** |

The other measures of every experiment are in `validation_summary.csv`.

## What made the difference

Each row adds one change to the row above it.

| Experiment | Change | Mean error |
|---|---|---:|
| `4_dino_mlp` | Starting point: DINOv2-Base features and a small network | 21.6 m |
| `8_dinov3` | DINOv3-Large features, four recoloured copies of every training photo, dropout on the input | 19.6 m |
| `9_dinov3_fresh_gps` | Photos with an old GPS position are left out of training | 18.9 m |
| `10_dinov3_combined` | Averaged with a second network that scores a 12 m campus grid (heat map) | **18.1 m** |

The last two steps are each close to the noise level on their own (−0.7 m, range −1.7 to +0.3, and −0.8 m, range −1.8 to 0.0). Together with the first step the gain is clear.

**No crops.** An earlier version of experiment 8 also trained on random crops (19.2 m). A crop looks like digital zoom, which the photo rules don't allow, so it was removed. The copies now change only colour and light.

## Old GPS positions

While its owner walks, a phone can keep writing its previous position into new photos. In 507 of our 1,668 photos the phone had repeated the same position for more than 5 seconds. 495 of them are from the Galaxy S24 Ultra, out of its 808 photos.

Photos of the same view, taken on the same visit by two phones, show the effect (pairs with at least 60 matching keypoints):

| Phones | Median distance between their GPS positions | 90th percentile |
|---|---:|---:|
| iPhone 16 and iPhone 18 Pro | 5 m | 9 m |
| Galaxy S24 Ultra and an iPhone | 8–10 m | 36–38 m |

These photos are skipped in training only (`MAX_GPS_AGE_S = 5`). Nothing is deleted, and validation and test keep all of theirs, so the comparison with the older experiments is fair. On validation photos with a recent position, the error is about 1 m lower than on all of them.

**To decide before the final test:** 67 of the 257 test photos also have an old position. The team should agree whether to report them separately before anyone runs step 7.

## Tried and left out

Measured on the same validation photos with a faster version of the training loop, so the numbers can differ from the tables above by about 0.1 m.

| Idea | Result | Compared with |
|---|---:|---:|
| Loss that punishes large distances more: distance² | 19.2 m | 18.8 m |
| The same, distance³ | 19.5 m | 18.8 m |
| Plain distance loss | 18.9 m | 18.8 m |
| Dropping the 10% least sharp photos | 19.2 m | 18.8 m |
| Dropping photos with a reported GPS error above 15 m | 19.4 m | 18.8 m |
| Dropping labels that disagree with similar photos | 18.8–18.9 m | 18.8 m |
| Photos at higher resolution (480 × 640) | 18.1 m | 18.1 m |
| Larger network (DINOv3-Huge+) | 18.0 m | 18.1 m |
| Correcting old GPS positions instead of skipping them | 18.8 m | 18.8 m |

- **Stronger losses** also made the largest 5% of the errors slightly larger. A likely reason is that some training labels are wrong, and these losses follow them more closely.
- **Correcting positions** first looked better (18.3 m). The gain disappeared once corrected photos within 5 m of a validation photo were removed, so it came from near-duplicates.

## Limits

- The methods were chosen on the same validation photos that they are scored on, so 18.1 m may be slightly optimistic.
- The error depends on having training photos nearby. When same-visit training photos within 10 m of a validation photo were removed, instead of 5 m, the error of experiment 9 rose from 18.8 to 21.1 m.
- The local notebook was run in full on real photos (NVIDIA RTX 4070 Laptop, 23 minutes). The Colab notebook has the same training code, but the new experiments were tested there only with made-up data on a CPU.

## Reproduce

```bash
python scripts/run_training.py --data ~/GPS_local       # trains everything
python scripts/make_report.py --data ~/GPS_local        # private HTML report with maps and photos
python scripts/collect_results.py --runs ~/GPS_local/GPS_runs   # updates this folder and the README table
python scripts/plot_results.py                          # redraws the two figures in this report
```
