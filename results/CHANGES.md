# Model changes, 29 December 2026

A technical log for the team: what changed in the training code, what it did to the error, and what we tried and left out. The numbers are validation errors in metres on the same 462 photos and the same split as before (`split.csv`). The locked test set has not been used.

![Mean error of every experiment](mean_error.png)

## Before and after

| | Best before (`4_dino_mlp`) | Best now (`10_dinov3_combined`) |
|---|---:|---:|
| Mean error | 21.6 m | **18.1 m** |
| Median error | 19.0 m | **15.9 m** |
| 90th percentile | 37.8 m | **31.6 m** |
| Within 10 m | 21% | **26%** |
| Within 20 m | 54% | **65%** |
| Day / night | 19.0 / 24.7 m | **15.8 / 20.9 m** |
| Far east (weakest area) | 33.7 m | **25.5 m** |

The difference is −3.5 m, 95% range −5.2 to −1.9 (bootstrap over whole blocks). It appears in all four folds.

## What changed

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
python scripts/plot_results.py                          # redraws mean_error.png
```
