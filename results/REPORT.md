# Model report: from the first experiments to now

One technical log for all the model work so far: the data split, every experiment, what changed in the code, and what we tried and left out. Errors are distances in metres on 462 validation photos. The locked test set has not been used. Last updated 29 December 2026.

![Mean error of every experiment](mean_error.png)

## Before and after

| | First version (`4_dino_mlp`) | Lowest validation error (`11_dinov3_wide_map`) | Used by `predict_gps` (`12_dinov3_light_removed`) |
|---|---:|---:|---:|
| Mean error | 21.6 m | **17.3 m** | 17.7 m |
| Median error | 19.0 m | 15.0 m | **14.8 m** |
| 90th percentile | 37.8 m | **31.2 m** | 32.3 m |
| Within 10 m | 21% | **28%** | 27% |
| Within 20 m | 54% | **66%** | 65% |
| Mean error on a visit left out of training | not measured | 41.0 m | **32.8 m** |

The first five rows use the validation photos, which come from walks the model partly knows. The last row is closer to a photo taken on a new day: see [A visit the model has never seen](#a-visit-the-model-has-never-seen). That row is why `predict_gps` uses experiment 12, although experiment 11 is 0.3 m better on validation.

**Experiment 11 against the first version.** The mean error fell by 4.2 m, 95% range 2.4 to 6.1 (bootstrap over whole blocks). It fell in all four folds, and in every area, time of day and phone:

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
| 5 | Crops removed, old GPS positions skipped, heat-map model added, tests for both notebooks | 18.1 m | `ba23633`, `6b8bb4c` |
| 6 | Heat map with smaller cells and a much wider target, used alone | **17.3 m** | `32941d9` |
| 7 | `predict_gps` connected to a trained model | | `f193442` |
| 8 | Test on visits left out of training, and removal of the day-night direction | 17.7 m; new visit 41.0 → **32.8 m** | `7fa8017` |

The team's earlier run (`174a7a1c`) and the local run (`c2a5dd6d`) agree on experiments 1–7 to within 0.05 m.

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
| `10_dinov3_combined` | Average of experiment 9 and a heat-map network | 18.1 m |
| `11_dinov3_wide_map` | Heat-map network alone, with 6 m cells and a 30 m wide target | **17.3 m** |
| `12_dinov3_light_removed` | Experiment 11 without the day-night direction in the features | 17.7 m |

The other measures of every experiment are in `validation_summary.csv`.

## What made the difference

Each row adds one change to the row above it.

| Experiment | Change | Mean error |
|---|---|---:|
| `4_dino_mlp` | Starting point: DINOv2-Base features and a small network | 21.6 m |
| `8_dinov3` | DINOv3-Large features, four recoloured copies of every training photo, dropout on the input | 19.6 m |
| `9_dinov3_fresh_gps` | Photos with an old GPS position are left out of training | 18.9 m |
| `10_dinov3_combined` | Averaged with a second network that scores a 12 m campus grid (heat map) | 18.1 m |
| `11_dinov3_wide_map` | Heat map alone: 6 m grid, and a 30 m wide target spot instead of 10 m | **17.3 m** |

Experiments 9, 10 and 11 are each close to the noise level on their own: −0.7 m (range −1.7 to +0.3), −0.8 m (range −1.8 to 0.0) and −0.7 m (range −1.5 to +0.1). Together with the first step the gain is clear. Experiment 11 is lower than experiment 10 in three of the four folds, by day and by night, and on every phone, but not in the far east of campus (26.4 m, before 25.5 m). It also needs one network instead of two.

**Why a wide target.** The heat-map network gives every cell of the campus grid a score. With a 10 m target, a cell 20 m from the true position counted as almost completely wrong. With a 30 m target, nearby cells also get credit. The width is not a lucky value: every width from 20 to 40 m gave about the same gain. The cell size matters much less.

| Mean error of the heat map alone, by target width | 10 m | 15 m | 20 m | 30 m | 40 m | 80 m |
|---|---:|---:|---:|---:|---:|---:|
| 12 m cells | 19.2 m | 18.3 m | 17.8 m | 17.5 m | 17.3 m | 17.8 m |
| 6 m cells | 19.0 m | 17.9 m | 17.6 m | 17.4 m | 17.3 m | 17.7 m |

This table comes from the faster training loop described under *Tried and left out*.

**No crops.** An earlier version of experiment 8 also trained on random crops (19.2 m). A crop looks like digital zoom, which the photo rules don't allow, so it was removed. The copies now change only colour and light.

## A visit the model has never seen

Most validation photos have training photos from the same walk: for 355 of the 462, one was taken within 30 seconds. That is not a leak, because the squares are separate, but the light and the day are the same. To imitate a new day, we left a whole visit (one date, day or night) out of training and measured the error on all its photos outside the test set. Each visit took a turn.

| Visit left out | Photos | Experiment 11 | Experiment 12 | Change (95% range) |
|---|---:|---:|---:|---:|
| 15 December, day | 909 | 38.5 m | 34.0 m | −4.4 m (−7.6 to −1.3) |
| 16 December, day | 29 | 50.7 m | 45.0 m | −5.8 m (−7.0 to −3.8) |
| 16 December, night | 59 | 55.1 m | 51.1 m | −4.0 m (−6.7 to −1.6) |
| 22 December, night | 414 | 44.0 m | 26.7 m | −17.3 m (−22.3 to −11.9) |
| **All** | **1,411** | **41.0 m** | **32.8 m** | **−8.2 m (−11.2 to −5.3)** |

**What experiment 12 does.** DINOv3 features describe the place and also the light. From the training photos we take the direction between the average day photo and the average night photo, and remove that direction from every photo. A new photo needs no day or night label.

**Does it hold on other photos?** We chose this version among five on the 462 validation photos, where the error on an unseen visit fell from 35.8 to 23.2 m. On the other 949 photos, which played no part in the choice, it fell from 43.6 to 37.5 m (−6.0 m, range −9.8 to −2.4). So the gain is real, but smaller than it first looked.

**Where it helps.** It connects day and night photos of the same place, so it needs both:

| Nearest training photo from another visit | Photos | Experiment 11 | Experiment 12 |
|---|---:|---:|---:|
| Within 10 m | 1,023 | 39.3 m | 28.3 m |
| Farther away | 388 | 45.7 m | 44.7 m |

In the far east it did not help (52.7 and 53.7 m, on the 949 photos). Photographing the same places again, on other days and at other hours, should help most.

**The cost.** On the usual validation photos the error is 0.3 m higher (range −0.2 to +1.0), mostly at night (19.9 to 20.6 m).

Other versions, measured with the faster training loop on the 462 validation photos:

| Version | Usual validation | Visit left out |
|---|---:|---:|
| Nothing removed (experiment 11) | 17.3 m | 36.5 m |
| Separate averages for day and night, recognised from the photo | 17.5 m | 26.9 m |
| The same, recognised from brightness only | 17.5 m | 24.4 m |
| **Day-night direction removed (experiment 12)** | 17.4 m | 23.4 m |
| The same, and also the directions of our colour and light copies | 17.3 m | 23.5 m |
| Experiment 12 averaged with the five most similar photos | 18.3 m | 21.8 m |

## What more photos would give

Experiment 12 trained on part of the night photos, with all day photos kept. The night photos are counted after leaving out old GPS positions. Faster training loop, usual validation photos:

| Night photos in training | Night error | Day error |
|---:|---:|---:|
| 0 | 22.6 m | 18.8 m |
| 56 | 22.7 m | 17.6 m |
| 107 | 21.1 m | 16.4 m |
| 161 | 20.7 m | 15.4 m |
| 213 (all we have) | 20.3 m | 14.9 m |

More night photos from the same walks help slowly. New places should help more: of the 81 squares of 15 × 15 m with photos, 29 have day photos and no night photo, and 11 squares in the far east have none at night.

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
| Averaging the wide heat map with the network of experiment 9 | 17.7 m | 17.4 m |
| The same, with a weight that depends on how sure each model is | 17.4 m | 17.4 m |
| Balanced sampling: photos from crowded areas and times are drawn less often | 17.2–17.3 m | 17.3 m |
| Attention pooling: learning which parts of the photo matter, instead of averaging them | 17.4–17.5 m | 17.2 m |
| Re-ranking similar photos by matching DINOv3 patches between them | 17.4–17.5 m | 17.4 m |

- **Stronger losses** also made the largest 5% of the errors slightly larger. A likely reason is that some training labels are wrong, and these losses follow them more closely.
- **Attention pooling** did learn to focus (on about 80 to 125 of the 192 patches), but it did not generalise better with about 900 training photos.
- **Re-ranking** used DINOv3 features. A network made for matching photos was not tried.
- **Correcting positions** first looked better (18.3 m). The gain disappeared once corrected photos within 5 m of a validation photo were removed, so it came from near-duplicates.

## Limits

- The methods were chosen on the same validation photos that they are scored on, so 17.3 m may be slightly optimistic. It also describes known conditions only: on a new day, expect an error closer to 33 m until we have photos from more days. The test set is split in the same way, so it will be optimistic too.
- We have only two large visits, one by day and one in the evening. Leaving one out is mostly a test of day against night, so a new day in similar light may be easier.
- The gain of experiment 11 was repeated with other random seeds, but on the same photos.
- The far east of campus is still the weakest area.
- The error depends on having training photos nearby. When same-visit training photos within 10 m of a validation photo were removed, instead of 5 m, the error of experiment 9 rose from 18.8 to 21.1 m.
- The local notebook was run in full on real photos (NVIDIA RTX 4070 Laptop, about 12 minutes). The Colab notebook has the same training code, but the new experiments were tested there only with made-up data on a CPU.

## Reproduce

```bash
python scripts/run_training.py --data ~/GPS_local       # trains everything
python scripts/make_report.py --data ~/GPS_local        # private HTML report with maps and photos
python scripts/collect_results.py --runs ~/GPS_local/GPS_runs   # updates this folder and the README table
python scripts/plot_results.py                          # redraws the two figures in this report
```
