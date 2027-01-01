# Model report: from the first experiments to now

One technical log for all the model work so far: the data split, every experiment, what changed in the code, and what we tried and left out. Errors are distances in metres on 452 validation photos. The locked test set has not been used. Last updated 1 January 2027.

**Best model so far: experiment 15, `15_dinov3_corrected_gps`.** Mean error 12.0 m on validation and 15.5 m on a visit left out of training. `predict_gps` uses it. It is the network of experiment 14 with twice as many trained blocks, better positions, 448 new photos, features that tell left from right, and a comparison of photos that ignores light and phone: see [Experiment 15](#experiment-15-better-positions-new-photos-and-a-better-comparison).

**Experiments 1 to 14 were not repeated with the new photos.** Their numbers come from the earlier photo list. The validation photos are the same, so all experiments can still be compared.

**Blurry photos were filtered a second time, after the best model had been chosen.** The first check had missed 28 smeared night photos. We removed them and trained every experiment again, so the numbers here differ slightly from earlier versions of this report. The choice of model did not change because of it. See [Second blur check, after the model was chosen](#second-blur-check-after-the-model-was-chosen).

![Mean error of every experiment](mean_error.png)

## Before and after

| | First version (`4_dino_mlp`) | Previous model (`14_dinov3_tuned`) | Used by `predict_gps` (`15_dinov3_corrected_gps`) |
|---|---:|---:|---:|
| Mean error | 21.3 m | 16.9 m | **12.0 m** |
| Median error | 18.4 m | 14.2 m | **8.6 m** |
| 90th percentile | 37.1 m | 31.3 m | **26.1 m** |
| Within 10 m | 21% | 33% | **58%** |
| Within 20 m | 54% | 70% | **85%** |
| Mean error on a visit left out of training | not measured | 29.1 m | **15.5 m** |

The first five rows use the validation photos, which come from walks the model partly knows. The last row is closer to a photo taken on a new day: see [A visit the model has never seen](#a-visit-the-model-has-never-seen).

**Experiment 15 against the first version.** The mean error fell by 9.3 m, 95% range 6.7 to 12.1 (bootstrap over whole blocks). It fell in all four folds, and in every area, time of day and phone:

![Mean error by time of day, area and phone, before and after](error_by_group.png)

**Experiment 15 against experiment 14.** On the validation photos the mean error is 4.9 m lower (95% range 2.7 to 7.1), on a visit left out of training 13.6 m lower (10.4 to 17.4). Both are more than chance.

## Data split

All experiments use the same split (`split.csv`), so they can be compared directly.

| Part | Photos | Share | Day | Night | Galaxy S24 Ultra | iPhone 16 | iPhone 18 Pro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Always in training | 1,388 | 66% | 832 | 556 | 449 | 593 | 346 |
| Validation, 4 folds | 452 | 22% | 254 | 198 | 224 | 121 | 107 |
| Test, locked | 248 | 12% | 169 | 79 | 117 | 73 | 58 |
| **All** | **2,088** | | **1,255** | **833** | **790** | **787** | **511** |

- The 448 photos of 30 December (148 by day, 300 at dusk and at night) are all in training. Until then it was 1,640 photos, 940 of them always in training. Validation and test did not change.
- Campus is divided into 15 × 15 m squares. Photos of a square from one visit (one date, day or night) always stay in the same part.
- Another 455 photos are set aside because they are blurry. They are never measured. The final model of experiment 15 learns from 144 of them.
- The four validation folds take turns. While one is measured, the other three join the training photos.
- Same-visit photos within 5 m of a measured photo leave training, because they are almost the same picture.

## The work, step by step

Steps 1 to 8 show the errors as they were measured then, on the first photo list.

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
| 9 | Second blur check, after the model was chosen: 28 smeared photos removed, everything trained again | 17.5 m; new visit 39.9 → **33.1 m** | `393f54e` |
| 10 | The last blocks of DINOv3 trained on our photos, and a second heat map from similar training photos | **16.9 m**; new visit 33.1 → **29.1 m** | `ccb2a82` |
| 11 | Samsung positions corrected, positions that jumped left out, 322 photos placed by hand, 448 new photos, light and phone ignored when photos are compared, left told from right | **12.6 m**; new visit 29.1 → **16.0 m** | `abb0ab3`, `ac545e4` |
| 12 | The last 8 blocks of DINOv3 trained instead of 4, blurry photos back in training, about the same say for places with few photos | **12.0 m**; new visit 16.0 → **15.5 m** | `f63a170` |

The team's earlier run (`174a7a1c`) and the local run on the first photo list (`c2a5dd6d`) agree on experiments 1–7 to within 0.05 m. Experiments 1 to 14 come from run `6ae32835`, in which experiments 1 to 13 gave the same errors as in the run before (`d6d78f46`). Experiment 15 comes from run `e7e8b9c7`. The model file stores that code and the number of photos it was trained on (1,604), so anyone can check that a model matches these results.

## All experiments

| Experiment | How it predicts the position | Mean error |
|---|---|---:|
| `1_mean` | Always the average training position | 46.9 m |
| `2_resnet_mlp` | ResNet-50 features and a small network | 25.5 m |
| `3_retrieval` | Average position of the five most similar photos (DINOv2) | 23.6 m |
| `4_dino_mlp` | DINOv2-Base features and a small network | 21.3 m |
| `5_retrieval_residual` | Experiment 3 with a learned correction | 25.6 m |
| `6_anchors` | Choice between 40 anchor points, with an offset | 24.7 m |
| `7_anchors_spatial` | Experiment 6 with a distance loss | 23.3 m |
| `8_dinov3` | DINOv3-Large features and recoloured training copies | 19.4 m |
| `9_dinov3_fresh_gps` | Experiment 8 without old GPS positions in training | 18.7 m |
| `10_dinov3_combined` | Average of experiment 9 and a heat-map network | 18.0 m |
| `11_dinov3_wide_map` | Heat-map network alone, with 6 m cells and a 30 m wide target | 17.2 m |
| `12_dinov3_light_removed` | Experiment 11 without the day-night direction in the features | 17.5 m |
| `13_dinov3_blurry_too` | Experiment 12, trained on the set-aside blurry photos too | 17.4 m |
| `14_dinov3_tuned` | Experiment 12 with the last blocks of DINOv3 trained too, and a second heat map from similar training photos | 16.9 m |
| `15_dinov3_corrected_gps` | Experiment 14 with twice as many trained blocks, corrected positions, 448 new photos, and a comparison of photos that ignores light and phone | **12.0 m** |

The other measures of every experiment are in `validation_summary.csv`.

## What made the difference

Each row adds to the row above it.

| Experiment | Change | Mean error | On a visit left out |
|---|---|---:|---:|
| `4_dino_mlp` | Starting point: DINOv2-Base features and a small network | 21.3 m | – |
| `8_dinov3` | DINOv3-Large features, four recoloured copies of every training photo, dropout on the input | 19.4 m | – |
| `9_dinov3_fresh_gps` | Photos with an old GPS position are left out of training | 18.7 m | – |
| `10_dinov3_combined` | Averaged with a second network that scores a 12 m campus grid (heat map) | 18.0 m | – |
| `11_dinov3_wide_map` | Heat map alone: 6 m grid, and a 30 m wide target spot instead of 10 m | 17.2 m | 39.9 m |
| `12_dinov3_light_removed` | The day-night direction is removed from the features | 17.5 m | 33.1 m |
| `14_dinov3_tuned` | The last 4 of DINOv3's 24 blocks are trained too, and similar training photos have a say | 16.9 m | 29.1 m |
| `15_dinov3_corrected_gps` | Better positions: Samsung photos corrected, jumps left out, 322 photos placed by hand. 448 new photos. Light and phone are ignored when photos are compared, and left is told from right. 8 trained blocks, and the blurry photos | **12.0 m** | **15.5 m** |

Experiments 9, 10 and 11 are each close to the noise level on their own: −0.7 m (range −1.7 to +0.3), −0.8 m (range −1.8 to +0.1) and −0.7 m (range −1.5 to +0.1). Together with the first step the gain is clear. Experiment 11 is lower than experiment 10 in three of the four folds, by day and by night, but not in the far east of campus (24.3 m, before 23.6 m). It also needs one network instead of two.

**Why a wide target.** The heat-map network gives every cell of the campus grid a score. With a 10 m target, a cell 20 m from the true position counted as almost completely wrong. With a 30 m target, nearby cells also get credit. The width is not a lucky value: every width from 20 to 40 m gave about the same gain. The cell size matters much less.

| Mean error of the heat map alone, by target width | 10 m | 15 m | 20 m | 30 m | 40 m | 80 m |
|---|---:|---:|---:|---:|---:|---:|
| 12 m cells | 19.2 m | 18.3 m | 17.8 m | 17.5 m | 17.3 m | 17.8 m |
| 6 m cells | 19.0 m | 17.9 m | 17.6 m | 17.4 m | 17.3 m | 17.7 m |

This table comes from the first photo list and the faster training loop described under *Tried and left out*.

**No crops.** An earlier version of experiment 8 also trained on random crops (19.2 m). A crop looks like digital zoom, which the photo rules don't allow, so it was removed. The copies now change only colour and light.

## Experiment 14: DINOv3 learns from our photos

Two changes to experiment 12, both of them inside the model. No new photos, no crops and no zoom.

1. **The last blocks of DINOv3 are trained.** Until now DINOv3 was frozen, and only a small network behind it learned. Now the last 4 of its 24 blocks learn too, together with that small network.
2. **Similar training photos have a say.** For every photo we look up the 20 training photos that look most similar, and make a second heat map with a spot around the position of each. The two maps are multiplied.

| Setting | Value |
|---|---|
| Trained | the last 4 of 24 blocks and the final normalisation (50.4 million numbers), and the small network |
| Photo size | 288 × 384 (experiment 12: 384 × 512), so that training fits on a GPU with 8 GB |
| Changed copies | the photo itself and two recoloured copies |
| Training | 400 steps for the small network alone, then 10 passes over the photos with both. Batch 32. No early stopping |
| Learning rate | 0.00005 for the blocks, 0.001 for the small network, short warm-up and cosine schedule |
| Against overfitting | weight decay 0.05, half of the features hidden, a block skipped up to 10% of the time |
| Similar photos | found with the trained features, day-night direction removed, temperature 0.05, 25 m spots, weight 0.5 |
| Networks | 2 random starts; `predict_gps` averages their maps |

**How it was chosen.** We tried many changes in a side test, with three measures. The final settings were picked while looking at the usual validation photos and at the two large visits (15 December by day, 22 December at night). So the cleanest check is the second column: five new folds, made from the 940 photos that are always in training. No setting was picked on them.

| Side test | Usual validation (452 photos) | Five new folds (940) | Visit left out (1,392) |
|---|---:|---:|---:|
| Experiment 12 | 17.6 m | 22.9 m | 32.8 m |
| Only the trained blocks, two random starts | 16.6 and 16.7 m | 22.3 and 22.6 m | 31.6 and 30.7 m |
| Only the similar photos, nothing trained | 17.5 m | 22.8 m | 30.9 m |
| **Both, average of two networks** | **16.8 m** | **22.4 m** | **29.1 m** |
| Change from experiment 12 (95% range) | −0.8 m (−1.6 to 0.0) | −0.5 m (−1.4 to +0.2) | −3.6 m (−6.0 to −1.5) |

The first two columns together (1,392 photos): −0.6 m, range −1.2 to −0.1.

**In the full run**, with the code in this repository, each network measured on its own like in every other experiment:

| | Experiment 12 | Experiment 14 | Change (95% range) |
|---|---:|---:|---:|
| Usual validation | 17.5 m | 16.9 m | −0.6 m (−1.5 to +0.2) |
| Visit left out | 33.1 m | 29.1 m | −4.0 m (−6.4 to −1.9) |
| Visit left out, only the 940 photos that are always in training | 37.8 m | 32.5 m | −5.3 m (−8.7 to −2.3) |
| Visit left out, only the two small visits | 50.3 m | 42.9 m | −7.5 m (−15.9 to −0.6) |

The two small visits (16 December, 87 photos) were not looked at while the final settings were picked, so their row is a fair check of a new day, although a small one. The rows above it may be slightly optimistic.

On the usual validation photos almost all of the gain is in one of the four folds (17.5 → 14.6 m). The other three barely moved (17.6 → 17.7, 18.0 → 18.3 and 16.8 → 16.5 m). The error fell at night (20.2 → 18.7 m) and in the far east (23.9 → 21.2 m), and stayed the same by day (15.3 → 15.4 m).

On a visit left out it fell for all four visits. It fell most where the nearest training photo from another visit is more than 10 m away (45.1 → 37.0 m; closer than that, 28.5 → 26.1 m).

**The cost.** One network takes about 90 seconds to train instead of 4. `gps_model.pt` grows from 8 to 214 MB, because every network now has its own copy of the last blocks. It also holds the features and positions of the training photos, but no images and no photo names, so it stays out of git.

**Checks.** On the 452 original validation photos, with networks that had not seen them, `predict_gps` with this model gave a mean error of 16.7 m (the average of both networks). For the same network its answer is at most 0.5 m away from the notebook's. No held-out photo, no same-visit photo within 5 m of one, and no test photo was found in any training set.

## Experiment 15: better positions, new photos, and a better comparison

The network is that of experiment 14, with more of it trained. The final model is trained on 1,604 photos instead of 871. Points 1 to 7 came first, points 8 to 10 were added on 31 December.

1. **Samsung photos with an old position come back, with a corrected one** (136 photos). The Galaxy S24 Ultra writes a new position only about once a minute. Each photo in between is moved to the straight line between the phone's own positions before and after it, according to the time it was taken. A position counts as 10 s old when it first appears, a position that jumped is never used, and nothing is corrected when the two positions are more than 75 s apart.
2. **Photos whose position jumped are left out**, because nobody could have walked there in that time. Experiment 14 was trained on 11 of them.
3. **322 photos were placed by hand**, 209 of them from the Samsung. Next to buildings and under roofs, whole groups of photos were recorded in the wrong place, typically by 24 m for the Samsung and 15 m for the iPhone 16. The signs and buildings in the photos and the public map (OpenStreetMap) show where they were taken, to about 10 m. The list is private, like the photos.
4. **448 new photos** of 30 December: 148 by day (16:00 to 16:15, iPhone 18 Pro) and 300 at dusk and at night (17:04 to 17:17 and 19:04 to 19:23, iPhone 16). They went through the same blur check as the others, which set 5 night photos aside. They are two new visits and are used only for training, so the validation and test photos stay exactly the same.
5. **Photos of one place are pulled together in training.** A second loss asks that a photo looks most like the photos of its place from another visit or phone. A place is a spot 10 m wide here, and the loss has the same weight as the first one.
6. **The comparison of photos ignores light and phone.** After training, every training photo is paired with up to 3 photos taken within 15 m of it on another visit or with another phone. What differs inside such a pair is light, weather and camera, not the place. A matrix learned from the pairs makes these differences count less (whitening), for the training photos and for a new photo. The similar photos can be trusted more now, so they also get more weight: temperature 0.025, 10 m spots, weight 0.75 (experiment 14: 0.05, 25 m and 0.5).
7. **The features tell left from right.** Until now they were averages over the whole photo, so a place and its mirror image looked almost the same, and some of the largest errors were between the two sides of one courtyard. Now they also hold the average of the left half minus the average of the right half. The photo still goes in whole. With one network, the error on validation is 12.6 m. Two trainings without this step gave 13.1 and 13.4 m. On a visit left out it changes nothing (15.3 m).
8. **Twice as many blocks of DINOv3 are trained**, the last 8 of 24 instead of the last 4. Nothing else about the training changed. To fit on a GPU with 8 GB, the numbers inside the blocks are calculated twice instead of being kept (gradient checkpointing).
9. **Blurry photos are back in training,** 144 of the 455 in the final model. The others belong to test squares, were taken close to a test photo (240 together), or have a wrong position (71). Their positions are not corrected, and no error is ever measured on them.
10. **Places with few photos get about the same say.** The network has seen some places in many more photos than others, and expects new photos there. Each cell of its heat map is divided by the square root of the share of the training photos around it, before the map is combined with the similar photos.

**In the full run**, with two networks for every part, as for experiment 14. Errors are measured at the recorded positions, also where we know that they are wrong:

| Mean error | Photos | Experiment 14 | Experiment 15 | Change (95% range) |
|---|---:|---:|---:|---:|
| Usual validation | 452 | 16.9 m | **12.0 m** | −4.9 m (−7.1 to −2.7) |
| Only those with a good position | 284 | 14.9 m | **8.2 m** | −6.7 m (−8.6 to −4.6) |
| Visit left out | 1,392 | 29.1 m | **15.5 m** | −13.6 m (−17.4 to −10.4) |
| Only those with a good position | 864 | 29.7 m | **11.7 m** | −18.0 m (−22.2 to −14.2) |
| The new day photos, before training on them | 148 | 19.9 m | **14.0 m** | −5.9 m (−9.0 to −2.3) |
| The new dusk and night photos, before training on them | 300 | 18.4 m | **11.2 m** | −7.2 m (−9.6 to −5.0) |

For the last two rows, the model file of experiment 14 is compared with experiment 15 trained without that visit. With both networks averaged, as in `predict_gps`, experiment 15 gives 11.9 m on the 452 photos.

**From the place where the photos were really taken.** For 409 of the 452 validation photos we know it: the recorded position is good, or it was corrected. Measured from there, the mean error is 15.2 m with experiment 14 and 8.9 m with experiment 15.

**What points 1 to 7 added.** One network each, measured from the real place on the parts where every step was trained:

| Each row adds to the row above it | Usual validation, fold 2 (117 photos) | Night visits left out (441) |
|---|---:|---:|
| Points 1 and 2, 36 photos placed by hand and the 148 new day photos | 11.7 m | 20.9 m |
| The 300 new dusk and night photos | 12.1 m | 16.3 m |
| Photos of one place pulled together | 11.1 m | 15.0 m |
| All 322 photos placed by hand | 10.2 m | 14.4 m |
| Comparison that ignores light and phone | 9.3 m | 11.7 m |
| Features that tell left from right | **8.9 m** | **11.5 m** |

**What points 8 to 10 added.** The change of the error at the recorded positions, on all 452 validation photos and on the three large visits (1,605 photos). These are the side tests in which the three points were chosen, with two networks each (one for the first row):

| Each row adds to the row above it | Usual validation | Visit left out |
|---|---:|---:|
| 8 trained blocks instead of 4 | −0.2 m | −0.2 m |
| Blurry photos in training | −0.2 m | −0.3 m |
| About the same say for places with few photos | −0.2 m | −0.1 m |
| All three | **−0.6 m** | **−0.6 m** |

In the full run the three points together changed the error by −0.6 m (−1.3 to 0.0) on usual validation and by −0.5 m (−0.9 to −0.2) on the four visits left out. On usual validation alone this could just be chance. On all six visits together (1,840 photos) the error fell from 15.3 m to 14.7 m, and the whole range is below zero (−1.0 to −0.3). The three small visits that were not looked at in the side tests (235 photos) went from 14.4 m to 13.4 m.

- **Where it helps.** By day the error fell from 15.4 m in experiment 14 to 8.7 m, at night from 18.7 m to 16.2 m. It fell in all four folds (14.6 → 8.0 m, 17.7 → 13.4 m, 18.3 → 12.6 m, 16.5 → 13.2 m). In the far east of campus it is 19.1 m, before 21.2 m.
- **Next to building 34,** where every phone is tens of metres off, the 56 validation photos are 11.1 m from the place where they were really taken, before 18.8 m.
- **Most of the largest errors belong to the recorded position, not to the model.** With experiment 14, 10 validation photos were more than 50 m off, and 9 of them have a wrong recorded position. With experiment 15 it is 7, all of them with a wrong position. The largest real mistake, 115 m, came from one similar training photo whose position had jumped by 135 m. It is 32 m now, and 16 m from where the photo was really taken.
- **What is still wrong.** Measured from the place where they were really taken, ten validation photos are more than 30 m off, nine of them at night. Three of them were taken in the passage north of building 34, and the model puts them in the one south of it, which looks much the same.

**Against leaks,** a photo with a corrected position is not used if it lies in the square of a held-out photo of the same visit or within 5 m of one, shows the same view as one, or was corrected with the position of one. A photo placed by hand is not used if a held-out photo of the same visit was taken within 60 seconds of it. Steps 5 and 6 use pairs of training photos only. A blurry photo is not used if it belongs to a held-out square or was taken within 60 seconds of a held-out photo. A separate script checked the training photos of all 22 networks: no test photo, no photo too close to a held-out one, no old position as it was recorded, and no position that jumped.

**The side test of the correction** came before the new photos: experiment 14 with two random starts, and only the Samsung positions corrected.

| Mean error | Photos | Experiment 14 | With corrected Samsung positions | Change (95% range) |
|---|---:|---:|---:|---:|
| Validation photos | 452 | 16.9 m | **16.2 m** | −0.7 m (−1.5 to +0.1) |
| Only those with a good position | 305 | 15.3 m | **14.5 m** | −0.8 m (−1.7 to 0.0) |
| A visit left out of training | 1,392 | 29.0 m | **27.0 m** | −2.0 m (−3.3 to −0.9) |
| Only those with a good position | 941 | 29.3 m | **27.2 m** | −2.1 m (−3.6 to −0.7) |

Experiment 14 is not exactly repeatable, so its column here is the average of the original trainings and a repeat of all of them. That is why it says 29.0 m here and 29.1 m elsewhere.

- **How the times were chosen.** The 10 s and 75 s come from 53 pairs of a Samsung and an iPhone photo of the same view, not from the errors of a model. The average distance between the two photos of a pair was 25.3 m with the recorded positions and 12.1 m with the corrected ones.
- **The correction helps, not only the extra photos.** In experiment 12, adding the same photos with their old positions did not lower the validation error (+0.2 m). With corrected positions it fell by 0.8 m. On a visit left out, the old positions gave −1.6 m and the corrected ones −2.4 m.

## A visit the model has never seen

Most validation photos have training photos from the same walk: for 348 of the 452, one was taken within 30 seconds. That is not a leak, because the squares are separate, but the light and the day are the same. To imitate a new day, we left a whole visit (one date, day or night) out of training and measured the error on all its photos outside the test set. Each visit took a turn.

| Visit left out | Photos | Experiment 11 | Experiment 12 | Experiment 13 | Experiment 14 | Experiment 15 | Change from 14 to 15 (95% range) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 December, day | 909 | 38.4 m | 34.3 m | 34.0 m | 29.3 m | 14.2 m | −15.1 m (−19.2 to −11.4) |
| 16 December, day | 29 | 52.1 m | 46.3 m | 42.8 m | 43.5 m | 13.2 m | −30.3 m (−50.9 to −11.5) |
| 16 December, night | 58 | 55.1 m | 52.3 m | 54.1 m | 42.5 m | 11.9 m | −30.6 m (−40.4 to −20.5) |
| 22 December, night | 396 | 40.2 m | 26.5 m | 27.0 m | 25.6 m | 19.1 m | −6.5 m (−11.7 to −2.2) |
| **These four visits** | **1,392** | **39.9 m** | **33.1 m** | **33.0 m** | **29.1 m** | **15.5 m** | **−13.6 m (−17.4 to −10.4)** |
| 30 December, day (new) | 148 | – | – | – | 19.9 m | 14.0 m | −5.9 m (−9.0 to −2.3) |
| 30 December, dusk and night (new) | 300 | – | – | – | 18.4 m | 11.2 m | −7.2 m (−9.6 to −5.0) |

The new photos are the cleanest check of a new day: none of the settings of experiment 14 was chosen on them. The settings of the photo comparison in experiment 15 were chosen on all validation photos and visits together. When they are chosen for every part on the other parts only, the mean error changes by less than 0.1 m, on the visits and on usual validation, so the choice hardly matters. Points 8 to 10 were chosen on the validation photos, on 15 December, and on the nights of 22 and 30 December.

**What experiment 12 does.** DINOv3 features describe the place and also the light. From the training photos we take the direction between the average day photo and the average night photo, and remove that direction from every photo. A new photo needs no day or night label.

**Does it hold on other photos?** We chose experiment 12 among five versions on the validation photos, where the error on an unseen visit fell from 34.2 to 23.3 m. On the other 940 photos, which played no part in the choice, it fell from 42.7 to 37.8 m (−4.8 m, range −8.3 to −1.6). So the gain is real, but smaller than it first looked.

**Where experiment 12 helps.** It connects day and night photos of the same place, so it needs both:

| Nearest training photo from another visit | Photos | Experiment 11 | Experiment 12 | Experiment 14 |
|---|---:|---:|---:|---:|
| Within 10 m | 1,007 | 37.8 m | 28.5 m | 26.1 m |
| Farther away | 385 | 45.4 m | 45.1 m | 37.0 m |

In the far east it did not help (53.4 and 54.5 m, on the 940 photos). Experiment 14 did (38.8 m). Photographing the same places again, on other days and at other hours, should help most.

**What experiment 12 costs.** On the usual validation photos its error is 0.2 m higher than that of experiment 11 (range −0.3 to +0.8), mostly at night (19.5 to 20.2 m).

Other versions, measured with the faster training loop on the 462 validation photos of the first list:

| Version | Usual validation | Visit left out |
|---|---:|---:|
| Nothing removed (experiment 11) | 17.3 m | 36.5 m |
| Separate averages for day and night, recognised from the photo | 17.5 m | 26.9 m |
| The same, recognised from brightness only | 17.5 m | 24.4 m |
| **Day-night direction removed (experiment 12)** | 17.4 m | 23.4 m |
| The same, and also the directions of our colour and light copies | 17.3 m | 23.5 m |
| Experiment 12 averaged with the five most similar photos | 18.3 m | 21.8 m |

## What more photos would give

Experiment 12 trained on part of the night photos, with all day photos kept. The night photos are counted after leaving out old GPS positions. First photo list, faster training loop, usual validation photos:

| Night photos in training | Night error | Day error |
|---:|---:|---:|
| 0 | 22.6 m | 18.8 m |
| 56 | 22.7 m | 17.6 m |
| 107 | 21.1 m | 16.4 m |
| 161 | 20.7 m | 15.4 m |
| 213 (all we have) | 20.3 m | 14.9 m |

More night photos from the same walks help slowly. New places should help more: of the 81 squares of 15 × 15 m with photos, 29 have day photos and no night photo, and 11 squares in the far east have none at night.

## Would another train/validation ratio help?

The networks used by `predict_gps` train on the validation photos too. Only the test photos are left out. So the ratio changes how the error is measured, not the model that is used.

How much the number of training photos matters (experiment 12, side test, whole squares left out of training):

| Training squares used | 100% | 90% | 75% | 50% | 25% |
|---|---:|---:|---:|---:|---:|
| Usual validation | 17.6 m | +0.3 m | +1.2 m | +3.3 m | +8.7 m |
| Five new folds | 22.9 m | +0.5 m | +2.1 m | +4.6 m | +10.4 m |

- A smaller validation set would make the measurement less certain. With 452 photos the mean error is known to about ±2.7 m, with 113 photos to about ±5.5 m.
- The curve is still falling at 100%, so more photos will help.
- **After the final test**, the team can train once more with the test photos included. On the earlier photo list that was 1,134 photos instead of 871. Estimated from the curve, not measured: 1.2 to 1.8 m lower. The test score to report is the one measured before that.

## Second blur check, after the model was chosen

The experiments up to number 12 were built and compared on the first photo list. After experiment 12 had been chosen, we saw smeared night photos that the first blur check had missed. We then looked at all 2,090 photos again, one by one, without seeing the model's error or which part a photo belongs to.

| What the photo looks like | In use until now | Set aside until now |
|---|---:|---:|
| Clearly smeared | 28 | 132 |
| Slightly blurry | 15 | 129 |
| Fine | 1,625 | 161 |

**Why the first check missed them.** It compared fine detail at 1,024 px, and the grain of a night photo counts as fine detail. All 28 are night photos. The new check measures how steep the edges are in the worst of eight directions, on a smoothed 640 px copy.

**What changed in the data.** The 28 smeared photos are now set aside too: 9 from training, 10 from validation and 9 from the test set. Nothing has been predicted on test photos so far, so removing them could not be influenced by a result. All experiments were then trained and measured again, and the order of the best ones stayed the same. The numbers in this report come from the new list, unless a section says otherwise.

**How much blur mattered.** Less than we expected. On the first list, experiment 12 was off by 26.9 m on the 10 smeared validation photos, against 20.2 m on sharp night photos. But without those 10 photos the mean only moves from 17.7 to 17.5 m. Of the 24 largest errors, 2 were clearly smeared, 2 slightly blurry, and 22 were night photos. The lower mean is a change in what we measure, not a better model.

**Could the blurry photos still help in training?** They looked promising at first. We trained experiment 12 with different training photos and measured it on the same photos each time (first list, faster training loop, 6 seeds):

| Training photos | Usual validation | Visit left out |
|---|---:|---:|
| First list | 17.5 m | 32.6 m |
| Without the smeared photos | 17.5 m | 32.3 m |
| With every photo that was set aside | 16.7 m | 31.7 m |
| The same, without blurry photos taken within 60 s of a measured photo | 17.4 m | 31.7 m |

On a visit left out of training, the set-aside photos lower the error by 1.0 m (range 0.4 to 1.6). Another set of seeds gave 0.6 m (range 0.1 to 1.2). On the usual validation photos almost all of the gain came from blurry photos taken within a minute of a measured photo, so it is not a real improvement there. Experiment 13 therefore trains on the set-aside photos, but skips those within 60 s of a held-out photo.

**In the full run the gain disappeared.** Experiment 13 against experiment 12: −0.1 m on the usual validation photos (range −0.7 to +0.5) and −0.1 m on a visit left out (range −0.8 to +0.6). So `predict_gps` kept experiment 12, which never trains on a set-aside photo. Experiment 14 doesn't either. The gain in the table above was probably luck, because we tried several options on the same photos.

**With experiment 15 there is a small gain.** In the side tests for its points 8 to 10, the blurry photos with a right position lowered the error by 0.2 m on usual validation and by 0.3 m on a visit left out. So experiment 15 trains on them.

## People in the photos

Some of the most accurate photos have people in them, so we checked whether the model relies on people. It doesn't seem to. We painted over the people in 203 validation photos and predicted again (experiment 12, first list):

| Validation photos | Photos | Original | People hidden | An equal area hidden elsewhere |
|---|---:|---:|---:|---:|
| All with people | 203 | 16.1 m | 16.4 m | 16.1 m |
| People cover more than 2% | 71 | 15.8 m | 16.6 m | 15.6 m |
| People cover more than 5% | 30 | 15.4 m | 15.9 m | 14.4 m |

If the model were misled by people, hiding them would lower the error. It rose slightly, within the noise. People are no more common in the 24 most accurate photos (7) than in all of them (8 expected). So we don't remove people from the photos. The people were found by a small detector that we checked by eye, and it makes some mistakes.

## Old GPS positions

While its owner walks, a phone can keep writing its previous position into new photos. In 522 of our 2,088 photos the phone had repeated the same position for more than 5 seconds. 493 of them are from the Galaxy S24 Ultra, out of its 790 photos. 16 of the 448 new photos are among them.

Photos of the same view, taken on the same visit by two phones, show the effect (pairs with at least 60 matching keypoints):

| Phones | Median distance between their GPS positions | 90th percentile |
|---|---:|---:|
| iPhone 16 and iPhone 18 Pro | 5 m | 9 m |
| Galaxy S24 Ultra and an iPhone | 8–10 m | 36–38 m |

Experiments 9 to 14 skip these photos in training (`MAX_GPS_AGE_S = 5`), and experiment 15 corrects the positions it can. Nothing is deleted, and validation and test keep all of theirs, so the comparison with the older experiments is fair. On validation photos with a recent position, the error is 1.2 to 1.4 m lower than on all of them.

**To decide before the final test:** 66 of the 248 test photos also have an old position. The team should agree whether to report them separately before anyone runs step 7.

## Option: together with a ready-made model (tested, not in use)

The model in use stays experiment 15 alone. This section documents another option, which the team can still decide about.

Depth Anything 3 gets a photo and the 9 training photos that look most like it, and says where every camera stood. Its answer is laid on the map and multiplied with our heat map. It comes in three sizes, and we fine-tuned each on our training photos. Mean error:

| | Validation | Visit left out (the three large ones, 1,605 photos) | Seconds per photo, GPU / processor only |
|---|---:|---:|---:|
| Experiment 15, trained again for this test | 12.0 m | 14.8 m | 0.07 / 1.1 |
| With the medium size (Base) | 9.4 m | 12.6 m | 0.5 / 11 |
| With all three sizes | 9.4 m | 12.4 m | 1.3 / 45 |

Both gains are more than chance: 2.0 to 3.2 m on validation and 1.9 to 2.9 m on the visits with all three sizes (95% ranges). The test set was not used, and `predict_gps` has not changed. The 15.5 m of experiment 15 above belong to other visits; on these three it has 14.9 m. The method, all versions, what did not help and the code: [`ready_made/`](../ready_made/README.md).

## Tried and left out

Measured on the first photo list with a faster version of the training loop, so compare each row only with its last column.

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
| Correcting old GPS positions instead of skipping them, first version | 18.8 m | 18.8 m |
| Averaging the wide heat map with the network of experiment 9 | 17.7 m | 17.4 m |
| The same, with a weight that depends on how sure each model is | 17.4 m | 17.4 m |
| Balanced sampling: photos from crowded areas and times are drawn less often | 17.2–17.3 m | 17.3 m |
| Attention pooling: learning which parts of the photo matter, instead of averaging them | 17.4–17.5 m | 17.2 m |
| Re-ranking similar photos by matching DINOv3 patches between them | 17.4–17.5 m | 17.4 m |

- **Stronger losses** also made the largest 5% of the errors slightly larger. A likely reason is that some training labels are wrong, and these losses follow them more closely.
- **Attention pooling** did learn to focus (on about 80 to 125 of the 192 patches), but it did not generalise better with about 900 training photos.
- **Re-ranking** used DINOv3 features. A network made for matching photos was not tried.
- **Correcting positions** first looked better (18.3 m). The gain disappeared once corrected photos within 5 m of a validation photo were removed, so it came from near-duplicates. This first version ignored that a new position is already 10 s old, and also used positions that had jumped. A better version did help: see [Experiment 15](#experiment-15-better-positions-new-photos-and-a-better-comparison).

**Changes to the model, tried after experiment 12** (side test, 30 December, not in the notebooks). Compare each row with the first one:

| Idea | Usual validation | Five new folds | Visit left out |
|---|---:|---:|---:|
| Experiment 12 | 17.6 m | 22.9 m | 32.8 m |
| Image and location encoders trained to agree (contrastive loss) | 24.0 m | 25.0 m | 42.0 m |
| The same, with other settings | 21.3 m | not measured | 43.3 m |
| The same two encoders, with the heat-map loss of experiment 12 | 17.4 m | 23.0 m | 33.0 m |
| Larger network, DINOv3-Huge+ | 17.6 m | 23.6 m | 33.0 m |
| Average of 10 different networks | 17.1 m | 22.8 m | 32.5 m |
| Small network 1,024 wide instead of 256 | 17.4 m | 22.8 m | 32.1 m |
| Small network with one more layer | 17.5 m | 22.9 m | 32.2 m |
| Small network with three layers of 512 | 17.6 m | 23.0 m | 31.8 m |
| Neighbouring cells of the map share weights | 17.6 m | 23.1 m | 31.9 m |
| Mixing pairs of photos (mixup) | 17.5 m | 23.0 m | 32.0 m |
| Also predicting the compass direction | 17.4 m | 23.0 m | 32.1 m |
| Averaging the recoloured copies when predicting | 17.5 m | 22.8 m | 33.3 m |
| Features from an earlier DINOv3 block (20 of 24) | 17.7 m | 23.7 m | 39.4 m |
| Learned whitening of the features | 17.2 m | 23.0 m | 34.6 m |
| Punishing features that tell day from night | 18.1 m | 23.5 m | 34.9 m |
| Training the last blocks more gently (6 passes, learning rate 0.00002) | 17.3 m | 22.7 m | 30.2 m |

- **Image and location encoders** are the main method planned in the README. The loss was the problem, not the encoders: with the heat-map loss they do as well as experiment 12, but not better.
- **Matching points between photos (SIFT)** among the 20 most similar training photos: 184 of the 452 photos have a strong match (25 points or more), but the matched photo was itself taken about 20 m away. The best mix gave 17.2 m on validation (−0.3 m).
- **Not tried, because they need a download:** MegaLoc, a network trained for recognising places (915 MB), and ALIKED with LightGlue for matching points (51 MB).

**Tried after experiment 14** (side tests, 30 December):

- **Leaving out photos whose GPS jumped** to a place nobody could have walked to in that time (17 photos, 11 of them used to train experiment 14): 16.8 m instead of 16.9 m on validation, and 28.7 m instead of 29.1 m on a visit left out. Both changes are within the noise. Experiment 15 still leaves them out, because these positions are wrong.
- **Limiting how far apart the 20 similar photos may be.** We dropped the far or lonely ones, by a fixed distance or relative to their own spread, or gave them less weight. No version gave a real improvement, and several were worse. The far ones, about 12 of the 20, already carry only 22% of the weight. The spread does show how sure the model is: on a visit left out, the error is 23.6 m when the 20 photos lie close together (typically within 2 m of their middle), and 37.6 m when they are spread out (over 10 m).

**Tried for points 1 to 7 of experiment 15** (side tests, 30 and 31 December, one network each):

- **Weight 3 instead of 1** for the loss that pulls photos of one place together: no clear difference, 9.0 instead of 9.3 m on fold 2 and 11.8 instead of 11.7 m on two night visits left out, from the real place.
- **A second comparison with the untrained DINOv3 features** next to the trained ones: 0.1 m better, not worth a second network.
- **Top against bottom** of the photo, in the same way as left against right: 0.1 to 0.3 m worse.
- **Correcting positions automatically** where the model and its similar photos disagree with the recorded one: no gain. Only groups whose place could be proved from the photos were changed.
- **Half of the feature directions** (1,024 of 2,048) in the learned comparison: 3 m worse on validation and 9 m worse on a visit left out.

**Tried for points 8 to 10 of experiment 15** (side tests, 31 December, one network each). Differences below about 0.3 m can be chance:

| Change to points 1 to 7 | Usual validation | Visit left out (three visits) |
|---|---:|---:|
| Without the two recoloured copies of every photo | +0.4 m | +0.1 m |
| Copies also turned by up to 5° and moved by up to 8% | −0.1 m | 0.0 m |
| Some copies blurred, as if the hand had moved | 0.0 m | −0.2 m |
| Night photos lit up as if by day, in training only | +0.3 m | 0.0 m |
| Every photo brought to the same light, by day and at night | +0.5 m | 0.0 m |
| Places with few photos drawn more often in training | −0.1 m | 0.0 m |
| Day-night direction worked out again after every pass | +0.1 m | −0.2 m |
| Photos that look alike but were taken far apart pushed apart | +0.1 m | 0.0 m |
| The strongest patches added to the features | +0.1 m | +0.1 m |

- **12 trained blocks** instead of 8, both with the blurry photos: 0.1 m worse on both, and 1.5 times as slow.
- **51 more blurry photos** whose wrong position could be corrected: no clear gain (−0.2 and +0.2 m).
- **5 to 160 similar photos** instead of 20: no gain. The first 5 already carry 79% of the weight.

## Limits

- The methods were chosen on the same validation photos that they are scored on, so 12.0 m may be slightly optimistic. On the five new folds experiment 14 gained less (0.5 m) than on the usual ones (0.8 m). It also describes known conditions only: on a new day, expect an error closer to 16 m. On the photos of 30 December it was 14.0 m by day and 11.2 m at dusk and night, in places we had photographed before. The test set is split in the same way, so it will be optimistic too.
- The score that flags blurry photos was set on our own photos, and the 28 were found by one careful look by eye. A few blurry photos may remain.
- We have three large visits, one by day and two in the evening. All were taken in December, so other seasons and other weather are not tested.
- The gains of experiments 11 and 14 were repeated with other random starts, but on the same photos. Experiment 15 has two random starts for every part. The side tests of points 8 to 10 used the same photos.
- Experiments 14 and 15 look at similar training photos, so they need their positions. If the training photos change, the model file has to be saved again.
- The far east of campus is still the weakest area, and night photos are still harder than day photos (16.2 and 8.7 m).
- The error depends on having training photos nearby. When same-visit training photos within 10 m of a validation photo were removed, instead of 5 m, the error of experiment 9 rose from 18.8 to 21.1 m.
- The local notebook was run in full on real photos (NVIDIA RTX 4070 Laptop, about 37 minutes, most of it for experiment 14). Experiment 15 was trained later with the code of the same notebook, without repeating the others. The Colab notebook has the same training code, but experiments 8 to 15 have not been run on Colab itself. We rehearsed experiment 15 with that notebook on the same laptop, with the photos and files as they lie in the shared Drive, and in full precision, like on Colab's T4: once before points 8 to 10 and once with them. Both times it put the same 2,088 photos in the same parts. The one validation run that was repeated differed by 0.1 m the first time and by 0.3 m the second (8.2 instead of 7.9 m on 98 photos). For a typical photo the two answers were then 0.8 m apart, about as much as between our two random starts (1.0 m). Experiments 14 and 15 will be slower on a T4, which has no fast half precision that DINOv3 can use.

## Reproduce

```bash
python scripts/run_training.py --data ~/GPS_local       # trains everything
python scripts/make_report.py --data ~/GPS_local        # private HTML report with maps and photos
python scripts/collect_results.py --runs ~/GPS_local/GPS_runs   # updates this folder and the README table
python scripts/plot_results.py                          # redraws the two figures in this report
```

Experiment 15 also reads `positions_by_hand.csv`, a private file next to the photos. Without it the training works too, but on other photos.
