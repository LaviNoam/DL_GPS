# Our model together with a ready-made model

An option that we tested on 1 January 2027. **Not in use:** the model of the project is experiment 15 alone. `predict_gps` does not need this folder.

[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) (ByteDance) gets several photos of one place and says where every camera stood relative to the others. It knows nothing about GPS or the campus. We show it the new photo together with the training photos that look most like it. Their positions are known, so its answer can be laid on the campus map. We also fine-tuned it on our own training photos.

## Result

Mean error in metres, before and after the fine-tuning. Validation: the usual 452 photos. Visits: 1,605 photos of three whole visits, each left out of all training in turn.

| | Validation, before | Validation, after | Visits, before | Visits, after | Seconds per photo, GPU | Processor only | Weight |
|---|---:|---:|---:|---:|---:|---:|---:|
| Our model alone (experiment 15) | 12.0 | | 14.8 | | 0.07 | 1.1 | 1.7 GB |
| With Small | 10.7 | 9.9 | 14.3 | 13.2 | 0.4 | 4.7 | 2.0 GB |
| With Base | 10.5 | 9.4 | 13.8 | 12.6 | 0.5 | 11 | 2.4 GB |
| With Large | 10.6 | 9.3 | 13.8 | 12.7 | 0.9 | 33 | 3.5 GB |
| With Base and Small | 10.3 | 9.5 | 13.8 | 12.7 | 0.7 | 14 | 2.5 GB |
| **With all three** | 10.0 | **9.4** | 13.5 | **12.4** | 1.3 | 45 | 4.2 GB |

- **Most accurate:** all three together. The error falls by 2.6 m on validation (95% range 2.0 to 3.2) and by 2.4 m on the visits (1.9 to 2.9). 71% and 58% of the photos are placed within 10 m, instead of 58% and 41%.
- **Best value:** Base alone. Small adds nothing to it, and Large alone is not clearly better. All three are better than Base only on the visits, by 0.2 m. On validation there is no clear difference between the versions from Base upwards.
- **Photos whose recorded position is right** (284 and 993): 5.4 and 7.7 m with all three, instead of 8.4 and 10.9 m.
- **The fine-tuning** helps every version on both checks, by more than chance.
- **Repeated:** an earlier full training of our model, without near-identical photos, gave the same gain (12.4 to 9.3 m and 15.0 to 12.6 m).
- The visits are not the same as in [`REPORT.md`](../results/REPORT.md): here they are the three large ones, with the evening of 30 December. That is why our model alone has 14.8 m here and 15.5 m there. It was trained again for this test, with one random start per part. The model in use has nearly the same error on these three visits, 14.9 m.
- Time: the whole prediction with everything already loaded, on an RTX 4070 Laptop (8 GB) and on an Intel Core i7-13620H. Weight: all files, with the 1.2 GB of DINOv3.

The three visits with all three versions, after the fine-tuning:

| Visit left out | Photos | Our model alone | Together | Change, 95% range |
|---|---:|---:|---:|---:|
| 15 December, day | 909 | 14.1 m | 11.3 m | −3.4 to −2.1 m |
| 22 December, evening | 396 | 19.2 m | 18.2 m | −2.0 to −0.1 m |
| 30 December, evening | 300 | 11.3 m | 8.1 m | −3.9 to −2.3 m |

22 December stays hard because 268 of its 396 photos have a wrong recorded position. On the other 128 the error is 8.6 m instead of 11.8.

Every number, for every version and visit: [`results/ready_made_model.csv`](../results/ready_made_model.csv).

## How a photo is placed

1. Our model gives its heat map and the 9 most similar training photos.
2. Depth Anything 3 sees these 10 photos and says where every camera stood and looked (`cameras.py`). The answer has no scale and no north.
3. The group is turned, scaled and moved until it fits the recorded positions and the compasses of the 9 training photos (`on_the_map.py`). Single wrong positions hardly count.
4. A small network says how many metres the answer is probably off (`certainty.py`). It learned this from training photos that were placed in the same way.
5. Our heat map is multiplied by a soft spot around the answer: small if the answer is sure, wide if not. With several versions every one adds its own spot (`evaluate.py`).

## Fine-tuning

The last half of the blocks and the camera output learn (in Large the last 8 of 24 blocks, more does not fit in 8 GB), in 2 passes over the training photos with a learning rate of 0.00002. Three things are rewarded: all photos of a group fit the map together, they look where their compass says, and the first photo stands right when only the others fix the group. The photos change only in light and colour, without crop or zoom. The training positions are first improved with the help of Large (`places.py`).

## Was the test fair?

- The locked test set was not used at all.
- Left-out photos are in none of the steps before the measurement: not in our model, the fine-tuning, the 9 similar photos or the certainty.
- The recorded position of a photo is never used to place it. The tests check this.
- The settings of the fine-tuning were chosen with Small, on training photos that had been kept aside. How the answers are combined was chosen on the same photos that are measured here, so the numbers may be slightly optimistic.

## Where it does not help

In the passage between buildings 33, 34 and 37 the error grows by 2 to 4 m, measured from where the photos were really taken (11 validation photos, 32 of the visits). We don't know why yet: it also happens when the similar photos were taken close by. It does not help in the covered passage between 29, 30 and 33 either: no training photo was taken near the 3 photos that were checked there.

## Also tried, not used

| Idea | Result |
|---|---|
| Improving the positions of the training photos with Depth Anything 3, then training **our** model on them | −0.4 to +0.1 m on validation, 0 to +0.3 m on the visits (12 variants, quick version of our model) |
| Base and Small learning together, with their joint answer in the loss | 9.4 and 12.6 m, no clear difference to learning separately |
| 20 similar photos instead of 9 | less accurate (Small, 229 photos) |
| Base looks twice: also at nine other photos near the place that our model gives, or at the same nine mirrored | 0.3 to 0.4 m better before the fine-tuning, for twice the time. Not tried after it |
| Fine-tuning with mirrored photos, with a higher learning rate, or with more passes | not better (Small) |

Without a ready-made model at prediction time: a small network of our own that learns from Depth Anything 3 how far the similar photos stand from the new one. With the earlier training it gave −1.1 m on validation and −0.6 m on the visits.

## Before it could be used

- The team has to agree on a ready-made model, and on a version.
- The fine-tuning has to be repeated on all 1,604 training photos.
- `predict_gps` would need small copies of the training photos (about 150 MB), which must not be in Git.
- Licence: the program, Small and Base are Apache 2.0. For Large the download page says Apache 2.0, but the program's README says CC BY-NC 4.0.

## Run it again

Needs the photos and results of the training notebook in `GPS_local`. The first command downloads the ready-made model once (2.3 GB, outside the repository), in the version that we used:

```bash
python -m ready_made.download ~/GPS_local/label_model_test
python -m ready_made --data ~/GPS_local --da3 ~/GPS_local/label_model_test
```

About 8 hours on an RTX 4070 Laptop, more than half of it for Large. Finished steps are not repeated. Results go to `GPS_local/GPS_runs/ready_made/`, nothing leaves the computer.

The numbers above were measured with the scripts of the test itself. This folder is the same method, written again so that it can be read. It was checked against them: the same groups of training photos, the same improved positions, the same answers of the ready-made model, the same start of the fine-tuning (120 steps) and the same errors (to 0.01 m). All steps were also run from start to end on 100 photos. The eight hours were not run a second time. One thing is simpler here, the choice of the training photos that are kept aside. It changes the errors by less than 0.05 m with every version.

**On Colab:** the last section of [`train_gps_colab.ipynb`](../notebooks/train_gps_colab.ipynb) shows the results, and repeats the test with `RUN_READY_MADE = True`. It has not been tried there. Colab's T4 has no bfloat16, so the program uses full precision, which takes 2 to 4 times longer even on the RTX 4070 Laptop: expect more than a day on a T4, in several sessions. Single answers of the ready-made model then also differ a little, by about half a metre.

| Step | File |
|---|---|
| 0. Downloading the ready-made model | `download.py` |
| 1. Our model, trained once for every part that is left out | `prepare.py` |
| 2. Groups of training photos, for learning the certainty | `groups.py` |
| 3. Better positions for the fine-tuning | `places.py` |
| 4. Fine-tuning | `fine_tune.py` |
| 5. Groups for the left-out photos, before and after the fine-tuning | `groups.py` |
| 6. Our map and the answers together, and the errors | `evaluate.py` |
