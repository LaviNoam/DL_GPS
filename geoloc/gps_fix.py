"""Corrected GPS positions for training photos (experiment 15). The training notebooks import this file.

While its owner walks, a Samsung phone finds its position only now and then, and writes the last one into every photo taken
in between. Experiments 9 to 14 leave those photos out of training. Experiment 15 moves them to the straight line between
the phone's own positions before and after them. A position that jumped, for example under a roof, is never used.

Only training photos are corrected. Errors are always measured at the recorded positions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

SLOW_GPS_PHONES = "Galaxy"  # only phones with this in their name are corrected
GPS_DELAY_S = 10  # a position of these phones is already this old when it first appears in a photo
MAX_GAP_S = 75  # no correction if the positions before and after are further apart in time than this
MAX_WALK_M_S = 2.0  # a position jumped if it is further away than a person walks in that time ...
GPS_NOISE_M = 10.0  # ... plus the usual error of a phone's GPS (metres)


def gps_jumps(en: np.ndarray, seconds: np.ndarray, speed: float = MAX_WALK_M_S, noise: float = GPS_NOISE_M) -> np.ndarray:
    """Mark the photos of one walk whose position jumped.

    en = (east, north) metres and seconds = capture times of one phone's photos, in order of time.
    Between two positions a person covers at most speed * time + noise metres. The longest series of positions
    that respects this is taken as the real walk, and every photo outside it is marked. A position that several
    photos in a row repeat counts once.
    """
    en, seconds = np.asarray(en, dtype=np.float64), np.asarray(seconds, dtype=np.float64)
    if len(en) == 0:
        return np.zeros(0, dtype=bool)
    new = first_with_position(en)
    place, t = en[new], seconds[new]
    length = np.ones(len(t), dtype=int)  # of the longest possible walk that ends at each position
    previous = np.full(len(t), -1)  # the position before it on that walk
    for j in range(1, len(t)):
        reachable = np.linalg.norm(place[:j] - place[j], axis=1) <= speed * (t[j] - t[:j]) + noise
        if reachable.any():
            longest = length[:j][reachable].max()
            previous[j] = np.flatnonzero(reachable & (length[:j] == longest))[-1]
            length[j] = longest + 1
    walked = np.zeros(len(t), dtype=bool)
    j = np.flatnonzero(length == length.max())[-1]
    while j >= 0:
        walked[j] = True
        j = previous[j]
    return ~walked[np.cumsum(new) - 1]


def first_with_position(en: np.ndarray) -> np.ndarray:
    """Mark the photos where the phone had just written a new position. The photos after them repeat it."""
    return np.r_[True, (np.diff(en, axis=0) != 0).any(axis=1)]


def positions_on_walk(en: np.ndarray, seconds: np.ndarray, trusted: np.ndarray, delay: float = GPS_DELAY_S,
                      max_gap: float = MAX_GAP_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the photos of one walk were probably taken: on a straight line, at a steady pace, between trusted positions.

    en, seconds = as in gps_jumps. trusted = photos with a new position that didn't jump.
    Returns the positions, and the numbers of the photos that the positions before and after come from. A photo before the
    first or after the last trusted position, or between two that are more than max_gap seconds apart, gets NaN and -1.
    """
    en, seconds = np.asarray(en, dtype=np.float64), np.asarray(seconds, dtype=np.float64)
    place, before, after = np.full((len(en), 2), np.nan), np.full(len(en), -1), np.full(len(en), -1)
    there, first = np.unique(seconds[trusted] - delay, return_index=True)  # when the phone was at each trusted position
    source = np.flatnonzero(trusted)[first]
    b = np.searchsorted(there, seconds, side="right")
    known = np.flatnonzero((b > 0) & (b < len(there)))
    known = known[there[b[known]] - there[b[known] - 1] <= max_gap]
    b = b[known]
    start = np.maximum(there[b - 1], seconds.min(initial=np.inf))  # nobody walked before the first photo
    share = (seconds[known] - start) / (there[b] - start)
    before[known], after[known] = source[b - 1], source[b]
    place[known] = en[before[known]] + share[:, None] * (en[after[known]] - en[before[known]])
    return place, before, after


def correct_positions(en: np.ndarray, when, phone, visit, old: np.ndarray) -> pd.DataFrame:
    """Compare every photo with the other photos of its phone on the same visit. One row per photo, in the given order:

    jumped         its recorded position can't be right
    corrected      its recorded position is old or jumped, and there is a better one
    east, north    where it was probably taken, or NaN. Phones that aren't corrected have no such position
    before, after  the row numbers of the two photos that this position comes from, or -1
    """
    en, t = np.asarray(en, dtype=np.float64), pd.Series(when).to_numpy()
    n = len(en)
    jumped, place = np.zeros(n, dtype=bool), np.full((n, 2), np.nan)
    before, after = np.full(n, -1), np.full(n, -1)
    walks = pd.DataFrame({"phone": np.asarray(phone), "visit": np.asarray(visit)}).groupby(["phone", "visit"]).indices
    for (name, _), rows in walks.items():
        rows = rows[np.argsort(t[rows], kind="stable")]
        seconds = (t[rows] - t[rows[0]]) / np.timedelta64(1, "s")
        jumped[rows] = gps_jumps(en[rows], seconds)
        if SLOW_GPS_PHONES in name:
            trusted = first_with_position(en[rows]) & ~jumped[rows]
            place[rows], a, b = positions_on_walk(en[rows], seconds, trusted)
            known = a >= 0
            before[rows[known]], after[rows[known]] = rows[a[known]], rows[b[known]]
    corrected = (np.asarray(old, dtype=bool) | jumped) & (before >= 0)
    return pd.DataFrame({"jumped": jumped, "corrected": corrected, "east": place[:, 0], "north": place[:, 1],
                         "before": before, "after": after})


# --- Photos of the same view ---
# A corrected position can still be some metres wrong, so distance alone can't tell whether a training photo shows the same
# view as a held-out one. Such a photo would make the held-out one too easy, so the photos themselves are compared.


def view_points(path) -> tuple[np.ndarray, np.ndarray | None]:
    """Up to 1,000 distinctive points of a photo (SIFT): where they are, and what their surroundings look like."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    points, looks = cv2.SIFT_create(1000).detectAndCompute(image, None)
    return np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2), looks


def same_view(a: tuple, b: tuple) -> bool:
    """Do two photos show the same view? a, b = their view_points.

    At least 15 points must have a clear match in the other photo, and lie there where one common change of viewpoint puts them.
    """
    (where_a, looks_a), (where_b, looks_b) = a, b
    if min(len(where_a), len(where_b)) < 8:
        return False
    nearest = cv2.BFMatcher().knnMatch(looks_a, looks_b, k=2)
    clear = [m[0] for m in nearest if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(clear) < 15:
        return False
    change, fits = cv2.findHomography(where_a[[m.queryIdx for m in clear]], where_b[[m.trainIdx for m in clear]], cv2.RANSAC, 8)
    if change is None:
        return False
    scale = np.sqrt(abs(np.linalg.det(change[:2, :2])))
    return bool(fits.sum() >= 15 and 0.5 < scale < 2)


def look_alikes(photos, others, features: np.ndarray, visit: np.ndarray, block: np.ndarray, paths: list) -> np.ndarray:
    """Pairs (photo, other) of row numbers that show the same view on the same visit.

    features, visit, block and paths describe all photos; photos and others are the row numbers to compare. Matching points
    is slow, so every photo is compared only with the 20 others whose features are most similar. Photos of one block are
    skipped, because a block is never divided between training and validation.
    """
    photos, others = np.asarray(photos, dtype=int), np.asarray(others, dtype=int)
    x = features / np.linalg.norm(features, axis=1, keepdims=True)
    similar = x[photos] @ x[others].T
    similar[(visit[photos][:, None] != visit[others][None]) | (block[photos][:, None] == block[others][None])] = -1
    pairs = [(photos[i], others[k]) for i, s in enumerate(similar) for k in np.argsort(-s)[:20] if s[k] > 0.45]
    needed = sorted({row for pair in pairs for row in pair})
    cv2.setNumThreads(1)  # one photo per thread is faster than many threads per photo
    with ThreadPoolExecutor() as pool:
        points = dict(zip(needed, pool.map(lambda row: view_points(paths[row]), needed)))
        same = list(pool.map(lambda pair: same_view(points[pair[0]], points[pair[1]]), pairs))
    return np.array([pair for pair, yes in zip(pairs, same) if yes], dtype=int).reshape(-1, 2)
