"""Image-quality measures used to screen the raw photos."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ANALYSIS_LONG_SIDE = 1024  # sharpness and brightness: every photo at the same scale so scores compare

# The blur check looks at the photo at the size the model sees, so it judges what the model has to work with.
BLUR_LONG_SIDE = 640
TILE = 80                   # pixels
MIN_TILE_CONTRAST = 25      # flatter tiles (sky, plain walls, darkness) are skipped
EDGE_SHARPNESS_MIN = 0.16   # calibrated by eye on our own photos (see README, "Quality check")

# Photos that were looked at one by one: name, decision. "blurry" photos are left out everywhere. "light" (slightly
# blurry) and "fine" photos stay, whatever their score.
DECISIONS_FILE = Path(__file__).resolve().parents[1] / "results" / "blur_decisions.csv"


def load_decisions(path: str | Path = DECISIONS_FILE) -> dict[str, str]:
    """{photo name: "blurry", "light" or "fine"} for the photos that were checked by eye."""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["name"]: r["decision"] for r in csv.DictReader(f)}


def to_gray(image: Image.Image, long_side: int = ANALYSIS_LONG_SIDE) -> np.ndarray:
    """Greyscale float array, resized so the long side is `long_side` pixels."""
    gray = image.convert("L")
    scale = long_side / max(gray.size)
    if scale != 1.0:
        size = (max(1, round(gray.width * scale)), max(1, round(gray.height * scale)))
        gray = gray.resize(size, Image.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def laplacian(gray: np.ndarray) -> np.ndarray:
    """4-neighbour Laplacian (valid region only)."""
    return (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1])


def sharpness(gray: np.ndarray, grid: int = 4, percentile: float = 90.0) -> dict:
    """Variance of the Laplacian, for the whole image and its sharpest tiles.

    Kept for reference only: it mixes blur with content (a plain wall scores
    low even when perfectly sharp), so it is not used to reject photos.
    """
    lap = laplacian(gray)
    h, w = lap.shape
    tiles = [lap[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid].var()
             for i in range(grid) for j in range(grid)]
    return {
        "sharpness": float(np.percentile(tiles, percentile)),
        "sharpness_global": float(lap.var()),
    }


def _smooth(a: np.ndarray) -> np.ndarray:
    """Gaussian blur with sigma 1: removes the grain of night photos, which would look like fine detail."""
    k = np.exp(-np.arange(-4, 5) ** 2 / 2.0)
    k /= k.sum()
    for axis in (0, 1):
        pad = np.pad(a, [(4, 4) if i == axis else (0, 0) for i in (0, 1)], mode="reflect")
        n = a.shape[axis]
        a = sum(w * np.take(pad, range(i, i + n), axis=axis) for i, w in enumerate(k))
    return a


def blur_metrics(image: Image.Image) -> dict:
    """How sharp the edges are in the photo's worst direction.

    A sharp edge changes from dark to light within a few pixels. Blur spreads the same change over many pixels, and
    camera shake does it in one direction only. For every tile and each of eight directions we divide the steepest
    change of brightness by the full dark-to-light range nearby. This doesn't depend on how bright the photo is.

    edge_sharpness  the 75th percentile over the tiles, in the direction where it is lowest
    blur_score      edge_sharpness / EDGE_SHARPNESS_MIN. Below 1.0 the photo counts as blurry.
    textured_tiles  tiles with enough contrast to judge. If there are none, the scores are NaN.
    """
    g = _smooth(to_gray(image, BLUR_LONG_SIDE))
    grey = Image.fromarray(g.clip(0, 255).round().astype(np.uint8))
    span = np.asarray(grey.filter(ImageFilter.MaxFilter(9)), float) - np.asarray(grey.filter(ImageFilter.MinFilter(9)), float)
    p = np.pad(g, 1, mode="reflect")
    row, col = p[:-2] + 2 * p[1:-1] + p[2:], p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    dx, dy = (row[:, 2:] - row[:, :-2]) / 8, (col[2:] - col[:-2]) / 8  # Sobel

    tiles = [np.s_[y : y + TILE, x : x + TILE]
             for y in range(0, g.shape[0] - TILE + 1, TILE) for x in range(0, g.shape[1] - TILE + 1, TILE)]
    tiles = [t for t in tiles if span[t].max() >= MIN_TILE_CONTRAST]
    if not tiles:
        return {"edge_sharpness": float("nan"), "blur_score": float("nan"), "textured_tiles": 0}
    worst = min(
        np.percentile([np.percentile(slope[t], 99.5) / span[t].max() for t in tiles], 75)
        for slope in (np.abs(np.cos(a) * dx + np.sin(a) * dy) for a in np.arange(8) * np.pi / 8))
    return {"edge_sharpness": float(worst), "blur_score": float(worst / EDGE_SHARPNESS_MIN), "textured_tiles": len(tiles)}


def brightness(gray: np.ndarray) -> float:
    """Mean grey level in [0, 255]; low values suggest a night photo."""
    return float(gray.mean())
