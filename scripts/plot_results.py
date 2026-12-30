"""Draw the two figures of results/REPORT.md from results/validation_summary.csv:
mean_error.png (every experiment) and error_by_group.png (best first experiment against the best now).

Usage:
    python scripts/plot_results.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIRST_NEW = 8  # experiments numbered from here on are the improved version
INK, MUTED, OLD, NEW = "#191919", "#666666", "#257de0", "#f47230"


GROUPS = {"day": "Day", "night": "Night", "2 west": "West", "3 centre": "Centre", "4 east": "East",
          "5 far east": "Far east", "Galaxy S24 Ultra": "Galaxy S24 Ultra", "iPhone 16": "iPhone 16",
          "iPhone 18 Pro": "iPhone 18 Pro"}


def finish(ax, title: str, file: str) -> None:
    """The look shared by both figures, then save."""
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f m", padding=5, color=INK, fontsize=10)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=10, labelcolor=MUTED)
    ax.margins(x=0.1)
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.figure.savefig(RESULTS / file, dpi=150, bbox_inches="tight", facecolor="white")
    print("Saved", RESULTS / file)


def main() -> None:
    t = pd.read_csv(RESULTS / "validation_summary.csv").sort_values("mean", ascending=False)
    new = t.experiment.str.split("_").str[0].astype(int) >= FIRST_NEW

    ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.2))[1]
    for mask, color, label in ((~new, OLD, "First experiments (1-7)"), (new, NEW, "Improved version (8 and later)")):
        ax.barh(t.experiment[mask], t["mean"][mask], height=0.62, color=color, label=label)
    ax.set_yticks(range(len(t)), t.experiment)  # keep the sorted order, best at the top
    finish(ax, "Mean validation error (lower is better)", "mean_error.png")

    if new.any():
        before, now = t[~new].iloc[-1], t[new].iloc[-1]  # the lowest error of each version
        groups = [g for g in GROUPS if g in t.columns]
        ax = plt.subplots(figsize=(9, 0.62 * len(groups) + 1.2))[1]
        for row, color, shift in ((before, OLD, -0.2), (now, NEW, 0.2)):
            ax.barh([i + shift for i in range(len(groups))], row[groups].astype(float), height=0.36, color=color,
                    label=row.experiment)
        ax.set_yticks(range(len(groups)), [GROUPS[g] for g in groups])
        ax.invert_yaxis()
        finish(ax, "Mean validation error by time of day, area and phone", "error_by_group.png")


if __name__ == "__main__":
    main()
