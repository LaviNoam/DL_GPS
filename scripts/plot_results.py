"""Draw results/mean_error.png from results/validation_summary.csv.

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


def main() -> None:
    t = pd.read_csv(RESULTS / "validation_summary.csv").sort_values("mean", ascending=False)
    new = t.experiment.str.split("_").str[0].astype(int) >= FIRST_NEW
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.2))
    for mask, color, label in ((~new, OLD, "First experiments (1-7)"), (new, NEW, "Improved version (8-10)")):
        ax.barh(t.experiment[mask], t["mean"][mask], height=0.62, color=color, label=label)
    ax.set_yticks(range(len(t)), t.experiment)  # keep the sorted order, best at the top
    for bar_group in ax.containers:
        ax.bar_label(bar_group, fmt="%.1f m", padding=5, color=INK, fontsize=10)
    ax.set_title("Mean validation error (lower is better)", loc="left", color=INK, fontsize=12, pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=10, labelcolor=MUTED)
    ax.set_xlim(0, t["mean"].max() * 1.1)
    ax.xaxis.set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    fig.savefig(RESULTS / "mean_error.png", dpi=150, bbox_inches="tight", facecolor="white")
    print("Saved", RESULTS / "mean_error.png")


if __name__ == "__main__":
    main()
