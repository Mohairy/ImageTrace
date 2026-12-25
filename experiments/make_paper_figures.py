"""Draw the three charts used in the paper from the published result tables.

    python experiments/make_paper_figures.py
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = Path("results/metrics")
NAMES = {"phash": "pHash", "sscd_exact": "SSCD exact", "sscd_lsh": "Spark LSH"}
COLORS = {"phash": "#2a78d6", "sscd_exact": "#eb6834", "sscd_lsh": "#1baf7a"}
MARKERS = {"phash": "o", "sscd_exact": "s", "sscd_lsh": "^"}
EDITS = {"crop": "Crop", "resize": "Resize", "rotate": "Rotate", "jpeg": "JPEG"}


def read_rows(name):
    with (METRICS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=400)
    plt.close(figure)


def draw_recall(rows, output):
    figure, axis = plt.subplots(figsize=(3.6, 2.35))
    recall = {(row["method"], row["transformation"]): float(row["recall_at_5"]) for row in rows}
    for index, method in enumerate(NAMES):
        values = [recall[method, edit] for edit in EDITS]
        bars = axis.bar(np.arange(len(EDITS)) + (index - 1) * 0.27, values, 0.25,
                        label=NAMES[method], color=COLORS[method])
        labels = ["1" if value == 1 else f"{value:.2f}" for value in values]
        axis.bar_label(bars, labels, fontsize=6.5, padding=1)
    axis.set_xticks(np.arange(len(EDITS)), list(EDITS.values()))
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Recall@5")
    axis.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                columnspacing=1.2)
    save(figure, output / "recall_by_transformation.png")


def draw_scalability(rows, output):
    figure, axis = plt.subplots(figsize=(3.7, 2.55))
    for method in NAMES:
        points = sorted((int(row["reference_size"]) / 1000, float(row["median_search_seconds"]))
                        for row in rows if row["method"] == method)
        axis.plot(*zip(*points), marker=MARKERS[method], label=NAMES[method],
                  color=COLORS[method])
    axis.set_yscale("log")
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xlabel("Reference images (thousands)")
    axis.set_ylabel("Median search time (s, log scale)")
    axis.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                columnspacing=1.2)
    save(figure, output / "search_scalability.png")


def draw_confusion(rows, output):
    totals = {row["method"]: row for row in rows if row["transformation"] == "all"}
    figure, axes = plt.subplots(1, 3, figsize=(4.9, 1.75), sharey=True)
    for axis, method in zip(axes, NAMES):
        row = totals[method]
        counts = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        axis.imshow(counts, cmap="Blues", vmin=0, vmax=1000, aspect="auto")
        for (y, x), count in np.ndenumerate(counts):
            axis.text(x, y, f"{count:,}", ha="center", va="center", fontsize=9,
                      color="white" if count > 500 else "black")
        axis.set_xticks([0, 1], ["No match", "Match"])
        axis.set_yticks([0, 1], ["No match", "Match"])
        axis.set_title(NAMES[method], fontsize=9)
        axis.set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    save(figure, output / "confusion_matrices.png")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")
    target.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.fontsize": 7.5})
    accuracy = read_rows("accuracy.csv")
    draw_recall(accuracy, target)
    draw_scalability(read_rows("scalability_summary.csv"), target)
    draw_confusion(accuracy, target)
    print(f"Wrote three charts to {target}")
