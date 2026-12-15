"""Draw the CKA grids written by cka_grid.py.

One heatmap per question group on a shared scale, and a fifth for same-wrong minus
different-wrong on its own scale centred at zero. Rows are the first model's layers,
columns the second model's. Writes <path>_<version>.png next to the input.

Usage:
    python scripts/cka_figure.py results/cka/gemma_qwen2.5_plurality --version adjusted
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TITLES = {"both_correct": "Both correct", "same_wrong": "Same wrong answer",
          "different_wrong": "Different wrong answers", "one_correct": "One correct"}
INK, SECONDARY, AXIS = "#191919", "#666666", "#c2c2c2"
# One hue from light to dark for how similar; two hues around a grey midpoint for which group is higher.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("path", type=Path, help="output path of cka_grid.py, without extension")
    parser.add_argument("--version", choices=["adjusted", "plain"], default="adjusted")
    args = parser.parse_args()

    grids = np.load(f"{args.path}.npz")
    report = json.loads(Path(f"{args.path}.json").read_text())
    names = [m.split("/")[-1] for m in report["models"]]
    difference = grids[f"{args.version}_difference"]
    la, lb = difference.shape
    extent = (0.5, lb + 0.5, 0.5, la + 0.5)   # cell (i, j) is drawn at layer (i + 1, j + 1)
    limit = float(np.ceil(np.abs(difference).max() * 20) / 20)

    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.edgecolor": AXIS,
                         "axes.linewidth": 0.6, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
                         "axes.labelcolor": SECONDARY, "text.color": INK})
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.9), constrained_layout=True)
    for ax, group in zip(axes, TITLES):
        shared = ax.imshow(grids[f"{args.version}_{group}"], origin="lower", extent=extent, aspect="auto",
                           cmap=SEQUENTIAL, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(TITLES[group], fontsize=9)
    delta = axes[4].imshow(difference, origin="lower", extent=extent, aspect="auto", cmap=DIVERGING,
                           vmin=-limit, vmax=limit, interpolation="nearest")
    axes[4].set_title("Same wrong minus different wrong", fontsize=9)
    for ax in axes:
        ax.set_xlabel(f"{names[1]} layer")
        ax.set_xticks([t for t in (1, 10, 20, 30) if t <= lb])
        ax.set_yticks([t for t in (1, 10, 20, 30) if t <= la])
        ax.tick_params(length=2, width=0.6)
    axes[0].set_ylabel(f"{names[0]} layer")
    for image, group_axes, label in ((shared, axes[:4], "Linear CKA"), (delta, axes[4:], "Difference in CKA")):
        bar = fig.colorbar(image, ax=group_axes, fraction=0.05, pad=0.02)
        bar.set_label(label)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=2, width=0.6)

    out = f"{args.path}_{args.version}.png"
    fig.savefig(out, dpi=200, facecolor="#ffffff")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
