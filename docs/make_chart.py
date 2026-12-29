"""Draw docs/results.png from docs/results.json.   python docs/make_chart.py   (needs matplotlib)

One pair of bars per kind of region: version 1 (grey) and version 2 (blue), AP50 on the same never-seen sheets.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

HERE = Path(__file__).resolve().parent
BLUE, GREY = "#257de0", "#9c9c9c"
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"drawing": "Drawing", "legend": "Legend", "notes": "Notes", "table": "Table",
         "title_block": "Title block", "abbreviation": "Abbreviations"}


def bar(ax, x, h, w, colour):
    """A bar with rounded top corners that stands on the baseline."""
    ry, rx = min(0.012, h / 2), 0.018
    P = MplPath
    ax.add_patch(PathPatch(P(
        [(x, 0), (x, h - ry), (x, h), (x + rx, h), (x + w - rx, h), (x + w, h), (x + w, h - ry), (x + w, 0), (x, 0)],
        [P.MOVETO, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CURVE3, P.CURVE3, P.LINETO, P.CLOSEPOLY]),
        fc=colour, ec="none", zorder=3))


def main():
    d = json.loads((HERE / "results.json").read_text())
    old, new = d["version_1"], d["version_2"]
    order = ["all"] + sorted(NAMES, key=lambda c: -new["ap50"][c])
    fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=200)
    fig.patch.set_facecolor("white")
    w = 0.36
    for i, c in enumerate(order):
        x = i + (0.35 if i else 0)                       # a gap after the overall pair
        a, b = (old["map50"], new["map50"]) if c == "all" else (old["ap50"][c], new["ap50"][c])
        bar(ax, x - w - 0.015, a, w, GREY)
        bar(ax, x + 0.015, b, w, BLUE)
        ax.text(x - w / 2 - 0.015, a + 0.02, f"{a:.2f}", ha="center", va="bottom", color=SOFT, fontsize=9.5)
        ax.text(x + w / 2 + 0.015, b + 0.02, f"{b:.2f}", ha="center", va="bottom", color=INK, fontsize=10.5,
                fontweight="bold")
        n = sum(d["answer_boxes"].values()) if c == "all" else d["answer_boxes"][c]
        ax.text(x, -0.045, "All six" if c == "all" else NAMES[c], ha="center", va="top", color=INK, fontsize=10.5,
                fontweight="bold" if c == "all" else "normal")
        ax.text(x, -0.115, f"{n:,} boxes", ha="center", va="top", color=SOFT, fontsize=8.5)
    ax.set_xlim(-0.6, len(order) - 0.05)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", colors=SOFT, length=0, labelsize=9)
    ax.set_xticks([])
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_ylabel("AP50", color=SOFT, fontsize=9.5)
    fig.text(0.075, 0.955, f"Same {d['sheets']} sheets, {d['projects']} projects neither version saw",
             color=INK, fontsize=12.5, fontweight="bold", va="top")
    for x, colour, t in ((0.075, GREY, "Version 1"), (0.185, BLUE, "Version 2")):
        fig.patches.append(plt.Rectangle((x, 0.862), 0.012, 0.024, transform=fig.transFigure, fc=colour, ec="none"))
        fig.text(x + 0.018, 0.874, t, color=INK, fontsize=10, va="center")
    fig.subplots_adjust(left=0.075, right=0.99, top=0.83, bottom=0.13)
    fig.savefig(HERE / "results.png", facecolor="white")
    print("wrote", HERE / "results.png")


if __name__ == "__main__":
    main()
