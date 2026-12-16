"""Shared matplotlib style: validated categorical order, single-hue ramps, thin marks."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"

# Fixed categorical order (never cycled); slot follows the entity, not its rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TERM_COLORS = {
    "consensus": SERIES[0],
    "appearance": SERIES[1],
    "edge": SERIES[2],
    "physics": SERIES[3],
}
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGE = SERIES[1]

SEQUENTIAL = LinearSegmentedColormap.from_list("crfqa_blue", BLUE_RAMP)
DIVERGING = LinearSegmentedColormap.from_list(
    "crfqa_div", ["#1757ac", "#6aabf1", "#efefef", "#f08a8b", "#c0282a"]
)
# Heat overlay for grey microscopy: transparent -> orange -> deep red, one warm hue family.
HEAT = LinearSegmentedColormap.from_list(
    "crfqa_heat", [(1, 1, 1, 0), (0.96, 0.45, 0.19, 0.55), (0.75, 0.10, 0.10, 0.95)]
)
# FP / FN overlay: FN = blue (missed), FP = orange (extra).
ERROR_CMAP = ListedColormap([(0, 0, 0, 0), (*matplotlib.colors.to_rgb(SERIES[1]), 0.85),
                             (*matplotlib.colors.to_rgb(SERIES[0]), 0.85)])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "font.size": 9,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def image_axis(ax, title: str | None = None) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)


def save(fig, path) -> None:
    fig.savefig(path)
    plt.close(fig)
