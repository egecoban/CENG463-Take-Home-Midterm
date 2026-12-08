"""Shared matplotlib style for report figures (static PDF + PNG).

Palette: the reference categorical order (8 slots, light mode); validated for slots 1-3, the
only ones used so far (re-validate before using more). Slots are
assigned to entities in fixed order and never cycled. Text uses neutral inks, not series colours.
Validated with the dataviz skill's validator (all checks pass; contrast WARN for orange/aqua ->
figures always carry a legend or direct labels and the numbers are also saved as tables).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "legend.frameon": False, "pdf.fonttype": 42,
    })


def save(fig, name: str) -> None:
    fig.savefig(config.FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(config.FIGURES / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
