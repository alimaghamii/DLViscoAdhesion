"""Rebuild Figure 5c on the square paper canvas from its published SVG data.

The original paper model is not required: the two series below are recovered
from the vector coordinates in the previously published ``figure_5c.svg``.
The round-trip assertion protects against transcription or transform errors.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "figures" / "generated" / "figure_5c.png"

# Original SVG axis transform. Major ticks establish x={0.1,1,10,100,1000}
# and y={1,10}; SVG y coordinates increase downwards.
X_ZERO, X_DECADE = 163.602804, 104.118598
Y_ONE, Y_DECADE = 99.204917, 76.069469

PB_XY_SVG = np.array([
    [59.484206, 96.403667], [81.403911, 94.584635],
    [103.323615, 91.937424], [125.243320, 88.406012],
    [147.163025, 84.055548], [169.082730, 79.028486],
    [191.002435, 73.496499], [212.922140, 67.633928],
    [234.841845, 61.610028], [256.761550, 55.590694],
    [278.681254, 49.742770], [300.600959, 44.236287],
    [322.520664, 39.240380], [344.440369, 34.908642],
    [366.360074, 31.352491], [388.279779, 28.610208],
    [410.199484, 26.630652], [432.119188, 25.288643],
    [454.038893, 24.426240], [475.958598, 23.894429],
])

M1_XY_SVG = np.array([
    [59.484206, 98.761119], [103.323615, 90.784209],
    [147.163025, 82.278841], [191.002435, 72.816612],
    [234.841845, 61.750050], [300.600959, 47.180876],
    [344.440369, 42.165469], [388.279779, 21.496957],
    [432.119188, 23.033475], [475.958598, 20.187610],
])


def svg_to_data(points):
    x = np.power(10.0, (points[:, 0] - X_ZERO) / X_DECADE)
    y = np.power(10.0, (Y_ONE - points[:, 1]) / Y_DECADE)
    return x, y


def data_to_svg(x, y):
    px = X_ZERO + X_DECADE * np.log10(x)
    py = Y_ONE - Y_DECADE * np.log10(y)
    return np.column_stack([px, py])


def main():
    pb_x, pb_y = svg_to_data(PB_XY_SVG)
    m1_x, m1_y = svg_to_data(M1_XY_SVG)
    assert np.allclose(data_to_svg(pb_x, pb_y), PB_XY_SVG, atol=1e-6)
    assert np.allclose(data_to_svg(m1_x, m1_y), M1_XY_SVG, atol=1e-6)

    apply_paper_style(plt)
    fig, ax = plt.subplots(figsize=figure_size("figure_5c"))
    ax.plot(pb_x, pb_y, color="black", linewidth=3.0, solid_capstyle="butt")
    ax.scatter(m1_x, m1_y, marker="^", s=62, color="#1f77b4",
               edgecolors="black", linewidths=0.35, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.09, 1100.0)
    ax.set_ylim(0.83, 14.2)
    ax.set_xlabel(r"Unloading rate $\widehat{v}_U$")
    ax.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
    ax.text(0.06, 0.95, "(c)", transform=ax.transAxes, ha="left", va="top",
            fontsize=STYLE["panel_label"], fontweight="normal")
    handles = [
        Line2D([], [], color="black", linewidth=3, label="Persson & Brener [25]"),
        Line2D([], [], linestyle="none", marker="^", markersize=6.5,
               markerfacecolor="#1f77b4", markeredgecolor="black",
               markeredgewidth=0.35, label="M1 Concat"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    save_panel(fig, OUTPUT, "figure_5c")
    plt.close(fig)
    print(f"[INFO] Saved {OUTPUT} (+ .svg) from published SVG coordinates")


if __name__ == "__main__":
    main()
