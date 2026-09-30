"""
Generate a simple three-panel overview of sequence-modeling layers.

The output replaces the detailed LSTM-cell schematic with compact conceptual
views of: (a) LSTM recurrence, (b) TCN dilated temporal context, and
(c) TimeDistributed Dense mappings.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "generated"
OUT_BASE = OUT_DIR / "sequence_layer_overview"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.0,
    }
)


INK = "#1f1f1f"
MUTED = "#666666"
FRAME = "#202020"
ARROW = "#111111"
BLUE_LIGHT = "#dbe9fb"
BLUE_MID = "#bcd0ef"
BLUE_DARK = "#2d5f9a"
GREEN_LIGHT = "#b8e2b1"
CYAN_LIGHT = "#d7f4f4"
CYAN_MID = "#9ee6e9"
GRAY_LIGHT = "#f6f6f6"


def setup_axis(ax: plt.Axes, panel: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        Rectangle(
            (0.04, 0.08),
            0.92,
            0.82,
            facecolor="white",
            edgecolor=FRAME,
            linewidth=0.9,
            joinstyle="miter",
        )
    )
    ax.text(
        0.92,
        0.845,
        panel,
        ha="right",
        va="center",
        fontsize=11,
        fontstyle="italic",
        color="black",
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    lw: float = 0.75,
    color: str = ARROW,
    ls: str = "solid",
    ms: float = 8.0,
    rad: float = 0.0,
    zorder: int = 4,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    face: str,
    edge: str,
    text_color: str = INK,
    fs: float = 7.2,
    radius: float = 0.022,
    lw: float = 0.75,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.010,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=3,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs, color=text_color, zorder=4)


def circle(
    ax: plt.Axes,
    x: float,
    y: float,
    r: float,
    *,
    face: str = GRAY_LIGHT,
    edge: str = "#909090",
    lw: float = 0.65,
) -> None:
    ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge, linewidth=lw, zorder=3))


def draw_lstm(ax: plt.Axes) -> None:
    setup_axis(ax, "a")
    ax.text(0.50, 0.805, "LSTM layer", ha="center", va="center", fontsize=7.2, color=INK)

    rounded_box(ax, 0.14, 0.36, 0.72, 0.28, "", face=BLUE_LIGHT, edge=BLUE_DARK, radius=0.035, lw=0.75)
    arrow(ax, (0.185, 0.610), (0.815, 0.610), lw=0.55, ms=6.0, zorder=2)
    ax.text(0.210, 0.626, "state", ha="left", va="bottom", fontsize=5.3, color=INK)

    xs = [0.27, 0.50, 0.73]
    labels = ["1", "2", "t"]
    for x, lab in zip(xs, labels):
        rounded_box(
            ax,
            x - 0.075,
            0.455,
            0.15,
            0.105,
            "LSTM\nBlock",
            face=BLUE_DARK,
            edge=BLUE_DARK,
            text_color="white",
            fs=5.9,
            radius=0.012,
        )
        arrow(ax, (x, 0.285), (x, 0.445), lw=0.6, ms=6.5)
        arrow(ax, (x, 0.565), (x, 0.745), lw=0.6, ms=6.5)
        ax.text(x, 0.250, rf"$x_{lab}$", ha="center", va="center", fontsize=7.0)
        ax.text(x, 0.770, rf"$h_{lab}$", ha="center", va="center", fontsize=7.0)

    ax.text(0.615, 0.505, r"$\cdots$", ha="center", va="center", fontsize=9.5, color=MUTED)
    arrow(ax, (0.095, 0.500), (0.135, 0.500), lw=0.55, ms=6.0)
    arrow(ax, (0.865, 0.500), (0.925, 0.500), lw=0.55, ms=6.0)


def draw_tcn_row(ax: plt.Axes, y: float, x0: float, n: int, colors: list[str]) -> list[tuple[float, float]]:
    w = 0.075
    h = 0.080
    centers = []
    for i in range(n):
        x = x0 + i * w
        ax.add_patch(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor=colors[i % len(colors)],
                edgecolor=INK,
                linewidth=0.55,
                joinstyle="miter",
                zorder=3,
            )
        )
        centers.append((x + w / 2, y + h / 2))
    return centers


def draw_tcn(ax: plt.Axes) -> None:
    setup_axis(ax, "b")
    ax.text(0.50, 0.805, "TCN", ha="center", va="center", fontsize=7.2, color=INK)

    bottom = draw_tcn_row(ax, 0.275, 0.275, 6, [BLUE_MID, GREEN_LIGHT, GREEN_LIGHT])
    middle = draw_tcn_row(ax, 0.495, 0.215, 6, [BLUE_MID, BLUE_MID, GREEN_LIGHT])
    top = draw_tcn_row(ax, 0.715, 0.155, 6, [BLUE_MID, BLUE_MID, "#c7ddf0"])

    ax.text(0.180, 0.315, "d=1", ha="right", va="center", fontsize=6.7, color=MUTED)
    ax.text(0.180, 0.535, "d=2", ha="right", va="center", fontsize=6.7, color=MUTED)
    ax.text(0.180, 0.755, "d=4", ha="right", va="center", fontsize=6.7, color=MUTED)

    for source_idx, target_idx in [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4), (5, 4)]:
        arrow(ax, (bottom[source_idx][0], bottom[source_idx][1] + 0.045), (middle[target_idx][0], middle[target_idx][1] - 0.045), lw=0.55, ms=5.8)
    for source_idx, target_idx in [(2, 4), (3, 4), (4, 4)]:
        arrow(ax, (middle[source_idx][0], middle[source_idx][1] + 0.045), (top[target_idx][0], top[target_idx][1] - 0.045), lw=0.55, ms=5.8)


def draw_dense(ax: plt.Axes) -> None:
    setup_axis(ax, "c")
    ax.text(0.50, 0.805, "TimeDistributed Dense", ha="center", va="center", fontsize=7.0, color=INK)
    ax.text(0.50, 0.705, "Dense layer", ha="center", va="center", fontsize=6.0, color="#58b8bf")

    prev_x = 0.205
    dense_x = 0.500
    next_x = 0.805
    prev_y = [0.610, 0.500, 0.390]
    dense_y = [0.640, 0.555, 0.470, 0.385]
    next_y = [0.515]

    rounded_box(ax, 0.135, 0.330, 0.060, 0.340, "", face="white", edge="#b8b8b8", radius=0.014, lw=0.55)
    rounded_box(ax, 0.805, 0.330, 0.060, 0.340, "", face="white", edge="#b8b8b8", radius=0.014, lw=0.55)
    ax.text(0.100, 0.500, "Previous layer", rotation=90, ha="center", va="center", fontsize=4.8, color=MUTED)
    ax.text(0.900, 0.500, "Next layer", rotation=90, ha="center", va="center", fontsize=4.8, color=MUTED)

    for y in prev_y:
        circle(ax, prev_x, y, 0.021, face=GRAY_LIGHT, edge="#b8b8b8")
    for y in dense_y:
        circle(ax, dense_x, y, 0.021, face=CYAN_MID, edge="#318a91")
    for y in next_y:
        circle(ax, next_x, y, 0.021, face=GRAY_LIGHT, edge="#b8b8b8")

    for i, py in enumerate(prev_y):
        for j, dy in enumerate(dense_y):
            style = (0, (2, 3)) if (i + j) % 3 == 0 else "solid"
            color = "#8a8a8a" if style != "solid" else ARROW
            ax.plot([prev_x + 0.024, dense_x - 0.024], [py, dy], color=color, linewidth=0.45, linestyle=style, zorder=2)
    for dy in dense_y:
        ax.plot([dense_x + 0.024, next_x - 0.024], [dy, next_y[0]], color="#c8c8c8", linewidth=0.42, zorder=2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.05), constrained_layout=False)

    draw_lstm(axes[0])
    draw_tcn(axes[1])
    draw_dense(axes[2])

    fig.subplots_adjust(left=0.006, right=0.994, top=0.990, bottom=0.025, wspace=0.045)
    fig.savefig(OUT_BASE.with_suffix(".svg"), transparent=False)
    fig.savefig(OUT_BASE.with_suffix(".pdf"), transparent=False)
    fig.savefig(OUT_BASE.with_suffix(".png"), dpi=600, transparent=False)
    plt.close(fig)
    print(f"Wrote {OUT_BASE}.svg, .pdf, and .png")


if __name__ == "__main__":
    main()
