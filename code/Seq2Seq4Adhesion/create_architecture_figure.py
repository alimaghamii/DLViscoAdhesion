"""
Create a publication-quality three-panel neural-network architecture figure.

Outputs:
    figures/generated/architecture_figure.svg
    figures/generated/architecture_figure.pdf
    figures/generated/architecture_figure.png

The script is intentionally modular: edit COLORS, LABELS, and PANEL_SETTINGS to
adjust the visual style, labels, or layer counts without changing the drawing
logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "generated"
OUT_BASE = OUT_DIR / "architecture_figure"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.0,
    }
)


COLORS = {
    "ink": "#1f1f1f",
    "muted": "#666666",
    "outline": "#b8b8b8",
    "panel": "#d0d0d0",
    "arrow": "#111111",
    "lstm_fill": "#dceafe",
    "lstm_edge": "#3c6ea8",
    "lstm_cell": "#376aa3",
    "tcn_blue": "#bed0ec",
    "tcn_green": "#b9dfb2",
    "tcn_pale": "#cfe1ef",
    "dense_fill": "#aee8eb",
    "dense_edge": "#3d8c92",
    "dense_gray": "#f7f7f7",
    "dense_line": "#cfcfcf",
}


LABELS = {
    "lstm_title": "LSTM module",
    "tcn_title": "TCN module",
    "dense_title": "Dense module",
    "tcn_label": "Dilated causal convolution",
    "residual_label": "Residual block",
    "dense_layer": "Dense layer",
    "dense_output": "Dense output",
}


PANEL_SETTINGS = {
    "lstm_cells": 3,
    "tcn_cells": 8,
    "dense_prev": 4,
    "dense_units": 4,
    "dense_out": 1,
}


@dataclass(frozen=True)
class PanelBox:
    x0: float = 0.035
    y0: float = 0.075
    w: float = 0.93
    h: float = 0.84


def setup_panel(ax: plt.Axes, label: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    box = PanelBox()
    ax.add_patch(
        Rectangle(
            (box.x0, box.y0),
            box.w,
            box.h,
            facecolor="white",
            edgecolor=COLORS["panel"],
            linewidth=0.9,
            joinstyle="miter",
            zorder=0,
        )
    )
    ax.text(
        box.x0 + box.w - 0.035,
        box.y0 + box.h - 0.040,
        label,
        ha="right",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="black",
        zorder=6,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str | None = None,
    lw: float = 0.7,
    ms: float = 7.5,
    ls: str = "solid",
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
            color=color or COLORS["arrow"],
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=zorder,
        )
    )


def rounded_rect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    label: str = "",
    face: str = "white",
    edge: str | None = None,
    text_color: str | None = None,
    fs: float = 7.0,
    radius: float = 0.018,
    lw: float = 0.75,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.010,rounding_size={radius}",
            facecolor=face,
            edgecolor=edge or COLORS["outline"],
            linewidth=lw,
            zorder=zorder,
        )
    )
    if label:
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=fs,
            color=text_color or COLORS["ink"],
            zorder=zorder + 1,
        )


def draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    *,
    r: float = 0.018,
    face: str = "white",
    edge: str | None = None,
    lw: float = 0.65,
    zorder: int = 3,
) -> None:
    ax.add_patch(
        Circle(
            (x, y),
            r,
            facecolor=face,
            edgecolor=edge or COLORS["outline"],
            linewidth=lw,
            zorder=zorder,
        )
    )


def draw_lstm_panel(ax: plt.Axes) -> None:
    setup_panel(ax, "a")
    ax.text(0.50, 0.820, LABELS["lstm_title"], ha="center", va="center", fontsize=7.4, color=COLORS["ink"])

    rounded_rect(
        ax,
        0.155,
        0.385,
        0.675,
        0.250,
        face=COLORS["lstm_fill"],
        edge=COLORS["lstm_edge"],
        radius=0.032,
        lw=0.8,
    )

    x_positions = [0.290, 0.500, 0.710]
    input_labels = [r"$x_1$", r"$x_2$", r"$x_T$"]
    hidden_labels = [r"$h_1$", r"$h_2$", r"$h_T$"]

    for x, x_label, h_label in zip(x_positions, input_labels, hidden_labels):
        rounded_rect(
            ax,
            x - 0.065,
            0.465,
            0.130,
            0.090,
            label="LSTM\ncell",
            face=COLORS["lstm_cell"],
            edge=COLORS["lstm_cell"],
            text_color="white",
            fs=5.7,
            radius=0.012,
            lw=0.7,
        )
        arrow(ax, (x, 0.300), (x, 0.455), lw=0.55, ms=6.5)
        arrow(ax, (x, 0.560), (x, 0.735), lw=0.55, ms=6.5)
        ax.text(x, 0.270, x_label, ha="center", va="top", fontsize=7.2, color=COLORS["ink"])
        ax.text(x, 0.755, h_label, ha="center", va="bottom", fontsize=7.2, color=COLORS["ink"])

    ax.text(0.605, 0.510, r"$\cdots$", ha="center", va="center", fontsize=9.0, color=COLORS["muted"])

    arrow(ax, (0.085, 0.510), (0.150, 0.510), lw=0.6, ms=6.5)
    ax.text(0.077, 0.550, "initial\nstate", ha="center", va="bottom", fontsize=5.8, color=COLORS["ink"])

    for left, right in zip(x_positions[:-1], x_positions[1:]):
        arrow(ax, (left + 0.068, 0.510), (right - 0.068, 0.510), lw=0.6, ms=6.5)

    arrow(ax, (0.775, 0.510), (0.918, 0.510), lw=0.6, ms=6.5)
    ax.text(0.890, 0.555, "updated\nstate/output", ha="center", va="bottom", fontsize=5.2, color=COLORS["ink"])


def feature_map(
    ax: plt.Axes,
    *,
    x0: float,
    y: float,
    n_cells: int,
    cell_w: float = 0.055,
    cell_h: float = 0.075,
    colors: tuple[str, ...] = (),
) -> list[tuple[float, float]]:
    centers: list[tuple[float, float]] = []
    palette = colors or (COLORS["tcn_blue"], COLORS["tcn_green"])
    for idx in range(n_cells):
        x = x0 + idx * cell_w
        ax.add_patch(
            Rectangle(
                (x, y),
                cell_w,
                cell_h,
                facecolor=palette[idx % len(palette)],
                edgecolor=COLORS["ink"],
                linewidth=0.45,
                joinstyle="miter",
                zorder=3,
            )
        )
        centers.append((x + cell_w / 2, y + cell_h / 2))
    return centers


def draw_tcn_panel(ax: plt.Axes) -> None:
    setup_panel(ax, "b")
    ax.text(0.50, 0.820, LABELS["tcn_title"], ha="center", va="center", fontsize=7.4, color=COLORS["ink"])
    ax.text(0.745, 0.630, LABELS["tcn_label"], ha="center", va="center", fontsize=5.2, color=COLORS["muted"])

    bottom = feature_map(
        ax,
        x0=0.270,
        y=0.235,
        n_cells=PANEL_SETTINGS["tcn_cells"],
        colors=(COLORS["tcn_blue"], COLORS["tcn_green"], COLORS["tcn_green"], COLORS["tcn_pale"]),
    )
    middle = feature_map(
        ax,
        x0=0.315,
        y=0.455,
        n_cells=6,
        colors=(COLORS["tcn_blue"], COLORS["tcn_green"], COLORS["tcn_green"]),
    )
    top = feature_map(
        ax,
        x0=0.365,
        y=0.675,
        n_cells=5,
        colors=(COLORS["tcn_blue"], COLORS["tcn_pale"]),
    )

    ax.text(0.218, 0.272, "input time steps", ha="right", va="center", fontsize=5.8, color=COLORS["muted"])
    ax.text(0.262, 0.492, "d=2", ha="right", va="center", fontsize=6.2, color=COLORS["muted"])
    ax.text(0.315, 0.712, "d=4", ha="right", va="center", fontsize=6.2, color=COLORS["muted"])
    ax.text(0.815, 0.505, LABELS["residual_label"], ha="center", va="center", fontsize=5.0, color=COLORS["muted"])

    for s_idx, m_idx in [(2, 2), (3, 2), (4, 3), (5, 3), (6, 4)]:
        arrow(
            ax,
            (bottom[s_idx][0], bottom[s_idx][1] + 0.043),
            (middle[m_idx][0], middle[m_idx][1] - 0.043),
            lw=0.45,
            ms=5.6,
        )

    for m_idx, t_idx in [(1, 3), (2, 3), (3, 3), (4, 3)]:
        arrow(
            ax,
            (middle[m_idx][0], middle[m_idx][1] + 0.043),
            (top[t_idx][0], top[t_idx][1] - 0.043),
            lw=0.45,
            ms=5.6,
        )

    arrow(ax, (bottom[1][0], bottom[1][1] + 0.035), (top[4][0], top[4][1] - 0.035), lw=0.45, ms=5.6, ls=(0, (2, 3)))


def draw_dense_panel(ax: plt.Axes) -> None:
    setup_panel(ax, "c")
    ax.text(0.50, 0.820, LABELS["dense_title"], ha="center", va="center", fontsize=7.4, color=COLORS["ink"])
    ax.text(0.50, 0.735, LABELS["dense_layer"], ha="center", va="center", fontsize=6.0, color=COLORS["dense_edge"])

    prev_x, dense_x, out_x = 0.245, 0.520, 0.790
    prev_y = [0.620, 0.525, 0.430, 0.335]
    dense_y = [0.645, 0.555, 0.465, 0.375]
    out_y = [0.510]

    rounded_rect(ax, 0.165, 0.275, 0.060, 0.430, face="white", edge=COLORS["outline"], radius=0.014, lw=0.55)
    rounded_rect(ax, 0.800, 0.355, 0.060, 0.310, face="white", edge=COLORS["outline"], radius=0.014, lw=0.55)
    ax.text(0.125, 0.490, "Previous layer", rotation=90, ha="center", va="center", fontsize=5.8, color=COLORS["muted"])
    ax.text(0.898, 0.510, LABELS["dense_output"], rotation=90, ha="center", va="center", fontsize=5.8, color=COLORS["muted"])

    for y in prev_y:
        draw_node(ax, prev_x, y, r=0.020, face=COLORS["dense_gray"], edge=COLORS["outline"], lw=0.65)
    for y in dense_y:
        draw_node(ax, dense_x, y, r=0.021, face=COLORS["dense_fill"], edge=COLORS["dense_edge"], lw=0.75)
    for y in out_y:
        draw_node(ax, out_x, y, r=0.020, face=COLORS["dense_gray"], edge=COLORS["outline"], lw=0.65)

    for i, py in enumerate(prev_y):
        for j, dy in enumerate(dense_y):
            dashed = (i + j) % 3 == 0
            ax.plot(
                [prev_x + 0.023, dense_x - 0.023],
                [py, dy],
                color="#888888" if dashed else COLORS["arrow"],
                linewidth=0.36,
                linestyle=(0, (2, 3)) if dashed else "solid",
                zorder=2,
            )

    for dy in dense_y:
        ax.plot(
            [dense_x + 0.023, out_x - 0.023],
            [dy, out_y[0]],
            color=COLORS["dense_line"],
            linewidth=0.36,
            zorder=2,
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.45), constrained_layout=False)

    draw_lstm_panel(axes[0])
    draw_tcn_panel(axes[1])
    draw_dense_panel(axes[2])

    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.008, right=0.992, bottom=0.035, top=0.965, wspace=0.055)
    save_kwargs = {"transparent": False, "bbox_inches": "tight", "pad_inches": 0.02}
    fig.savefig(OUT_BASE.with_suffix(".svg"), **save_kwargs)
    fig.savefig(OUT_BASE.with_suffix(".pdf"), **save_kwargs)
    fig.savefig(OUT_BASE.with_suffix(".png"), dpi=600, **save_kwargs)
    plt.close(fig)
    print(f"Wrote {OUT_BASE}.svg, .pdf, and .png")


if __name__ == "__main__":
    main()
