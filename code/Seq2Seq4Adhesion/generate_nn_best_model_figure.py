"""
Regenerate NN_best_model with Matplotlib.

The figure contains a compact overview of the sequence layers used in the
manuscript:
    (a) LSTM module
    (b) residual TCN block with causal Conv1D layers
    (c) dense layer
    (d) sequence-to-sequence architecture schematic

Outputs are written to figures/static so main.tex can include
figures/static/NN_best_model.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "static"
OUT_BASE = OUT_DIR / "NN_best_model"


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.0,
    }
)


COLORS = {
    "ink": "#111111",
    "muted": "#666666",
    "frame": "#8f8f8f",
    "light_frame": "#b9b9b9",
    "panel_fill": "#ffffff",
    "seq_fill": "#f4f4f4",
    "seq_edge": "#7f7f7f",
    "lstm_fill": "#d8eef7",
    "lstm_panel": "#f1f9fc",
    "lstm_edge": "#4b8fa6",
    "tcn_fill": "#eadcf7",
    "tcn_mid": "#dfc9f1",
    "tcn_edge": "#7f5aa6",
    "dense_fill": "#dcefe5",
    "dense_edge": "#5c9678",
    "output_fill": "#efdce8",
    "output_edge": "#ad7895",
    "static_fill": "#fff6d7",
    "static_edge": "#c99a00",
    "concat_fill": "#edd6fb",
    "concat_edge": "#b687d8",
    "line_light": "#bcbcbc",
}


def panel(ax: plt.Axes, label: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.010, 0.015),
            0.980,
            0.970,
            boxstyle="round,pad=0.006,rounding_size=0.016",
            facecolor=COLORS["panel_fill"],
            edgecolor=COLORS["frame"],
            linewidth=0.9,
            zorder=0,
        )
    )
    ax.text(0.965, 0.955, label, ha="right", va="top", fontsize=17, fontweight="bold", color="black")


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    lw: float = 0.9,
    ms: float = 10,
    color: str = "#000000",
    ls: str | tuple[int, tuple[int, ...]] = "solid",
    rad: float = 0.0,
    zorder: int = 5,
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
            shrinkA=2,
            shrinkB=2,
            zorder=zorder,
        )
    )


def rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    *,
    face: str,
    edge: str,
    text_color: str = "#111111",
    fs: float = 10,
    radius: float = 0.012,
    lw: float = 1.0,
    zorder: int = 3,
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
            zorder=zorder,
        )
    )
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=text_color, zorder=zorder + 1)


def square(
    ax: plt.Axes,
    x: float,
    y: float,
    size: float,
    *,
    face: str,
    edge: str,
    lw: float = 0.9,
    zorder: int = 4,
) -> None:
    ax.add_patch(
        Rectangle(
            (x - size / 2, y - size / 2),
            size,
            size,
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
            zorder=zorder,
        )
    )


def node(ax: plt.Axes, x: float, y: float, r: float, *, face: str, edge: str, lw: float = 0.9, zorder: int = 4) -> None:
    ax.add_patch(Circle((x, y), r, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder))


def draw_lstm_module(ax: plt.Axes) -> None:
    panel(ax, "(a)")
    ax.text(0.500, 0.820, "LSTM Layer", ha="center", va="center", fontsize=12, color="#1d5f9e")

    rounded_box(
        ax,
        0.160,
        0.330,
        0.700,
        0.300,
        face=COLORS["lstm_panel"],
        edge=COLORS["lstm_edge"],
        radius=0.020,
        lw=0.9,
    )

    xs = [0.280, 0.500, 0.720]
    for x, xl, hl in zip(xs, [r"$x_1$", r"$x_2$", r"$x_T$"], [r"$h_1$", r"$h_2$", r"$h_T$"]):
        rounded_box(
            ax,
            x - 0.055,
            0.420,
            0.110,
            0.115,
            "LSTM\nBlock",
            face=COLORS["lstm_fill"],
            edge=COLORS["lstm_edge"],
            fs=9.5,
            radius=0.012,
            lw=1.0,
        )
        arrow(ax, (x, 0.205), (x, 0.415), lw=0.85, ms=9)
        arrow(ax, (x, 0.540), (x, 0.700), lw=0.85, ms=9)
        ax.text(x, 0.160, xl, ha="center", va="center", fontsize=12)
        ax.text(x, 0.735, hl, ha="center", va="center", fontsize=12)

    ax.text(0.610, 0.160, r"$\cdots$", ha="center", va="center", fontsize=13)
    ax.text(0.610, 0.478, r"$\cdots$", ha="center", va="center", fontsize=13)
    arrow(ax, (0.060, 0.478), (0.220, 0.478), lw=0.85, ms=9)
    arrow(ax, (0.335, 0.478), (0.445, 0.478), lw=0.85, ms=9)
    arrow(ax, (0.555, 0.478), (0.665, 0.478), lw=0.85, ms=9)
    arrow(ax, (0.775, 0.478), (0.955, 0.478), lw=0.85, ms=9)
    ax.text(0.052, 0.500, "Initial\nstate\n$(c_0,h_0)$", ha="center", va="center", fontsize=8.5)
    ax.text(0.948, 0.500, "Updated\nstate\n$(c_T,h_T)$", ha="center", va="center", fontsize=8.5)


def draw_tcn_module(ax: plt.Axes) -> None:
    panel(ax, "(b)")
    ax.text(
        0.500,
        0.930,
        "Residual TCN Block (2 causal Conv1D layers)",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["tcn_edge"],
    )

    node_x = [0.115, 0.185, 0.255, 0.325, 0.445, 0.515, 0.585, 0.655]
    bottom_y, top_y = 0.245, 0.805
    for x in node_x:
        square(ax, x, bottom_y, 0.034, face=COLORS["tcn_fill"], edge=COLORS["tcn_edge"])
        square(ax, x, top_y, 0.034, face=COLORS["tcn_fill"], edge=COLORS["tcn_edge"])

    ax.text(0.500, 0.855, "Output (same length)", ha="center", va="center", fontsize=8.8)
    ax.text(0.500, 0.160, "Input sequence", ha="center", va="center", fontsize=8.8)
    ax.text(0.105, 0.170, r"$x_1$", ha="center", va="center", fontsize=12)
    ax.text(0.660, 0.170, r"$x_T$", ha="center", va="center", fontsize=12)
    ax.text(0.385, bottom_y, r"$\cdots$", ha="center", va="center", fontsize=12)
    ax.text(0.385, top_y, r"$\cdots$", ha="center", va="center", fontsize=12)

    rounded_box(
        ax,
        0.245,
        0.365,
        0.340,
        0.090,
        "Causal Conv1D\n(dilation = $d$)",
        face="#f8f4fb",
        edge=COLORS["tcn_edge"],
        fs=8.8,
        radius=0.008,
        lw=0.9,
    )
    rounded_box(
        ax,
        0.305,
        0.560,
        0.340,
        0.090,
        "Causal Conv1D\n(dilation = $d$)",
        face="#f8f4fb",
        edge=COLORS["tcn_edge"],
        fs=8.8,
        radius=0.008,
        lw=0.9,
    )
    rounded_box(
        ax,
        0.180,
        0.315,
        0.580,
        0.420,
        face="none",
        edge=COLORS["tcn_edge"],
        radius=0.014,
        lw=0.9,
        zorder=1,
    )
    ax.patches[-1].set_linestyle((0, (4, 4)))

    # Causal/dilated connections: arrows only move from lower-time inputs upward.
    for src_x, dst_x in [(0.115, 0.245), (0.255, 0.365), (0.445, 0.505), (0.585, 0.585)]:
        arrow(ax, (src_x, bottom_y + 0.026), (dst_x, 0.365), lw=0.75, ms=8, ls=(0, (3, 3)))
    for src_x, dst_x in [(0.330, 0.335), (0.445, 0.455), (0.585, 0.575)]:
        arrow(ax, (src_x, 0.455), (dst_x, 0.560), lw=0.75, ms=8, ls=(0, (3, 3)))

    plus_x, plus_y = 0.635, 0.720
    node(ax, plus_x, plus_y, 0.020, face="white", edge=COLORS["ink"], lw=0.8, zorder=6)
    ax.text(plus_x, plus_y, "+", ha="center", va="center", fontsize=12, zorder=7)
    arrow(ax, (0.475, 0.650), (plus_x, plus_y - 0.020), lw=0.8, ms=8)
    arrow(ax, (plus_x, plus_y + 0.022), (plus_x, top_y - 0.026), lw=0.8, ms=8)

    x_skip = 0.870
    ax.plot([0.655, x_skip, x_skip], [bottom_y, bottom_y, plus_y], color="black", linewidth=0.8, zorder=3)
    arrow(ax, (x_skip, plus_y), (plus_x + 0.022, plus_y), lw=0.8, ms=8)
    ax.text(0.925, 0.485, "Residual\n(skip)\nconnection", ha="center", va="center", fontsize=8.5, color=COLORS["tcn_edge"], fontweight="bold")

    ax.text(
        0.500,
        0.070,
        "Stacked blocks in model: $d=1,2,4,8$",
        ha="center",
        va="center",
        fontsize=10,
        color=COLORS["tcn_edge"],
    )


def draw_dense_module(ax: plt.Axes) -> None:
    panel(ax, "(c)")
    ax.text(0.505, 0.885, "Dense Layer", ha="center", va="center", fontsize=12, color="#087a40")
    ax.text(0.660, 0.760, "Dense\nunits", ha="left", va="center", fontsize=9.5, color="#087a40")

    rounded_box(ax, 0.075, 0.305, 0.075, 0.415, face="white", edge=COLORS["light_frame"], radius=0.014, lw=0.8)
    rounded_box(ax, 0.455, 0.245, 0.085, 0.560, face="white", edge=COLORS["dense_edge"], radius=0.016, lw=1.0)
    rounded_box(ax, 0.845, 0.340, 0.075, 0.350, face="white", edge=COLORS["light_frame"], radius=0.014, lw=0.8)

    prev_x, dense_x, out_x = 0.112, 0.498, 0.882
    prev_y = [0.665, 0.560, 0.440]
    dense_y = [0.690, 0.565, 0.440, 0.315]
    out_y = [0.620, 0.405]
    for y in prev_y:
        node(ax, prev_x, y, 0.028, face="#eeeeee", edge=COLORS["light_frame"])
    for y in dense_y:
        node(ax, dense_x, y, 0.027, face=COLORS["dense_fill"], edge=COLORS["dense_edge"])
    for y in out_y:
        node(ax, out_x, y, 0.027, face=COLORS["output_fill"], edge=COLORS["output_edge"])

    ax.text(prev_x, 0.315, r"$\vdots$", ha="center", va="center", fontsize=15)
    ax.text(dense_x, 0.245, r"$\vdots$", ha="center", va="center", fontsize=15)
    ax.text(out_x, 0.510, r"$\vdots$", ha="center", va="center", fontsize=15)

    for i, py in enumerate(prev_y):
        for j, dy in enumerate(dense_y):
            ax.plot(
                [prev_x + 0.027, dense_x - 0.027],
                [py, dy],
                color="#8a8a8a" if (i + j) % 4 == 0 else COLORS["line_light"],
                linewidth=0.55 if (i + j) % 4 else 0.85,
                linestyle=(0, (2, 3)) if (i + j) % 5 == 0 else "solid",
                zorder=2,
            )
    for dy in dense_y:
        for oy in out_y:
            ax.plot([dense_x + 0.027, out_x - 0.027], [dy, oy], color=COLORS["line_light"], linewidth=0.55, zorder=2)

    arrow(ax, (0.625, 0.750), (dense_x + 0.027, dense_y[0]), color=COLORS["dense_edge"], lw=0.8, ms=8)
    ax.text(0.165, 0.135, "Input features\n$(h_1,\\ldots,h_T)$", ha="center", va="center", fontsize=9)
    ax.text(0.885, 0.135, "Output\n$(y_1,\\ldots,y_n)$", ha="center", va="center", fontsize=9)


def draw_waveform(ax: plt.Axes, x: float, y: float, w: float, h: float) -> None:
    xs = [x + w * i / 28 for i in range(29)]
    vals = [0.42, 0.60, 0.46, 0.56, 0.34, 0.68, 0.48, 0.54, 0.30, 0.50, 0.40, 0.62, 0.35, 0.52, 0.41, 0.70, 0.58, 0.67, 0.44, 0.63, 0.36, 0.45, 0.76, 0.32, 0.50, 0.40, 0.57, 0.46, 0.51]
    ys = [y + h * v for v in vals]
    ax.plot(xs, ys, color="#1f5aa6", linewidth=1.0, zorder=5)


def arch_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    face: str,
    edge: str,
    fs: float = 10,
    radius: float = 0.010,
) -> None:
    rounded_box(ax, x, y, w, h, text, face=face, edge=edge, fs=fs, radius=radius, lw=1.0)


def draw_legend(ax: plt.Axes) -> None:
    x0, y0, w, h = 0.230, 0.055, 0.540, 0.100
    rounded_box(ax, x0, y0, w, h, face="white", edge=COLORS["light_frame"], radius=0.010, lw=0.8)
    ax.patches[-1].set_linestyle((0, (5, 4)))
    entries = [
        ("LSTM layer", COLORS["lstm_fill"], COLORS["lstm_edge"]),
        ("TCN layer", COLORS["tcn_fill"], COLORS["tcn_edge"]),
        ("Dense layer", COLORS["dense_fill"], COLORS["dense_edge"]),
        ("Output layer", COLORS["output_fill"], COLORS["output_edge"]),
        ("Static input", COLORS["static_fill"], COLORS["static_edge"]),
        ("Concatenation", COLORS["concat_fill"], COLORS["concat_edge"]),
    ]
    x = x0 + 0.035
    for label, face, edge in entries:
        square(ax, x, y0 + 0.053, 0.016, face=face, edge=edge, lw=0.8)
        ax.text(x + 0.020, y0 + 0.053, label, ha="left", va="center", fontsize=8.5)
        x += 0.092 if label != "TimeDistributed" else 0.120


def draw_best_architecture(ax: plt.Axes) -> None:
    panel(ax, "(d)")
    arch_box(ax, 0.035, 0.640, 0.125, 0.190, "", face=COLORS["seq_fill"], edge=COLORS["seq_edge"], fs=9)
    ax.text(0.097, 0.795, "Sequence Input", ha="center", va="center", fontsize=9.5)
    ax.text(0.097, 0.745, r"$x_{1:T}$", ha="center", va="center", fontsize=10)
    draw_waveform(ax, 0.045, 0.665, 0.105, 0.060)

    arch_box(ax, 0.035, 0.310, 0.125, 0.190, "", face=COLORS["static_fill"], edge=COLORS["static_edge"], fs=9)
    ax.text(0.097, 0.455, "Tabor Parameter", ha="center", va="center", fontsize=9.5)
    ax.text(0.097, 0.415, "(static features)", ha="center", va="center", fontsize=8.5)
    for i in range(4):
        square(ax, 0.055 + 0.018 * i, 0.360, 0.011, face=COLORS["static_fill"], edge=COLORS["static_edge"], lw=0.8)
    ax.text(0.145, 0.360, r"$\cdots$", ha="center", va="center", fontsize=10)

    arch_box(ax, 0.200, 0.585, 0.045, 0.090, "Concat", face=COLORS["concat_fill"], edge=COLORS["concat_edge"], fs=9.5)
    arch_box(ax, 0.300, 0.575, 0.095, 0.120, "LSTM\n(256 units)", face=COLORS["lstm_fill"], edge=COLORS["lstm_edge"], fs=9.5)
    arch_box(ax, 0.440, 0.575, 0.095, 0.120, "LSTM\n(128 units)", face=COLORS["lstm_fill"], edge=COLORS["lstm_edge"], fs=9.5)
    arch_box(ax, 0.580, 0.575, 0.110, 0.120, "TCN\n(Residual blocks)", face=COLORS["tcn_fill"], edge=COLORS["tcn_edge"], fs=9.5)
    arch_box(ax, 0.735, 0.575, 0.115, 0.120, "TimeDistributed\nDense", face=COLORS["dense_fill"], edge=COLORS["dense_edge"], fs=9.5)
    arch_box(ax, 0.900, 0.575, 0.090, 0.120, "Output\n$(y_1,\\ldots,y_n)$", face=COLORS["output_fill"], edge=COLORS["output_edge"], fs=9.5)

    ax.plot([0.160, 0.195], [0.735, 0.735], color="black", linewidth=0.8)
    arrow(ax, (0.195, 0.735), (0.210, 0.675), lw=0.8, ms=8)
    ax.plot([0.160, 0.195], [0.405, 0.405], color="black", linewidth=0.8)
    arrow(ax, (0.195, 0.405), (0.210, 0.585), lw=0.8, ms=8)
    arrow(ax, (0.245, 0.630), (0.300, 0.635), lw=0.9, ms=9)
    arrow(ax, (0.395, 0.635), (0.440, 0.635), lw=0.9, ms=9)
    arrow(ax, (0.535, 0.635), (0.580, 0.635), lw=0.9, ms=9)
    arrow(ax, (0.690, 0.635), (0.735, 0.635), lw=0.9, ms=9)
    arrow(ax, (0.850, 0.635), (0.900, 0.635), lw=0.9, ms=9)
    draw_legend(ax)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14.6, 7.6), dpi=160)
    fig.patch.set_facecolor("white")

    axes = [
        fig.add_axes([0.010, 0.420, 0.335, 0.565]),
        fig.add_axes([0.350, 0.420, 0.375, 0.565]),
        fig.add_axes([0.730, 0.420, 0.260, 0.565]),
        fig.add_axes([0.010, 0.015, 0.980, 0.390]),
    ]

    draw_lstm_module(axes[0])
    draw_tcn_module(axes[1])
    draw_dense_module(axes[2])
    draw_best_architecture(axes[3])

    fig.savefig(OUT_BASE.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(OUT_BASE.with_suffix(".svg"), facecolor="white")
    fig.savefig(OUT_BASE.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT_BASE}.png, .svg, and .pdf")


if __name__ == "__main__":
    main()
