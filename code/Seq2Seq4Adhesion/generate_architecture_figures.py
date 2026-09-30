"""
Generate publication-quality architecture diagrams for the Tier1D model family.

The script writes vector SVG/PDF assets and PNG previews for the six model
schematics and the combined M1--M6 figure used in the manuscript.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
import matplotlib.patheffects as pe


ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "figures" / "source" / "architecture"
STATIC_DIR = ROOT / "figures" / "static"


mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 16.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.0,
    }
)


COLORS = {
    "input": ("#f6f6f6", "#7a7a7a"),
    "tabor": ("#fff7df", "#b5a24d"),
    "lstm": ("#d8eef8", "#4c8ca7"),
    "conv": ("#ead8f6", "#7b5aa6"),
    "tcn": ("#ead8f6", "#7b5aa6"),
    "encoder": ("#ead8f6", "#7b5aa6"),
    "dense": ("#dcefe6", "#5c9a7c"),
    "output": ("#efd8e6", "#aa7b95"),
    "norm": ("#f4d5c9", "#b86b55"),
    "dropout": ("#e9e1d4", "#9a8560"),
    "add": ("#f4d5c9", "#b86b55"),
    "tag": ("#f4ddff", "#f4ddff"),
}


@dataclass(frozen=True)
class Node:
    key: str
    label: str
    x: float
    y: float
    w: float
    h: float
    kind: str
    fs: float = 16.875

    @property
    def left(self) -> tuple[float, float]:
        return self.x, self.y + self.h / 2

    @property
    def right(self) -> tuple[float, float]:
        return self.x + self.w, self.y + self.h / 2

    @property
    def top(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h

    @property
    def bottom(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y


@dataclass(frozen=True)
class Diagram:
    name: str
    panel: str
    title: str
    nodes: tuple[Node, ...]
    solid_edges: tuple[tuple[str, str], ...]
    conditioning: tuple[tuple[str, str, str], ...]
    size: tuple[float, float] = (17.0, 2.65)


def node_map(nodes: Iterable[Node]) -> dict[str, Node]:
    return {n.key: n for n in nodes}


def draw_node(ax: plt.Axes, node: Node, yoff: float = 0.0) -> None:
    face, edge = COLORS[node.kind]
    rect = Rectangle(
        (node.x, node.y + yoff),
        node.w,
        node.h,
        facecolor=face,
        edgecolor=edge,
        linewidth=1.4,
        joinstyle="miter",
        zorder=3,
    )
    rect.set_path_effects(
        [pe.SimplePatchShadow(offset=(1.5, -1.5), alpha=0.18), pe.Normal()]
    )
    ax.add_patch(rect)
    ax.text(
        node.x + node.w / 2,
        node.y + yoff + node.h / 2,
        node.label,
        ha="center",
        va="center",
        fontsize=node.fs,
        color="#2b2b2b",
        zorder=4,
    )


def edge_anchor(node: Node, side: str, frac: float = 0.5) -> tuple[float, float]:
    frac = max(0.12, min(0.88, frac))
    if side == "left":
        return node.x, node.y + node.h * frac
    if side == "right":
        return node.x + node.w, node.y + node.h * frac
    if side == "top":
        return node.x + node.w * frac, node.y + node.h
    if side == "bottom":
        return node.x + node.w * frac, node.y
    raise ValueError(f"Unknown node side: {side}")


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    dotted: bool = False,
    yoff: float = 0.0,
    rad: float = 0.0,
    head: bool = True,
    curve: str | None = None,
    bend: float = 0.35,
    color: str = "#111111",
    linewidth: float = 1.05,
    mutation_scale: float = 16,
    zorder: int = 2,
) -> None:
    sx, sy = start
    ex, ey = end
    if curve is not None:
        if curve == "down":
            cy = max(sy, ey) + abs(bend)
        elif curve == "up":
            cy = min(sy, ey) - abs(bend)
        else:
            raise ValueError(f"Unknown curve direction: {curve}")
        path = MplPath(
            [(sx, sy + yoff), ((sx + ex) / 2, cy + yoff), (ex, ey + yoff)],
            [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3],
        )
        patch = FancyArrowPatch(
            path=path,
            arrowstyle="-|>" if head else "-",
            mutation_scale=mutation_scale if head else 1,
            linewidth=linewidth,
            linestyle=(0, (2, 2)) if dotted else "solid",
            color=color,
            shrinkA=3,
            shrinkB=3,
            zorder=zorder,
        )
        ax.add_patch(patch)
        return

    patch = FancyArrowPatch(
        (sx, sy + yoff),
        (ex, ey + yoff),
        arrowstyle="-|>" if head else "-",
        mutation_scale=mutation_scale if head else 1,
        linewidth=linewidth,
        linestyle=(0, (2, 2)) if dotted else "solid",
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=3,
        shrinkB=3,
        zorder=zorder,
    )
    ax.add_patch(patch)


def routed_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    yoff: float = 0.0,
    head: bool = True,
    bend: float = 0.0,
    color: str = "#5f5f5f",
) -> None:
    sx, sy = start
    ex, ey = end
    elbow_x = max(sx + 0.18, ex - 0.22)
    mx = (sx + elbow_x) / 2
    path = MplPath(
        [
            (sx, sy + yoff),
            (mx, sy + bend + yoff),
            (elbow_x, sy + yoff),
            (ex, ey + yoff),
        ],
        [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO],
    )
    patch = FancyArrowPatch(
        path=path,
        arrowstyle="-|>" if head else "-",
        mutation_scale=12 if head else 1,
        linewidth=0.82,
        linestyle=(0, (1.6, 1.8)),
        color=color,
        shrinkA=2,
        shrinkB=3,
        zorder=1,
    )
    ax.add_patch(patch)


def draw_conditioning(
    ax: plt.Axes,
    tabor: Node,
    target: Node,
    label: str,
    lane: str,
    *,
    yoff: float = 0.0,
) -> None:
    if lane == "concat":
        end_frac = 0.42
        start = edge_anchor(tabor, "top", 0.80)
        end = edge_anchor(target, "left", end_frac)
        y = 1.24
        bend = 0.0
    elif lane == "film":
        end_frac = 0.72
        start = edge_anchor(tabor, "right", 0.62)
        end = edge_anchor(target, "left", end_frac)
        y = 0.88
        bend = 0.08  # negative second derivative: a shallow frown.
    elif lane == "gated":
        end_frac = 0.28
        start = edge_anchor(tabor, "right", 0.30)
        end = edge_anchor(target, "left", end_frac)
        y = 0.62
        bend = -0.08  # positive second derivative: a shallow smile.
    else:
        raise ValueError(f"Unknown conditioning lane: {lane}")

    tag_w, tag_h = 0.58, 0.25
    label_x = min(max(tabor.x + 2.2, tabor.x + 1.4), target.x - 1.1)
    tag = Node(f"tag_{label}", label, label_x, y - tag_h / 2, tag_w, tag_h, "tag", 15)
    draw_node(ax, tag, yoff=yoff)
    arrow(
        ax,
        start,
        (tag.x, y),
        dotted=True,
        yoff=yoff,
        head=False,
        rad=0.03,
        color="#7a7a7a",
        linewidth=0.82,
        zorder=1,
    )
    routed_arrow(
        ax,
        (tag.x + tag.w, y),
        end,
        yoff=yoff,
        bend=bend,
    )


def draw_arrow_legend(ax: plt.Axes, *, x: float, y: float) -> None:
    """Draw a compact legend for arrow semantics in the combined figure."""
    title_fs = 17.5
    text_fs = 16.25
    tag_fs = 15.0
    row_gap = 0.45
    arrow_x0 = x
    arrow_x1 = x + 1.32
    text_x = x + 1.58

    ax.text(
        x,
        y,
        "Arrow legend",
        ha="left",
        va="center",
        fontsize=title_fs,
        weight="bold",
        color="#2b2b2b",
        zorder=6,
    )

    entries = (
        ("solid", "", "Main sequence flow"),
        ("concat", "[Concat]", "Concat conditioning"),
        ("film", "[FiLM]", "FiLM modulation"),
        ("gated", "[Gated]", "Gated conditioning"),
    )
    for idx, (kind, tag_label, label) in enumerate(entries):
        yy = y - 0.35 - idx * row_gap
        is_solid = kind == "solid"
        arrow(
            ax,
            (arrow_x0, yy),
            (arrow_x1, yy),
            dotted=not is_solid,
            head=True,
            color="#111111" if is_solid else "#7a7a7a",
            linewidth=1.05 if is_solid else 0.82,
            mutation_scale=15 if is_solid else 13,
            zorder=6,
        )
        if tag_label:
            ax.text(
                (arrow_x0 + arrow_x1) / 2,
                yy + 0.08,
                tag_label,
                ha="center",
                va="bottom",
                fontsize=tag_fs,
                color="#5d3f68",
                bbox={
                    "boxstyle": "square,pad=0.06",
                    "facecolor": COLORS["tag"][0],
                    "edgecolor": COLORS["tag"][1],
                    "linewidth": 0.0,
                },
                zorder=7,
            )
        ax.text(
            text_x,
            yy,
            label,
            ha="left",
            va="center",
            fontsize=text_fs,
            color="#2b2b2b",
            zorder=6,
        )


def draw_diagram(
    diagram: Diagram,
    *,
    out_base: Path | None = None,
    ax: plt.Axes | None = None,
    yoff: float = 0.0,
    panel_label: bool = True,
) -> None:
    own_figure = ax is None
    if own_figure:
        fig, ax = plt.subplots(figsize=diagram.size)
    else:
        fig = ax.figure

    nodes = node_map(diagram.nodes)
    for node in diagram.nodes:
        draw_node(ax, node, yoff=yoff)

    incoming_counts: dict[str, int] = {}
    outgoing_counts: dict[str, int] = {}
    for left, right in diagram.solid_edges:
        incoming_counts[right] = incoming_counts.get(right, 0) + 1
        outgoing_counts[left] = outgoing_counts.get(left, 0) + 1

    incoming_seen: dict[str, int] = {}
    outgoing_seen: dict[str, int] = {}
    for left, right in diagram.solid_edges:
        out_total = outgoing_counts[left]
        in_total = incoming_counts[right]
        out_idx = outgoing_seen.get(left, 0)
        in_idx = incoming_seen.get(right, 0)
        outgoing_seen[left] = out_idx + 1
        incoming_seen[right] = in_idx + 1

        start_frac = 0.5 if out_total == 1 else 0.72 - 0.44 * out_idx / max(1, out_total - 1)
        end_frac = 0.5 if in_total == 1 else 0.72 - 0.44 * in_idx / max(1, in_total - 1)
        arrow(
            ax,
            edge_anchor(nodes[left], "right", start_frac),
            edge_anchor(nodes[right], "left", end_frac),
            yoff=yoff,
        )

    tabor = nodes["tabor"]
    for target_key, label, lane in diagram.conditioning:
        target = nodes[target_key]
        draw_conditioning(ax, tabor, target, label, lane, yoff=yoff)

    if panel_label:
        ax.text(0.10, yoff + 2.13, diagram.panel, fontsize=25, va="center", ha="left")
        ax.text(
            0.58,
            yoff + 2.13,
            diagram.title,
            fontsize=17.5,
            va="center",
            ha="left",
            weight="bold",
        )

    if own_figure:
        ax.set_xlim(0, diagram.size[0])
        ax.set_ylim(0, diagram.size[1])
        ax.axis("off")
        fig.subplots_adjust(left=0.01, right=0.995, top=0.98, bottom=0.02)
        if out_base is not None:
            save_all(fig, out_base)
        plt.close(fig)


def save_all(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".svg"), transparent=False)
    fig.savefig(out_base.with_suffix(".pdf"), transparent=False)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, transparent=False)


def diagrams() -> list[Diagram]:
    common_left = (
        Node("seq", "Sequence Input", 1.25, 1.45, 1.95, 0.50, "input"),
        Node("tabor", "Tabor Parameter", 1.18, 0.48, 2.10, 0.50, "tabor"),
    )

    return [
        Diagram(
            "model1",
            "(a)",
            "M1: LSTM base",
            common_left
            + (
                Node("l1", "LSTM 256", 4.55, 1.28, 1.35, 0.50, "lstm"),
                Node("l2", "LSTM 128", 6.72, 0.98, 1.35, 0.50, "lstm"),
                Node("td", "TimeDistributed Dense", 8.78, 0.98, 2.65, 0.50, "dense"),
                Node("out", "Output", 12.05, 0.98, 1.10, 0.50, "output"),
            ),
            (("seq", "l1"), ("l1", "l2"), ("l2", "td"), ("td", "out")),
            (("l1", "Concat", "concat"), ("l2", "FiLM", "film"), ("l2", "Gated", "gated")),
            (13.7, 2.45),
        ),
        Diagram(
            "model2",
            "(b)",
            "M2: LSTM + LayerNorm",
            common_left
            + (
                Node("l1", "LSTM 256", 4.22, 1.34, 1.18, 0.48, "lstm"),
                Node("ln1", "LayerNorm", 5.88, 1.34, 1.32, 0.48, "norm"),
                Node("l2", "LSTM 128", 7.72, 1.34, 1.18, 0.48, "lstm"),
                Node("ln2", "LayerNorm", 9.35, 0.72, 1.32, 0.48, "norm"),
                Node("td", "TimeDistributed Dense", 11.24, 0.72, 2.60, 0.48, "dense"),
                Node("drop", "Dropout", 14.42, 0.72, 1.15, 0.48, "dropout"),
                Node("out", "Output", 16.10, 0.72, 1.05, 0.48, "output"),
            ),
            (
                ("seq", "l1"),
                ("l1", "ln1"),
                ("ln1", "l2"),
                ("l2", "ln2"),
                ("ln2", "td"),
                ("td", "drop"),
                ("drop", "out"),
            ),
            (("l1", "Concat", "concat"), ("ln2", "FiLM", "film"), ("ln2", "Gated", "gated")),
            (17.7, 2.45),
        ),
        Diagram(
            "model3",
            "(c)",
            "M3: Conv1D + LSTM",
            common_left
            + (
                Node("c1", "Conv1D 64", 4.05, 1.35, 1.20, 0.48, "conv"),
                Node("c2", "Conv1D 64", 5.88, 1.35, 1.20, 0.48, "conv"),
                Node("drop", "Dropout", 7.72, 1.35, 1.05, 0.48, "dropout"),
                Node("l1", "LSTM 128", 9.35, 1.35, 1.15, 0.48, "lstm"),
                Node("ln", "LayerNorm", 11.05, 0.78, 1.25, 0.48, "norm"),
                Node("td", "TimeDistributed Dense", 13.00, 0.78, 2.50, 0.48, "dense"),
                Node("out", "Output", 16.10, 0.78, 1.05, 0.48, "output"),
            ),
            (
                ("seq", "c1"),
                ("c1", "c2"),
                ("c2", "drop"),
                ("drop", "l1"),
                ("l1", "ln"),
                ("ln", "td"),
                ("td", "out"),
            ),
            (("c1", "Concat", "concat"), ("ln", "FiLM", "film"), ("ln", "Gated", "gated")),
            (17.7, 2.45),
        ),
        Diagram(
            "model4",
            "(d)",
            "M4: TCN",
            common_left
            + (
                Node("t1", "TCN Block 64", 4.20, 1.35, 1.55, 0.48, "tcn"),
                Node("t2", "TCN Block 64", 6.35, 1.35, 1.55, 0.48, "tcn"),
                Node("t3", "TCN Block 128", 8.50, 1.35, 1.70, 0.48, "tcn"),
                Node("t4", "TCN Block 128", 11.05, 0.78, 1.70, 0.48, "tcn"),
                Node("td", "TimeDistributed Dense", 13.42, 0.78, 2.50, 0.48, "dense"),
                Node("out", "Output", 16.52, 0.78, 1.05, 0.48, "output"),
            ),
            (("seq", "t1"), ("t1", "t2"), ("t2", "t3"), ("t3", "t4"), ("t4", "td"), ("td", "out")),
            (("t1", "Concat", "concat"), ("t4", "FiLM", "film"), ("t4", "Gated", "gated")),
            (18.1, 2.45),
        ),
        Diagram(
            "model5",
            "(e)",
            "M5: Transformer encoder",
            common_left
            + (
                Node("dense", "Dense 128", 4.25, 1.35, 1.35, 0.48, "dense"),
                Node("e1", "Encoder Block", 6.35, 1.35, 1.70, 0.48, "encoder"),
                Node("e2", "Encoder Block", 8.85, 0.78, 1.70, 0.48, "encoder"),
                Node("td", "TimeDistributed Dense", 11.25, 0.78, 2.50, 0.48, "dense"),
                Node("out", "Output", 14.35, 0.78, 1.05, 0.48, "output"),
            ),
            (("seq", "dense"), ("dense", "e1"), ("e1", "e2"), ("e2", "td"), ("td", "out")),
            (("dense", "Concat", "concat"), ("e2", "FiLM", "film"), ("e2", "Gated", "gated")),
            (16.0, 2.45),
        ),
        Diagram(
            "model6",
            "(f)",
            "M6: Residual LSTM",
            common_left
            + (
                Node("l1", "LSTM 128", 4.25, 1.34, 1.25, 0.48, "lstm"),
                Node("l2", "LSTM 128", 6.15, 0.72, 1.25, 0.48, "lstm"),
                Node("add", "Add", 8.05, 1.03, 0.78, 0.48, "add"),
                Node("ln", "LayerNorm", 9.45, 1.03, 1.25, 0.48, "norm"),
                Node("l3", "LSTM 64", 11.35, 1.03, 1.05, 0.48, "lstm"),
                Node("td", "TimeDistributed Dense", 13.10, 1.03, 2.50, 0.48, "dense"),
                Node("out", "Output", 16.22, 1.03, 1.05, 0.48, "output"),
            ),
            (("seq", "l1"), ("l1", "l2"), ("l1", "add"), ("l2", "add"), ("add", "ln"), ("ln", "l3"), ("l3", "td"), ("td", "out")),
            (("l1", "Concat", "concat"), ("l2", "FiLM", "film"), ("l2", "Gated", "gated")),
            (17.8, 2.45),
        ),
    ]


def generate_individual(all_diagrams: list[Diagram]) -> None:
    for diagram in all_diagrams:
        draw_diagram(diagram, out_base=SOURCE_DIR / diagram.name)
        # Keep paper-consumed copies in figures/static.
        for ext in (".svg", ".pdf", ".png"):
            src = SOURCE_DIR / f"{diagram.name}{ext}"
            dst = STATIC_DIR / f"{diagram.name}{ext}"
            dst.write_bytes(src.read_bytes())


def generate_combined(all_diagrams: list[Diagram]) -> None:
    row_height = 2.33
    width = 18.2
    height = row_height * len(all_diagrams) + 0.20
    fig, ax = plt.subplots(figsize=(width, height))
    for idx, diagram in enumerate(all_diagrams):
        yoff = height - (idx + 1) * row_height + 0.02
        draw_diagram(diagram, ax=ax, yoff=yoff, panel_label=True)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    draw_arrow_legend(ax, x=14.05, y=height - 0.24)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

    save_all(fig, SOURCE_DIR / "models")
    for ext in (".svg", ".pdf", ".png"):
        src = SOURCE_DIR / f"models{ext}"
        dst = STATIC_DIR / f"models{ext}"
        dst.write_bytes(src.read_bytes())
    plt.close(fig)


def main() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    all_diagrams = diagrams()
    generate_individual(all_diagrams)
    generate_combined(all_diagrams)
    print(f"Wrote architecture assets to {SOURCE_DIR} and {STATIC_DIR}")


if __name__ == "__main__":
    main()
