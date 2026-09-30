"""Central manuscript figure sizes and typography.

Size keys use the user-facing ``height x width`` convention as fractions of
the manuscript text width. For example, ``0.3x1.0`` means height = 0.3 text
width and width = 1.0 text width. Matplotlib expects ``(width, height)``, so
use :func:`figure_size` instead of reading the raw numbers directly.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path


FONT_FAMILY = "Times New Roman"
FALLBACK_SERIF_FONTS = [FONT_FAMILY, "Times", "DejaVu Serif"]
DEFAULT_DPI = 300
TEXT_WIDTH_CM = 17.4
TEXT_WIDTH_IN = TEXT_WIDTH_CM / 2.54

SIZE_PRESETS = {
    "0.2x0.3": {
        "height_fraction": 0.2,
        "width_fraction": 0.3,
        "font_size": 8,
        "tick_font_size": 7,
        "label_font_size": 8,
        "legend_font_size": 7,
        "panel_label_font_size": 9,
        "annotation_font_size": 7,
        "title_font_size": 8,
        "layout_left_in": 0.60,
        "layout_right_in": 0.12,
        "layout_bottom_in": 0.38,
        "layout_top_in": 0.12,
        "label_pad": 4,
        "tick_pad": 2,
        "dpi": DEFAULT_DPI,
    },
    "0.3x0.3": {
        "height_fraction": 0.3,
        "width_fraction": 0.3,
        "font_size": 8,
        "tick_font_size": 7,
        "label_font_size": 9,
        "legend_font_size": 7,
        "panel_label_font_size": 10,
        "annotation_font_size": 7,
        "title_font_size": 9,
        "layout_left_in": 0.66,
        "layout_right_in": 0.14,
        "layout_bottom_in": 0.46,
        "layout_top_in": 0.16,
        "label_pad": 5,
        "tick_pad": 2,
        "dpi": DEFAULT_DPI,
    },
    "0.3x1.0": {
        "height_fraction": 0.3,
        "width_fraction": 1.0,
        "font_size": 10,
        "tick_font_size": 9,
        "label_font_size": 11,
        "legend_font_size": 9,
        "panel_label_font_size": 12,
        "annotation_font_size": 9,
        "title_font_size": 11,
        "layout_left_in": 0.76,
        "layout_right_in": 0.18,
        "layout_bottom_in": 0.46,
        "layout_top_in": 0.16,
        "label_pad": 5,
        "tick_pad": 2,
        "dpi": DEFAULT_DPI,
    },
    "0.5x0.5": {
        "height_fraction": 0.5,
        "width_fraction": 0.5,
        "font_size": 11,
        "tick_font_size": 10,
        "label_font_size": 12,
        "legend_font_size": 8,
        "panel_label_font_size": 13,
        "annotation_font_size": 10,
        "title_font_size": 12,
        "layout_left_in": 0.78,
        "layout_right_in": 0.18,
        "layout_bottom_in": 0.56,
        "layout_top_in": 0.20,
        "label_pad": 5,
        "tick_pad": 2,
        "dpi": DEFAULT_DPI,
    },
    "0.5x1.0": {
        "height_fraction": 0.5,
        "width_fraction": 1.0,
        "font_size": 11,
        "tick_font_size": 10,
        "label_font_size": 12,
        "legend_font_size": 10,
        "panel_label_font_size": 13,
        "annotation_font_size": 8,
        "title_font_size": 10,
        "layout_left_in": 0.78,
        "layout_right_in": 0.18,
        "layout_bottom_in": 0.56,
        "layout_top_in": 0.20,
        "label_pad": 5,
        "tick_pad": 2,
        "dpi": DEFAULT_DPI,
    },
}

FIGURE_PANELS = {
    "figure_2a": "0.2x0.3",
    "figure_2b": "0.2x0.3",
    "figure_2c": "0.2x0.3",
    "figure_2d": "0.2x0.3",
    "figure_2e": "0.2x0.3",
    "figure_2f": "0.2x0.3",
    "figure_2g": "0.2x0.3",
    "figure_2h": "0.2x0.3",
    "figure_2i": "0.2x0.3",
    "figure_5a": "0.5x0.5",
    "figure_5b": "0.5x0.5",
    "figure_5c": "0.5x0.5",
    "figure_5d": "0.5x0.5",
    "figure_6a": "0.5x0.5",
    "figure_6b": "0.5x0.5",
    "figure_6c": "0.5x0.5",
    "figure_6d": "0.5x0.5",
    "figure_7a": "0.5x0.5",
    "figure_7b": "0.5x0.5",
    "figure_7c": "0.5x0.5",
    "figure_7d": "0.5x0.5",
    "figure_B8": "0.5x0.5",
    "figure_E10a": "0.5x0.5",
    "figure_E10b": "0.5x0.5",
    "figure_H11": "0.5x0.5",
}

STYLE = {
    "legend": SIZE_PRESETS["0.5x0.5"]["legend_font_size"],
    "tick": SIZE_PRESETS["0.5x0.5"]["tick_font_size"],
    "axis_label": SIZE_PRESETS["0.5x0.5"]["label_font_size"],
    "title": SIZE_PRESETS["0.5x0.5"]["title_font_size"],
    "panel_label": SIZE_PRESETS["0.5x0.5"]["panel_label_font_size"],
    "annotation": SIZE_PRESETS["0.5x0.5"]["annotation_font_size"],
}


def _resolve_key(panel_or_preset: str) -> str:
    """Return a preset key from either a panel name or a preset name."""
    if panel_or_preset in SIZE_PRESETS:
        return panel_or_preset
    if panel_or_preset in FIGURE_PANELS:
        return FIGURE_PANELS[panel_or_preset]
    known = ", ".join(sorted([*FIGURE_PANELS, *SIZE_PRESETS]))
    raise ValueError(f"Unknown figure panel or size preset '{panel_or_preset}'. Known keys: {known}.")


def get_panel_style(panel_or_preset: str) -> dict[str, float | int]:
    """Return a copy of all sizing and font settings for a panel or preset."""
    style = deepcopy(SIZE_PRESETS[_resolve_key(panel_or_preset)])
    style["height_in"] = TEXT_WIDTH_IN * float(style["height_fraction"])
    style["width_in"] = TEXT_WIDTH_IN * float(style["width_fraction"])
    return style


def figure_size(panel_or_preset: str) -> tuple[float, float]:
    """Return ``(width, height)`` in inches for Matplotlib."""
    style = get_panel_style(panel_or_preset)
    return float(style["width_in"]), float(style["height_in"])


def axes_rect(panel_or_preset: str, *, square: bool | None = None) -> list[float]:
    """Return a fixed axes rectangle ``[left, bottom, width, height]``.

    The margins are absolute inch reservations for up to four-digit y tick
    labels, tick padding, and axis labels. The returned values are normalized
    figure coordinates.
    """
    style = get_panel_style(panel_or_preset)
    fig_width = float(style["width_in"])
    fig_height = float(style["height_in"])
    left = float(style["layout_left_in"])
    right = float(style["layout_right_in"])
    bottom = float(style["layout_bottom_in"])
    top = float(style["layout_top_in"])

    axes_width = max(0.1, fig_width - left - right)
    axes_height = max(0.1, fig_height - bottom - top)
    if square is None:
        square = abs(fig_width - fig_height) < 1.0e-9
    if square:
        side = min(axes_width, axes_height)
        axes_width = side
        axes_height = side

    return [
        left / fig_width,
        bottom / fig_height,
        axes_width / fig_width,
        axes_height / fig_height,
    ]


def apply_fixed_panel_layout(fig, ax, panel_or_preset: str, *, square: bool | None = None) -> None:
    """Set a fixed plot box and stable tick/label spacing for one panel."""
    style = get_panel_style(panel_or_preset)
    ax.set_position(axes_rect(panel_or_preset, square=square))
    ax.tick_params(axis="both", which="major", pad=float(style["tick_pad"]))
    ax.xaxis.labelpad = float(style["label_pad"])
    ax.yaxis.labelpad = float(style["label_pad"])
    if square is None:
        square = abs(float(style["width_in"]) - float(style["height_in"])) < 1.0e-9
    if square:
        ax.set_box_aspect(1)


def fit_panel_decorations(fig, ax, panel_or_preset: str, *, square: bool | None = None) -> None:
    """Move the plot box inward if rendered labels would leave the canvas.

    This keeps the PNG canvas fixed while allowing the plot box to shift right
    for long y tick labels or y-axis labels. The adjustment is intentionally
    small and iterative, so normal panels keep the preset geometry.
    """
    if square is None:
        style = get_panel_style(panel_or_preset)
        square = abs(float(style["width_in"]) - float(style["height_in"])) < 1.0e-9

    min_pad_px = 6.0
    for _ in range(4):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tight = ax.get_tightbbox(renderer)
        fig_bbox = fig.bbox
        pos = ax.get_position()

        dx_left = max(0.0, min_pad_px - tight.x0) / fig_bbox.width
        dy_bottom = max(0.0, min_pad_px - tight.y0) / fig_bbox.height
        dx_right = max(0.0, tight.x1 - (fig_bbox.width - min_pad_px)) / fig_bbox.width
        dy_top = max(0.0, tight.y1 - (fig_bbox.height - min_pad_px)) / fig_bbox.height

        if max(dx_left, dy_bottom, dx_right, dy_top) <= 1.0e-4:
            break

        new_x0 = pos.x0 + dx_left
        new_y0 = pos.y0 + dy_bottom
        new_width = max(0.10, pos.width - dx_left - dx_right)
        new_height = max(0.10, pos.height - dy_bottom - dy_top)
        if square:
            side = min(new_width, new_height)
            new_width = side
            new_height = side
        ax.set_position([new_x0, new_y0, new_width, new_height])
        if square:
            ax.set_box_aspect(1)


def style_dict(panel_or_preset: str = "0.5x0.5") -> dict[str, int]:
    """Return the legacy short typography dictionary used by older scripts."""
    style = get_panel_style(panel_or_preset)
    return {
        "legend": int(style["legend_font_size"]),
        "tick": int(style["tick_font_size"]),
        "axis_label": int(style["label_font_size"]),
        "title": int(style["title_font_size"]),
        "panel_label": int(style["panel_label_font_size"]),
        "annotation": int(style["annotation_font_size"]),
    }


def apply_style(panel_or_preset: str = "0.5x0.5", plt_module=None) -> dict[str, int]:
    """Apply shared manuscript typography to Matplotlib and return style keys."""
    if plt_module is None:
        import matplotlib.pyplot as plt_module

    style = get_panel_style(panel_or_preset)
    plt_module.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": FALLBACK_SERIF_FONTS,
            "mathtext.fontset": "stix",
            "font.size": style["font_size"],
            "axes.labelsize": style["label_font_size"],
            "axes.titlesize": style["title_font_size"],
            "xtick.labelsize": style["tick_font_size"],
            "ytick.labelsize": style["tick_font_size"],
            "legend.fontsize": style["legend_font_size"],
            "figure.titlesize": style["title_font_size"],
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
        }
    )
    return style_dict(panel_or_preset)


def apply_paper_style(plt_module=None) -> dict[str, int]:
    """Compatibility alias for older plotting scripts."""
    return apply_style("0.5x0.5", plt_module)


def save_panel(fig, path: str | Path, panel_or_preset: str, **kwargs) -> None:
    """Save a panel and a matching vector SVG using the configured style."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    style = get_panel_style(panel_or_preset)
    fixed_layout = bool(kwargs.pop("fixed_layout", True))
    square = kwargs.pop("square", None)
    if fixed_layout and len(fig.axes) == 1:
        apply_fixed_panel_layout(fig, fig.axes[0], panel_or_preset, square=square)
        fit_panel_decorations(fig, fig.axes[0], panel_or_preset, square=square)
        kwargs.pop("bbox_inches", None)
    kwargs.setdefault("dpi", int(style["dpi"]))
    fig.savefig(output_path, **kwargs)
    if output_path.suffix.lower() != ".svg":
        svg_kwargs = dict(kwargs)
        svg_kwargs.pop("dpi", None)
        fig.savefig(output_path.with_suffix(".svg"), **svg_kwargs)


def save_paper_figure(fig, path: str | Path, *, dpi: int = DEFAULT_DPI, **kwargs) -> None:
    """Save a figure in its requested format and as a matching vector SVG."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, **kwargs)
    if output_path.suffix.lower() != ".svg":
        fig.savefig(output_path.with_suffix(".svg"), **kwargs)
