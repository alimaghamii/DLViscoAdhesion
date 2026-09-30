"""Regenerate the manuscript Tier-1D validation-learning-curve panels.

This focused exporter reads the saved histories and writes Figure 5(a) and
Appendix Figure E10(a,b) without running the unrelated Pareto-metric pipeline.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel


REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS = ["M1", "M2", "M3", "M4", "M5", "M6"]
MODEL_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
]
HISTORY_TEMPLATE = REPO_ROOT / "results" / "training" / "training_history_model{index}_{impl}.json"


def load_histories(implementation):
    histories = []
    for index, model in enumerate(MODELS):
        path = Path(str(HISTORY_TEMPLATE).format(index=index, impl=implementation.lower()))
        with path.open(encoding="utf-8") as handle:
            history = json.load(handle)
        values = np.asarray(history["val_loss"], dtype=float)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"Invalid validation-loss history: {path}")
        histories.append((model, values))
    return histories


def draw_panel(implementation, output_key, panel_label):
    apply_paper_style(plt)
    fig, ax = plt.subplots(figsize=figure_size(output_key))

    for model, color, (_, values) in zip(MODELS, MODEL_COLORS, load_histories(implementation)):
        epochs = np.arange(1, len(values) + 1)
        ax.plot(epochs, values, color=color, linewidth=1.4, alpha=0.95)

        label_index = max(0, min(np.searchsorted(epochs, 336, side="right") - 1, len(epochs) - 1))
        label_x = min(float(epochs[label_index]), 336.0)
        label_y = float(values[label_index])
        label_dx = -2 if label_x > 320 else 2
        label_dy = 6 if implementation == "Concat" and model == "M1" else 0
        ax.annotate(
            model,
            xy=(label_x, label_y),
            xytext=(label_dx, label_dy),
            textcoords="offset points",
            fontsize=STYLE["annotation"],
            ha="right" if label_x > 320 else "left",
            va="center",
            color="black",
            clip_on=True,
        )

    ax.set_xlabel("Epoch", fontsize=STYLE["axis_label"])
    ax.set_ylabel("Validation loss (MSE)", fontsize=STYLE["axis_label"])
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1e-1)
    ax.set_xlim(0, 350)
    ax.set_xticks(np.arange(50, 351, 50))
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", labelsize=STYLE["tick"])
    ax.text(
        0.98,
        0.98 if implementation == "Concat" else 0.94,
        panel_label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=STYLE["panel_label"],
    )
    fig.subplots_adjust(left=0.16, right=0.94 if implementation != "Concat" else 0.96,
                        bottom=0.16 if implementation == "Concat" else 0.22,
                        top=0.96 if implementation == "Concat" else 0.92)
    save_panel(fig, REPO_ROOT / "figures" / "generated" / f"{output_key}.png", output_key)
    plt.close(fig)


def main():
    draw_panel("Concat", "figure_5a", "(a)")
    draw_panel("FiLM", "figure_E10a", "(a)")
    draw_panel("Gated", "figure_E10b", "(b)")


if __name__ == "__main__":
    main()
