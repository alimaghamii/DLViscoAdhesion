"""Plot M1-concat validation learning curves for all training-data fractions.

This script only reads saved histories; it never trains or loads a model.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel
from appendix_g11_style import (
    PAPER_100_COLOR, PANEL_LABEL_X, PANEL_LABEL_Y, PANEL_SIZE, apply_shared_axes,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = REPO_ROOT / "results" / "fractions" / "m1_concat"
PAPER_HISTORY_PATH = REPO_ROOT / "results" / "training" / "training_history_model0_concat.json"
OUTPUT_PATH = REPO_ROOT / "figures" / "generated" / "figure_5_m1_fraction_learning_curves.png"
FRACTIONS = [100.0, 75.0, 50.0, 25.0, 12.5, 6.25, 3.125, 1.55125]


def fraction_slug(percent):
    return f"fraction_{percent:g}".replace(".", "p")


def load_curves():
    curves = []
    for percent in FRACTIONS:
        if percent == 100.0:
            with PAPER_HISTORY_PATH.open(encoding="utf-8") as handle:
                history = json.load(handle)
            values = np.asarray(history["val_loss"], dtype=float)
            best_epoch = int(np.argmin(values) + 1)
            curves.append((percent, values, best_epoch))
            continue
        run_dir = ARTIFACT_ROOT / fraction_slug(percent)
        with (run_dir / "history.json").open(encoding="utf-8") as handle:
            history = json.load(handle)
        with (run_dir / "metadata.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        values = np.asarray(history["val_loss"], dtype=float)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"Invalid validation history in {run_dir}")
        if metadata["best_epoch"] != int(np.argmin(values) + 1):
            raise ValueError(f"Best-epoch metadata does not match {run_dir}")
        curves.append((percent, values, metadata["best_epoch"]))
    return curves


def main():
    curves = load_curves()
    apply_paper_style(plt)
    fig, ax = plt.subplots(figsize=figure_size(PANEL_SIZE))
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(curves)))
    colors[0] = matplotlib.colors.to_rgba(PAPER_100_COLOR)
    for (percent, values, best_epoch), color in zip(curves, colors):
        epochs = np.arange(1, values.size + 1)
        ax.plot(epochs, values, color=color, linewidth=1.25)
        ax.scatter(best_epoch, values[best_epoch - 1], color=color, edgecolors="black",
                   linewidths=0.3, s=24, zorder=3)
        display = {100.0: "100%", 75.0: "75%", 50.0: "50%", 25.0: "25%",
                   12.5: "12.5%", 6.25: "6.25%", 3.125: "3.12%",
                   1.55125: "1.55%"}[percent]
        ax.annotate(display, xy=(epochs[-1], values[-1]), xytext=(8, 0),
                    textcoords="offset points", color=color, fontsize=STYLE["annotation"],
                    ha="left", va="center", clip_on=False)

    apply_shared_axes(ax)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.text(PANEL_LABEL_X, PANEL_LABEL_Y, "(b)", transform=ax.transAxes, ha="left", va="top",
            fontsize=STYLE["panel_label"], fontweight="normal")
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.95)
    save_panel(fig, OUTPUT_PATH, PANEL_SIZE, fixed_layout=False)
    plt.close(fig)
    print(f"[INFO] Saved {OUTPUT_PATH} (+ .svg)")


if __name__ == "__main__":
    main()
