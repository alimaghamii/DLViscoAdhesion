"""
plot_data_fraction_test_error.py

Generates Figure 5(d): held-out test MSE for the M1-concat surrogate as a
function of training-set size (paper 100% reference plus reduced-data folds
down to 1.55125%), with the validation and test sets held constant. Reduced
fractions are shown as mean +/- sample standard deviation over five folds.

Reads results/metrics/m1_concat_data_fraction_test_error.json (produced by
train_m1_concat_data_fractions.py) and saves:
    figures/generated/figure_5d.png
    figures/generated/figure_5d.svg
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "results" / "metrics" / "m1_concat_data_fraction_test_error.json"
OUTPUT_PATH = REPO_ROOT / "figures" / "generated" / "figure_5d.png"

M1_CONCAT_COLOR = "#1f77b4"
STD_COLOR = "#4d4d4d"
M1_CONCAT_MARKER = "^"
M1_CONCAT_MARKER_AREA = 32
M1_CONCAT_MARKER_EDGE = {"edgecolors": "black", "linewidths": 0.35}


def main():
    with open(METRICS_PATH, "r") as f:
        results = json.load(f)

    results = sorted(results, key=lambda row: row["fraction_pct"])
    main_model_rows = [
        row for row in results
        if float(row["fraction_pct"]) == 100.0 and row.get("source") == "paper_m1_concat"
    ]
    if len(main_model_rows) != 1:
        raise ValueError("Expected exactly one 100% paper_m1_concat main-model row")

    reduced_rows = [row for row in results if float(row["fraction_pct"]) != 100.0]
    missing = [
        row["fraction_pct"] for row in results
        if "test_mse_symlog_mean" not in row or "test_mse_symlog_std" not in row
    ]
    if missing:
        raise KeyError(f"Missing fold-summary MSE fields for fractions: {missing}")

    fractions = [row["fraction_pct"] for row in results]
    test_mse = [row["test_mse_symlog_mean"] for row in results]
    reduced_fractions = [row["fraction_pct"] for row in reduced_rows]
    reduced_test_mse = [row["test_mse_symlog_mean"] for row in reduced_rows]
    reduced_test_std = [row["test_mse_symlog_std"] for row in reduced_rows]
    reduced_lower = np.subtract(reduced_test_mse, reduced_test_std)
    reduced_upper = np.add(reduced_test_mse, reduced_test_std)

    apply_paper_style(plt)
    fig, ax = plt.subplots(figsize=figure_size("figure_5d"))

    ax.fill_between(
        reduced_fractions, reduced_lower, reduced_upper,
        color=M1_CONCAT_COLOR, alpha=0.16, linewidth=0.0, zorder=1,
        label="Fold std",
    )
    ax.plot(
        fractions, test_mse,
        color=M1_CONCAT_COLOR, linewidth=1.5, linestyle="-", zorder=2,
    )
    ax.scatter(
        fractions, test_mse,
        marker=M1_CONCAT_MARKER, color=M1_CONCAT_COLOR,
        s=M1_CONCAT_MARKER_AREA, **M1_CONCAT_MARKER_EDGE, zorder=3,
        label="M1 Concat",
    )
    ax.errorbar(
        reduced_fractions, reduced_test_mse, yerr=reduced_test_std,
        fmt="none", ecolor=STD_COLOR, elinewidth=1.0,
        capsize=4.0, capthick=1.0, zorder=4,
    )

    ax.set_xlabel("Training-set size (%)")
    ax.set_ylabel("Test loss (MSE)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.2, 120.0)
    ax.set_xticks(fractions)
    labels = {1.55125: "1.55", 3.125: "3.12", 6.25: "6.25", 12.5: "12.5",
              25.0: "25", 50.0: "50", 75.0: "75", 100.0: "100"}
    ax.set_xticklabels([labels.get(float(v), f"{v:.2f}") for v in fractions],
                       rotation=90, ha="center", fontsize=max(STYLE["tick"] - 1, 7))
    # Linear spacing compresses the smallest fractions; use compact type for
    # those labels while retaining every requested tick value.
    for tick, value in zip(ax.xaxis.get_major_ticks(), fractions):
        tick.set_pad(2)
        if float(value) <= 6.25:
            tick.label1.set_fontsize(6)
    ax.text(
        0.94, 0.95, "(d)",
        transform=ax.transAxes, ha="right", va="top",
        fontsize=STYLE["panel_label"], fontweight="normal",
    )
    ax.legend(loc="lower left", frameon=False, fontsize=STYLE["legend"])
    save_panel(fig, OUTPUT_PATH, "figure_5d")
    plt.close(fig)
    print(f"[INFO] Saved {OUTPUT_PATH} (+ .svg)")


if __name__ == "__main__":
    main()
