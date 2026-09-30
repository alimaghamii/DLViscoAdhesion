"""Shared layout and axis settings for Appendix Figure G.11 panels."""

from matplotlib.ticker import LogFormatterMathtext, LogLocator

PANEL_SIZE = "0.5x0.5"
X_LIMITS = (-20.0, 640.0)
Y_LIMITS = (2.5e-4, 4.5e-1)
PANEL_LABEL_X = 0.07
PANEL_LABEL_Y = 0.95
PAPER_100_COLOR = "#440154"
DATA_DRIVEN_COLOR = "#56B4E9"


def apply_shared_axes(ax):
    ax.set_yscale("log")
    ax.set_xlim(*X_LIMITS)
    ax.set_ylim(*Y_LIMITS)
    ax.set_xticks([0, 200, 400, 600])
    ax.yaxis.set_major_locator(LogLocator(base=10.0))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.tick_params(axis="y", which="major", labelleft=True)
