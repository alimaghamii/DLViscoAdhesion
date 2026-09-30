"""Reconstruct the analytical part of IJSS Fig. 6 with BEM training data.

The training-data slice is copied from ``aug_comb_1to9.csv`` in the archived
IJSS Zenodo release (10.5281/zenodo.15881603): mu=3.24, k=0.1 and
delta_l approximately 73.  The archive contains training points for n=0.6
and n=1.6 in this slice, but none for n=0.2.

Quick use
---------
Use the JMPS normalization directly::

    python plot_ijss_fig6_pb_sensitivity.py --l0-over-h0 4.252

Derive l0/h0 from alpha (plus mu and R/h0)::

    python plot_ijss_fig6_pb_sensitivity.py --alpha 0.3491

The selected curves are solid.  By default, dashed curves show the archived
IJSS-code conversion l0_eff/h0 = 3.24*pi^(2/3).  Add ``--hide-reference`` to
plot only the selected normalization.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
TRAINING_DATA = SCRIPT_DIR / "data" / "ijss_fig6_training.csv"
ANALYTICAL_DATA = SCRIPT_DIR / "data" / "ijss_pb_analytical.csv"
DEFAULT_OUTPUT = REPO_ROOT / "figures" / "generated" / "ijss_figure_6_pb_sensitivity.png"

# Settings inherited from IJSS Fig. 6 and JMPS Eq. (rate-to-crack-speed fit).
DEFAULT_MU = 3.24
DEFAULT_K = 0.10
DEFAULT_R_OVER_H0 = 100.0
DEFAULT_L0_OVER_H0 = 4.252
DEFAULT_ALPHA = 0.3491
IJSS_CODE_L0_OVER_H0 = DEFAULT_MU * math.pi ** (2.0 / 3.0)
PB_RATE_COEFFICIENT = 2.887
PB_RATE_EXPONENT = 1.171
BETA_LJ = 9.0 * math.sqrt(3.0) / 16.0
N_VALUES = (0.2, 0.6, 1.6)
COLORS = {0.2: "#D55E00", 0.6: "#0072B2", 1.6: "#009E73"}


def l0_over_h0_from_alpha(alpha: float, mu: float, r_over_h0: float) -> float:
    """Return l0/h0 from the PB/LJ stress matching used in JMPS."""
    if alpha <= 0.0 or mu <= 0.0 or r_over_h0 <= 0.0:
        raise ValueError("alpha, mu and R/h0 must all be positive")
    h0_over_l0 = (
        mu ** 1.5
        / math.sqrt(r_over_h0)
        * math.pi
        * alpha**2
        / BETA_LJ**2
    )
    return 1.0 / h0_over_l0


def crack_speed_from_bem_rate(r_hat_h0: np.ndarray, l0_over_h0: float) -> np.ndarray:
    """Apply the JMPS empirical map using r_PB = r_hat_h0/(l0/h0)."""
    if l0_over_h0 <= 0.0:
        raise ValueError("l0/h0 must be positive")
    r_hat_pb = np.asarray(r_hat_h0, dtype=float) / l0_over_h0
    return PB_RATE_COEFFICIENT * r_hat_pb**PB_RATE_EXPONENT


def analytical_curve(
    r_hat_h0: np.ndarray,
    n: float,
    l0_over_h0: float,
    analytical_data: pd.DataFrame,
) -> np.ndarray:
    """Interpolate the archived IJSS PB table after remapping the BEM rate."""
    nu = crack_speed_from_bem_rate(r_hat_h0, l0_over_h0)
    column = f"n_{n:g}"
    if column not in analytical_data:
        raise ValueError(f"Archived PB table has no column {column!r}")
    log_nu_table = np.log10(analytical_data["V_pb"].to_numpy(dtype=float))
    gamma_table = analytical_data[column].to_numpy(dtype=float)
    log_nu = np.log10(nu)
    if np.min(log_nu) < log_nu_table[0] or np.max(log_nu) > log_nu_table[-1]:
        raise ValueError("Requested normalization moves the PB speed outside the archived table")
    return np.interp(log_nu, log_nu_table, gamma_table)


def load_training_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"runload", "mu", "k", "n", "outputAmplification"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Training CSV is missing columns: {sorted(missing)}")
    data = data.copy()
    data["runload"] = data["runload"].abs()
    return data


def load_analytical_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    if "V_pb" not in data:
        raise ValueError("Analytical CSV must contain the archived V_pb column")
    if np.any(np.diff(data["V_pb"].to_numpy(dtype=float)) <= 0.0):
        raise ValueError("Archived V_pb values must be strictly increasing")
    return data


def log_rmse_for_training(
    data: pd.DataFrame,
    analytical_data: pd.DataFrame,
    n: float,
    l0_over_h0: float,
) -> float:
    subset = data[np.isclose(data["n"], n)]
    if subset.empty:
        return float("nan")
    predicted = analytical_curve(
        subset["runload"].to_numpy(), n, l0_over_h0, analytical_data
    )
    observed = subset["outputAmplification"].to_numpy(dtype=float)
    return float(np.sqrt(np.mean((np.log10(predicted) - np.log10(observed)) ** 2)))


def make_plot(
    selected_l0_over_h0: float,
    *,
    normalization_label: str,
    mu: float,
    show_reference: bool,
    output_path: Path,
) -> None:
    training = load_training_data(TRAINING_DATA)
    analytical_data = load_analytical_data(ANALYTICAL_DATA)
    r_values = np.logspace(-2.0, 9.0, 360)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 1.0,
            "legend.fontsize": 8.5,
            "mathtext.fontset": "stix",
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.3))

    for n in N_VALUES:
        color = COLORS[n]
        selected_curve = analytical_curve(
            r_values, n, selected_l0_over_h0, analytical_data
        )
        ax.plot(r_values, selected_curve, color=color, linewidth=2.4, zorder=2)

        if show_reference and not np.isclose(selected_l0_over_h0, IJSS_CODE_L0_OVER_H0):
            reference_curve = analytical_curve(
                r_values, n, IJSS_CODE_L0_OVER_H0, analytical_data
            )
            ax.plot(
                r_values,
                reference_curve,
                color=color,
                linewidth=1.5,
                linestyle="--",
                alpha=0.52,
                zorder=1,
            )

        subset = training[np.isclose(training["n"], n)]
        if not subset.empty:
            ax.scatter(
                subset["runload"],
                subset["outputAmplification"],
                marker="^",
                s=52,
                facecolor=color,
                edgecolor="black",
                linewidth=0.55,
                zorder=3,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-2, 1.0e9)
    ax.set_ylim(0.93, 12.0)
    ax.set_xlabel(r"BEM unloading rate $\widehat{r}_h=r_u\tau_0/h_0$")
    ax.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
    ax.grid(False)
    ax.text(
        0.025,
        0.96,
        rf"$\mu={mu:g},\ k={DEFAULT_K:g},\ \widehat{{\delta}}_l\simeq73$",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    n_handles = [
        Line2D([0], [0], color=COLORS[n], linewidth=2.4, label=rf"$n={n:g}$")
        for n in N_VALUES
    ]
    first_legend = ax.legend(handles=n_handles, loc="center right", frameon=False)
    ax.add_artist(first_legend)

    style_handles = [
        Line2D([0], [0], color="black", linewidth=2.4, label=normalization_label),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            markerfacecolor="0.65",
            markeredgecolor="black",
            markersize=6.5,
            label="BEM training data",
        ),
    ]
    if show_reference and not np.isclose(selected_l0_over_h0, IJSS_CODE_L0_OVER_H0):
        style_handles.insert(
            1,
            Line2D(
                [0],
                [0],
                color="black",
                linewidth=1.5,
                linestyle="--",
                alpha=0.52,
                label=rf"IJSS code: $l_0^{{\rm eff}}/h_0={IJSS_CODE_L0_OVER_H0:.3f}$",
            ),
        )
    ax.legend(handles=style_handles, loc="lower right", frameon=False)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)

    print(f"Selected l0/h0 = {selected_l0_over_h0:.8g} ({normalization_label})")
    print(f"Archived IJSS-code l0_eff/h0 = {IJSS_CODE_L0_OVER_H0:.8g}")
    print("log10-RMSE against available Fig. 6 training data:")
    for n in N_VALUES:
        selected_error = log_rmse_for_training(
            training, analytical_data, n, selected_l0_over_h0
        )
        if math.isnan(selected_error):
            print(f"  n={n:g}: no training points in the archived Fig. 6 slice")
            continue
        message = f"  n={n:g}: selected={selected_error:.5f}"
        if show_reference:
            reference_error = log_rmse_for_training(
                training, analytical_data, n, IJSS_CODE_L0_OVER_H0
            )
            message += f", IJSS-code reference={reference_error:.5f}"
        print(message)
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.with_suffix('.svg')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    normalization = parser.add_mutually_exclusive_group()
    normalization.add_argument(
        "--l0-over-h0",
        type=float,
        help="Set l0/h0 directly (default: 4.252 from the JMPS archived fit).",
    )
    normalization.add_argument(
        "--alpha",
        type=float,
        help="Set alpha and derive l0/h0 from mu and R/h0.",
    )
    parser.add_argument("--r-over-h0", type=float, default=DEFAULT_R_OVER_H0)
    parser.add_argument("--hide-reference", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.alpha is not None:
        ratio = l0_over_h0_from_alpha(args.alpha, DEFAULT_MU, args.r_over_h0)
        label = rf"chosen: $\alpha={args.alpha:g}$, $l_0/h_0={ratio:.3f}$"
    else:
        ratio = DEFAULT_L0_OVER_H0 if args.l0_over_h0 is None else args.l0_over_h0
        label = rf"chosen: $l_0/h_0={ratio:.3f}$"

    make_plot(
        ratio,
        normalization_label=label,
        mu=DEFAULT_MU,
        show_reference=not args.hide_reference,
        output_path=args.output.resolve(),
    )


if __name__ == "__main__":
    main()
