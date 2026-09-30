"""Generate the focused DL-vs-JMPS-SLS comparison for balanced family #3."""

from pathlib import Path
import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel, save_paper_figure


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_pb_surrogate_gamma_eff as pb


FOCUS_COUNT = 14
MARKER_POINTS = 120
MARKER_SIZE = 2.6
M1_CONCAT_COLOR = "#1f77b4"
M1_CONCAT_MARKER = "^"
M1_CONCAT_MARKER_AREA = 62
M1_CONCAT_MARKER_EDGE = {
    "edgecolors": "black",
    "linewidths": 0.35,
}
JMPS_SLS_MARKER = "o"
PB_SLS_COLOR = "#56B4E9"
JMPS_REFERENCE_COLOR = "#FF0000"
PB_CRACK_CURVE_COLOR = "#000000"
PB_CURVE_POINTS = 180
# Match the JMPS SLS short-range reference. This is a controlled 1.25%
# extrapolation above the surrogate training maximum, mu=3.2.
PB_FIGURE_FAMILY = pb.ProtocolFamily(
    mu=3.24,
    delta_l=80.0,
    dwell=3.0,
    v_load=1.3895,
)
OUTPUT_PATH = (
    pb.REPO_ROOT
    / "figures"
    / "generated"
    / "pb_surrogate_gamma_eff_high_vload_family3_focus_14.png"
)
GAMMA_PANEL_OUTPUT_PATH = (
    pb.REPO_ROOT
    / "figures"
    / "generated"
    / "pb_surrogate_gamma_eff_high_vload_family3_focus_14_gamma_panel.png"
)
GAMMA_PANEL_Y_LINEAR_OUTPUT_PATH = (
    pb.REPO_ROOT
    / "figures"
    / "generated"
    / "figure_5c_y_linear.png"
)
CRACK_SPEED_OUTPUT_PATH = (
    pb.REPO_ROOT
    / "figures"
    / "generated"
    / "comparison_in_crack_speed_space.png"
)
FOCUS_COLORS = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#6F6F6F",
    "#332288",
    "#882255",
    "#44AA99",
)


def evenly_spaced_indices(total, count):
    """Choose count indices across the full unloading-rate range, including endpoints."""
    if count > total:
        raise ValueError(f"Cannot choose {count} values from {total}.")
    positions = np.linspace(0, total - 1, count)
    indices = np.rint(positions).astype(int)
    if np.unique(indices).size == count:
        return indices

    chosen = []
    all_indices = np.arange(total)
    for position in positions:
        for candidate in all_indices[np.argsort(np.abs(all_indices - position))]:
            candidate = int(candidate)
            if candidate not in chosen:
                chosen.append(candidate)
                break
    return np.array(sorted(chosen), dtype=int)


def resample_parametric_curve(x_values, y_values, n_points=MARKER_POINTS):
    """Sample a plotted curve uniformly by its sequence index."""
    source = np.linspace(0.0, 1.0, len(x_values))
    target = np.linspace(0.0, 1.0, n_points)
    return np.interp(target, source, x_values), np.interp(target, source, y_values)


def selected_family_rows(metadata, selected):
    family_rows = [
        i
        for i, row in enumerate(metadata)
        if row["family_id"] == selected["family_id"]
    ]
    return sorted(family_rows, key=lambda i: metadata[i]["ru_index"])


def plot_family3_figure(
    time_family,
    disp_family,
    force_family,
    gamma_family,
    jmps_reference_rate,
    jmps_reference_gamma,
    pb_curve_rate,
    pb_curve_gamma,
    ru_family,
    crack_speed_family,
    selected,
    indices,
    axis_variant_only=False,
):
    time_plot = time_family[indices]
    disp_plot = disp_family[indices]
    force_plot = force_family[indices]
    gamma_plot = gamma_family[indices]
    ru_plot = ru_family[indices]
    crack_speed_plot = crack_speed_family[indices]

    apply_paper_style(plt)

    fig = plt.figure(figsize=figure_size("0.5x1.0"))
    gs = GridSpec(2, 2, height_ratios=[1.0, 0.78], hspace=0.30, wspace=0.28)
    ax_protocol = fig.add_subplot(gs[0, 0])
    ax_force = fig.add_subplot(gs[0, 1])
    ax_gamma = fig.add_subplot(gs[1, :])

    for i, _r_u in enumerate(ru_plot):
        color = FOCUS_COLORS[i % len(FOCUS_COLORS)]
        time_marker, disp_marker = resample_parametric_curve(time_plot[i], disp_plot[i])
        unload_disp_marker, unload_force_marker = resample_parametric_curve(
            disp_plot[i, pb.N_STEPS - pb.N_UNLOAD :],
            force_plot[i, pb.N_STEPS - pb.N_UNLOAD :],
        )
        ax_protocol.plot(
            time_marker,
            disp_marker,
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE,
            markeredgewidth=0.0,
            color=color,
            alpha=0.9,
        )
        ax_force.plot(
            unload_disp_marker,
            unload_force_marker,
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE,
            markeredgewidth=0.0,
            color=color,
            alpha=0.9,
        )

    ax_gamma.loglog(
        jmps_reference_rate,
        jmps_reference_gamma,
        color=PB_SLS_COLOR,
        linewidth=1.8,
        linestyle="--",
        marker=JMPS_SLS_MARKER,
        markersize=6.0,
        markerfacecolor=PB_SLS_COLOR,
        markeredgecolor="#1f1f1f",
        markeredgewidth=0.45,
    )
    ax_gamma.loglog(pb_curve_rate, pb_curve_gamma, color=PB_SLS_COLOR, linewidth=2.7)
    ax_gamma.scatter(
        ru_plot,
        gamma_plot,
        marker=M1_CONCAT_MARKER,
        color=M1_CONCAT_COLOR,
        s=M1_CONCAT_MARKER_AREA,
        **M1_CONCAT_MARKER_EDGE,
        zorder=3,
    )
    ax_gamma.set_xscale("log")
    ax_gamma.set_yscale("log")

    ax_protocol.set_box_aspect(1)
    ax_force.set_box_aspect(1)

    ax_protocol.text(
        0.985,
        0.985,
        "(a)",
        transform=ax_protocol.transAxes,
        ha="right",
        va="top",
        fontsize=STYLE["panel_label"],
        fontweight="normal",
    )
    ax_force.text(
        0.985,
        0.985,
        "(b)",
        transform=ax_force.transAxes,
        ha="right",
        va="top",
        fontsize=STYLE["panel_label"],
        fontweight="normal",
    )
    ax_gamma.text(
        0.008,
        0.985,
        "(c)",
        transform=ax_gamma.transAxes,
        ha="left",
        va="top",
        fontsize=STYLE["panel_label"],
        fontweight="normal",
    )

    ax_protocol.set_xlabel(r"Time $\widehat{t}$")
    ax_protocol.set_ylabel(r"Indentation $\widehat{\delta}$")
    ax_force.set_xlabel(r"Indentation $\widehat{\delta}$")
    ax_force.set_ylabel(r"Predicted force $\widehat{P}$")
    ax_gamma.set_xlabel(r"Unloading rate $\widehat{v}_U$")
    ax_gamma.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=PB_SLS_COLOR,
            linewidth=2.7,
            label=rf"PB SLS, $l_0/h_0={pb.PB_C2:.3f}$",
        ),
        Line2D(
            [0],
            [0],
            color=PB_SLS_COLOR,
            linewidth=1.8,
            linestyle="--",
            marker=JMPS_SLS_MARKER,
            markerfacecolor=PB_SLS_COLOR,
            markeredgecolor="#1f1f1f",
            markersize=7.0,
            label="JMPS SLS reference",
        ),
        Line2D(
            [0],
            [0],
            marker=M1_CONCAT_MARKER,
            color="black",
            markerfacecolor=M1_CONCAT_COLOR,
            markeredgecolor="black",
            linestyle="none",
            markersize=6.5,
            label="M1 Concat",
        ),
    ]
    ax_gamma.legend(handles=legend_handles, loc="lower right", frameon=False)

    for axis in (ax_protocol, ax_force, ax_gamma):
        axis.grid(True, which="both", linestyle=":", linewidth=0.55, alpha=0.55)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not axis_variant_only:
        save_paper_figure(fig, OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig_gamma, ax_gamma_only = plt.subplots(figsize=figure_size("figure_5c"))
    ax_gamma_only.loglog(
        jmps_reference_rate,
        jmps_reference_gamma,
        color=PB_SLS_COLOR,
        linewidth=1.8,
        linestyle="--",
        marker=JMPS_SLS_MARKER,
        markersize=6.0,
        markerfacecolor=PB_SLS_COLOR,
        markeredgecolor="#1f1f1f",
        markeredgewidth=0.45,
    )
    ax_gamma_only.loglog(pb_curve_rate, pb_curve_gamma, color=PB_SLS_COLOR, linewidth=2.7)
    ax_gamma_only.scatter(
        ru_plot,
        gamma_plot,
        marker=M1_CONCAT_MARKER,
        color=M1_CONCAT_COLOR,
        s=M1_CONCAT_MARKER_AREA,
        **M1_CONCAT_MARKER_EDGE,
        zorder=3,
    )
    ax_gamma_only.set_xscale("log")
    ax_gamma_only.set_yscale("log")
    visible_reference = (
        (jmps_reference_rate >= pb.RU_VALUES[0])
        & (jmps_reference_rate <= pb.RU_VALUES[-1])
    )
    y_values = np.concatenate(
        [
            np.asarray(jmps_reference_gamma[visible_reference], dtype=float),
            np.asarray(gamma_plot, dtype=float),
        ]
    )
    y_values = y_values[np.isfinite(y_values) & (y_values > 0.0)]
    ax_gamma_only.set_xlim(float(pb.RU_VALUES[0]) * 0.90, float(pb.RU_VALUES[-1]) * 1.10)
    ax_gamma_only.set_ylim(float(np.min(y_values)) * 0.82, float(np.max(y_values)) * 1.30)
    ax_gamma_only.set_xlabel(r"Unloading rate $\widehat{v}_U$")
    ax_gamma_only.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
    ax_gamma_only.text(
        0.02,
        0.96,
        "(c)",
        transform=ax_gamma_only.transAxes,
        ha="left",
        va="top",
        fontsize=STYLE["panel_label"],
        fontweight="normal",
    )
    ax_gamma_only.legend(handles=legend_handles, loc="lower right", frameon=False)
    ax_gamma_only.grid(False)
    fig_gamma.subplots_adjust(left=0.075, right=0.975, bottom=0.30, top=0.90)
    if axis_variant_only:
        ax_gamma_only.set_yscale("linear")
        ax_gamma_only.set_ylim(0.0, float(np.max(y_values)) * 1.10)
        save_panel(
            fig_gamma,
            GAMMA_PANEL_Y_LINEAR_OUTPUT_PATH,
            "figure_5c",
        )
    else:
        save_paper_figure(fig_gamma, GAMMA_PANEL_OUTPUT_PATH, dpi=300)
    plt.close(fig_gamma)

    if not axis_variant_only:
        jmps_crack_speed, jmps_crack_gamma = pb.load_jmps_sls_crack_speed_reference()
        pb_crack_speed = np.logspace(-1.5, 4.6, PB_CURVE_POINTS)
        pb_crack_gamma = np.array(
            [pb.gamma_eff_pb_sls(pb.PB_K, speed) for speed in pb_crack_speed],
            dtype=float,
        )
        fig_crack, ax_crack = plt.subplots(figsize=figure_size("figure_5c"))
        ax_crack.loglog(
            pb_crack_speed,
            pb_crack_gamma,
            color=PB_CRACK_CURVE_COLOR,
            linewidth=2.7,
        )
        ax_crack.loglog(
            jmps_crack_speed,
            jmps_crack_gamma,
            color=JMPS_REFERENCE_COLOR,
            linewidth=0.0,
            linestyle="none",
            marker="s",
            markersize=6.0,
            markerfacecolor=JMPS_REFERENCE_COLOR,
            markeredgecolor="#1f1f1f",
            markeredgewidth=0.45,
        )
        ax_crack.scatter(
            crack_speed_plot,
            gamma_plot,
            marker=M1_CONCAT_MARKER,
            color=M1_CONCAT_COLOR,
            s=M1_CONCAT_MARKER_AREA,
            **M1_CONCAT_MARKER_EDGE,
            zorder=3,
        )
        ax_crack.set_xlim(3.0e-2, float(crack_speed_plot[-1]) * 1.08)
        crack_y = np.concatenate([pb_crack_gamma, jmps_crack_gamma, gamma_plot])
        crack_y = crack_y[np.isfinite(crack_y) & (crack_y > 0.0)]
        ax_crack.set_ylim(float(np.min(crack_y)) * 0.82, float(np.max(crack_y)) * 1.30)
        ax_crack.set_xlabel(r"Crack velocity $\widetilde{v}_c$")
        ax_crack.set_ylabel(r"$\widehat{\Gamma}_{\mathrm{eff}}$")
        ax_crack.text(
            0.02,
            0.96,
            "(c)",
            transform=ax_crack.transAxes,
            ha="left",
            va="top",
            fontsize=STYLE["panel_label"],
            fontweight="normal",
        )
        crack_legend_handles = [
            Line2D(
                [0],
                [0],
                color=PB_CRACK_CURVE_COLOR,
                linewidth=2.7,
                label="Persson & Brener [26]",
            ),
            Line2D(
                [0],
                [0],
                color=JMPS_REFERENCE_COLOR,
                linewidth=0.0,
                linestyle="none",
                marker="s",
                markerfacecolor=JMPS_REFERENCE_COLOR,
                markeredgecolor="#1f1f1f",
                markeredgewidth=0.45,
                markersize=6.0,
                label="Maghami et al. [19]",
            ),
            Line2D(
                [0],
                [0],
                marker=M1_CONCAT_MARKER,
                color="none",
                markerfacecolor=M1_CONCAT_COLOR,
                markeredgecolor="#1f1f1f",
                markeredgewidth=0.55,
                linestyle="none",
                markersize=6.5,
                label="M1 Concat",
            ),
        ]
        ax_crack.legend(handles=crack_legend_handles, loc="lower right", frameon=False)
        ax_crack.grid(False)
        fig_crack.subplots_adjust(left=0.075, right=0.975, bottom=0.30, top=0.90)
        save_paper_figure(fig_crack, CRACK_SPEED_OUTPUT_PATH, dpi=300)
        save_panel(fig_crack, CRACK_SPEED_OUTPUT_PATH, "figure_5c")
        save_panel(
            fig_crack,
            pb.REPO_ROOT / "figures" / "generated" / "figure_5c.png",
            "figure_5c",
        )
        plt.close(fig_crack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--axis-variant-only",
        action="store_true",
        help="Write only the Figure 5c linear-y variant, preserving standard outputs.",
    )
    args = parser.parse_args()
    jmps_reference_rate, jmps_reference_gamma = pb.load_jmps_sls_reference()
    pb_curve_rate = np.logspace(-1.0, 3.0, PB_CURVE_POINTS)
    pb_curve_gamma = np.array(
        [pb.gamma_eff_pb_sls(pb.PB_K, nu) for nu in pb.ru_to_pb_nu(pb_curve_rate)],
        dtype=float,
    )
    unload_start = pb.N_STEPS - pb.N_UNLOAD

    jmps_inset_rate, jmps_inset_crack_speed = pb.load_jmps_sls_inset_pairs()
    in_training_range = (
        (jmps_inset_rate >= pb.TRAINING_BOUNDS["v_unload"][0])
        & (jmps_inset_rate <= pb.TRAINING_BOUNDS["v_unload"][1])
    )
    ru_family = jmps_inset_rate[in_training_range]
    crack_speed_family = jmps_inset_crack_speed[in_training_range]
    if ru_family.size != FOCUS_COUNT:
        raise AssertionError(
            f"Expected {FOCUS_COUNT} JMPS inset pairs in the trained rate range, "
            f"got {ru_family.size}."
        )

    time_family, disp_family, tabor_family, custom_metadata, _ = pb.build_protocol_arrays(
        expected_families=1,
        r_u_values=ru_family,
        families=[PB_FIGURE_FAMILY],
        allow_mu_extrapolation=True,
    )
    x_seq_family, x_tab_family = pb.prepare_features(
        time_family,
        disp_family,
        tabor_family,
    )
    force_family = pb.predict_force(x_seq_family, x_tab_family)
    gamma_family = np.max(force_family[:, unload_start:], axis=1) / pb.PULL_OFF_TO_GAMMA
    if not np.allclose(
        ru_family,
        np.array([row["v_unload"] for row in custom_metadata], dtype=float),
        rtol=0.0,
        atol=0.0,
    ):
        raise AssertionError("Custom M1 protocols do not retain the selected JMPS rates.")
    indices = np.arange(ru_family.size, dtype=int)

    plot_family3_figure(
        time_family,
        disp_family,
        force_family,
        gamma_family,
        jmps_reference_rate,
        jmps_reference_gamma,
        pb_curve_rate,
        pb_curve_gamma,
        ru_family,
        crack_speed_family,
        {
            "mu": PB_FIGURE_FAMILY.mu,
            "delta_l": PB_FIGURE_FAMILY.delta_l,
            "dwell": PB_FIGURE_FAMILY.dwell,
            "v_load": PB_FIGURE_FAMILY.v_load,
        },
        indices,
        axis_variant_only=args.axis_variant_only,
    )
    print(
        "Figure 5(c) M1-concat protocols: "
        f"mu={PB_FIGURE_FAMILY.mu}, delta_l={PB_FIGURE_FAMILY.delta_l}, "
        f"dwell={PB_FIGURE_FAMILY.dwell}, v_load={PB_FIGURE_FAMILY.v_load}"
    )
    saved_path = GAMMA_PANEL_Y_LINEAR_OUTPUT_PATH if args.axis_variant_only else OUTPUT_PATH
    print(f"Saved figure: {saved_path}")
    if not args.axis_variant_only:
        print(f"Saved crack-speed comparison: {CRACK_SPEED_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
