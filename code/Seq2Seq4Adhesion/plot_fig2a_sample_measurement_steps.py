"""
Plot the sample used in Figure 2(a) against measurement steps.

The sample is selected with the same criteria used by
plot_unsteady_force_and_io.py for panel (a) of force_vs_time_unsteady.png.
The generated figures contain:
1. displacement vs time and force vs time, as solid lines
2. displacement, time, and force vs measurement steps, as line-circle plots
"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
SEQ2SEQ_DIR = REPO_ROOT / "data" / "processed" / "seq2seq"
TIME_OUTPUT_PATH = REPO_ROOT / "figures" / "generated" / "fig2a_sample_time_plots.png"
STEPS_OUTPUT_PATH = REPO_ROOT / "figures" / "generated" / "fig2a_sample_measurement_step_plots.png"
PANEL_WIDTH = 4.0
PANEL_HEIGHT = 2.0


def load_seq2seq_data():
    """Load arrays and apply the same outlier removal as the Figure 2 script."""
    time_data = np.loadtxt(SEQ2SEQ_DIR / "slice_1.csv", delimiter=",", skiprows=1)
    displacement_data = np.loadtxt(SEQ2SEQ_DIR / "slice_2.csv", delimiter=",", skiprows=1)
    force_data = np.loadtxt(SEQ2SEQ_DIR / "slice_3.csv", delimiter=",", skiprows=1)

    with h5py.File(SEQ2SEQ_DIR / "simulationtime_vector.h5", "r") as h5_file:
        simulation_times = h5_file["simulationtime"][:].flatten()

    raw_sample_indices = np.arange(time_data.shape[0])
    outlier_indices = [i for i in range(time_data.shape[0]) if np.any(time_data[i] > 300)]
    outlier_indices += [
        i for i in range(displacement_data.shape[0]) if np.any(displacement_data[i] > 200)
    ]

    time_data = np.delete(time_data, outlier_indices, axis=0)
    displacement_data = np.delete(displacement_data, outlier_indices, axis=0)
    force_data = np.delete(force_data, outlier_indices, axis=0)
    simulation_times = np.delete(simulation_times, outlier_indices, axis=0)
    raw_sample_indices = np.delete(raw_sample_indices, outlier_indices, axis=0)

    return time_data, displacement_data, force_data, simulation_times, raw_sample_indices


def signed_log1p(values):
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def nearest_index(metric_x, metric_y, target_x, target_y, used_indices, mask=None):
    """Pick the nearest unused sample to a target point in normalized metric space."""
    candidate_mask = np.ones_like(metric_x, dtype=bool) if mask is None else mask.copy()
    for idx in used_indices:
        candidate_mask[idx] = False

    candidate_indices = np.where(candidate_mask)[0]
    if candidate_indices.size == 0:
        candidate_indices = np.array(
            [idx for idx in range(metric_x.size) if idx not in used_indices],
            dtype=int,
        )

    distances = (
        (metric_x[candidate_indices] - target_x) ** 2
        + (metric_y[candidate_indices] - target_y) ** 2
    )
    return int(candidate_indices[np.argmin(distances)])


def select_fig2a_sample(time_data, force_data):
    """Return the filtered sample index selected for Figure 2(a)."""
    pull_idx = np.argmax(np.abs(force_data), axis=1)
    row_idx = np.arange(force_data.shape[0])
    pull_times = time_data[row_idx, pull_idx]
    pull_forces = force_data[row_idx, pull_idx]

    log_t = np.log10(np.clip(pull_times, 1e-6, None))
    force_metric = signed_log1p(pull_forces)

    log_t_norm = (log_t - log_t.min()) / max(log_t.max() - log_t.min(), 1e-9)
    force_norm = (force_metric - force_metric.min()) / max(
        force_metric.max() - force_metric.min(),
        1e-9,
    )

    short_mask = log_t <= np.quantile(log_t, 0.35)
    weak_force_mask = np.abs(pull_forces) <= np.quantile(np.abs(pull_forces), 0.35)

    return nearest_index(
        log_t_norm,
        force_norm,
        target_x=0.12,
        target_y=0.72,
        used_indices=[],
        mask=short_mask & weak_force_mask,
    )


def set_plot_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 13,
            "axes.titlesize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )


def add_panel_label(ax, panel_label):
    ax.text(
        0.02,
        0.98,
        panel_label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
    )


def plot_time_figures(time_curve, displacement_curve, force_curve, output_path):
    set_plot_style()

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(PANEL_WIDTH, PANEL_HEIGHT * 2),
        sharex=True,
        constrained_layout=True,
    )

    plot_specs = [
        (displacement_curve, r"$\widehat{\delta}$", "#4C9F70", "(a)"),
        (force_curve, r"$\widehat{P}$", "#1f3b73", "(b)"),
    ]

    for ax, (y_values, ylabel, color, panel_label) in zip(axes, plot_specs):
        ax.plot(time_curve, y_values, color=color, linewidth=2.0, linestyle="-")
        add_panel_label(ax, panel_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", alpha=0.18, linewidth=0.7)

    axes[-1].set_xlabel(r"$\widehat{t}$")
    axes[-1].set_xlim(time_curve[0], time_curve[-1])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_measurement_step_figures(time_curve, displacement_curve, force_curve, output_path):
    measurement_steps = np.arange(1, time_curve.size + 1)
    measurement_step_ticks = [50, 70, 120]

    set_plot_style()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(PANEL_WIDTH, PANEL_HEIGHT * 3),
        sharex=True,
        constrained_layout=True,
    )

    plot_specs = [
        (displacement_curve, r"$\widehat{\delta}$", "#4C9F70", "(c)"),
        (time_curve, r"$\widehat{t}$", "#6B6ECF", "(d)"),
        (force_curve, r"$\widehat{P}$", "#1f3b73", "(e)"),
    ]

    for ax, (y_values, ylabel, color, panel_label) in zip(axes, plot_specs):
        ax.plot(
            measurement_steps,
            y_values,
            "-o",
            color=color,
            linewidth=1.5,
            markersize=3.0,
            markerfacecolor="white",
            markeredgewidth=0.9,
        )
        add_panel_label(ax, panel_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", alpha=0.18, linewidth=0.7)

    axes[-1].set_xlabel("Measurement steps")
    axes[-1].set_xlim(measurement_steps[0], measurement_steps[-1])
    axes[-1].set_xticks(measurement_step_ticks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main():
    time_data, displacement_data, force_data, _, raw_sample_indices = load_seq2seq_data()
    sample_idx = select_fig2a_sample(time_data, force_data)
    raw_sample_idx = int(raw_sample_indices[sample_idx])

    plot_time_figures(
        time_curve=time_data[sample_idx],
        displacement_curve=displacement_data[sample_idx],
        force_curve=force_data[sample_idx],
        output_path=TIME_OUTPUT_PATH,
    )
    plot_measurement_step_figures(
        time_curve=time_data[sample_idx],
        displacement_curve=displacement_data[sample_idx],
        force_curve=force_data[sample_idx],
        output_path=STEPS_OUTPUT_PATH,
    )

    print(f"Figure 2(a) filtered sample index: {sample_idx}")
    print(f"Figure 2(a) raw sample index: {raw_sample_idx}")
    print(f"Saved time figure to: {TIME_OUTPUT_PATH}")
    print(f"Saved measurement-step figure to: {STEPS_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
