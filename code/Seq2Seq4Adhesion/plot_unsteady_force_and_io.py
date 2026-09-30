import numpy as np
import h5py
from paper_figure_style import STYLE, apply_paper_style, apply_style, figure_size, save_panel, save_paper_figure
from utilities_unsteady import sym_log
from utilities_unsteady import recommend_log_transform_numpy
import pandas as pd
from utilities_unsteady import visualize_flat_distribution
import os
os.system('cls' if os.name == 'nt' else 'clear')
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import EngFormatter, MaxNLocator
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, InputLayer, Dense, TimeDistributed
import tensorflow as tf
from tensorflow.keras.models import load_model
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
# from utilities_unsteady import set_latex_axis_style
from utilities_unsteady import plot_y_vs_x_colormap
from utilities_unsteady import PullOffTimeMAE
import json
import joblib
from sklearn.preprocessing import StandardScaler
from utilities_unsteady import tcn_block
from tensorflow.keras.layers import Conv1D, LayerNormalization, Activation, Dropout, Add
from utilities_unsteady import encoder_block
from tensorflow.keras.layers import MaxPooling1D 

"""
main_unsteady.py
This is the main program for Seq2Seq adhesion of Hertzian program.
Author: Ali Maghami
Description:
This script loads u nsteady data from CSV files and checks the dimensions of the data.
It ensures that the sizes of the time, displacement, force, and Tabor parameter data are consistent.
Usage:
- Ensure the CSV files are located in the specified file paths.
- Run the script to load the data and verify the dimensions.
"""

# Define the file paths
file_paths = [
    'data/processed/seq2seq/slice_1.csv',
    'data/processed/seq2seq/slice_2.csv',
    'data/processed/seq2seq/slice_3.csv',
    'data/processed/seq2seq/slice_4.csv'
]

# Load the CSV files into numpy arrays
time_data = np.loadtxt(file_paths[0], delimiter=',', skiprows=1)
displacement_data = np.loadtxt(file_paths[1], delimiter=',', skiprows=1)
force_data = np.loadtxt(file_paths[2], delimiter=',', skiprows=1)
tabor_param_data = np.loadtxt(file_paths[3], delimiter=',', skiprows=1)

# Load simulation time data from HDF5 file
with h5py.File('data/processed/seq2seq/simulationtime_vector.h5', 'r') as f:
    simulation_times = f['simulationtime'][:].flatten()

# Identify the indices of samples with any component in time_data exceeding 300
outlier_indices = [i for i in range(time_data.shape[0]) if np.any(time_data[i] > 300)]
# Identify the indices of samples with displacement_data exceeding 200
outlier_indices += [i for i in range(displacement_data.shape[0]) if np.any(displacement_data[i] > 200)]
# Remove the outlier samples from all datasets
time_data = np.delete(time_data, outlier_indices, axis=0)
displacement_data = np.delete(displacement_data, outlier_indices, axis=0)
force_data = np.delete(force_data, outlier_indices, axis=0)
tabor_param_data = np.delete(tabor_param_data, outlier_indices, axis=0)
simulation_times = np.delete(simulation_times, outlier_indices, axis=0)

print(f"Removed {len(outlier_indices)} outlier sample(s).")


apply_paper_style(plt)


def add_pulloff_zoom(ax, time_curve, force_curve, pull_idx, color):
    """Inset zoom for the near-pull-off regime on a linear time axis."""
    window = max(20, int(0.14 * (pull_idx + 1)))
    start_idx = max(0, pull_idx - window)
    x_zoom = time_curve[start_idx:pull_idx + 1]
    y_zoom = force_curve[start_idx:pull_idx + 1]
    if x_zoom.size < 3:
        return

    x_min = float(np.min(x_zoom))
    x_max = float(np.max(x_zoom))
    y_min = float(np.min(y_zoom))
    y_max = float(np.max(y_zoom))
    if not np.isfinite(x_min) or not np.isfinite(x_max) or not np.isfinite(y_min) or not np.isfinite(y_max):
        return

    inset = inset_axes(ax, width="46%", height="36%", loc="upper right", borderpad=0.8)
    inset.plot(x_zoom, y_zoom, color=color, linewidth=1.2)
    inset.set_xlim(max(0.0, x_min - 0.03 * (x_max - x_min + 1e-12)), x_max + 0.03 * (x_max - x_min + 1e-12))
    y_pad = max(0.08 * (y_max - y_min + 1e-12), 0.06 * max(abs(y_min), abs(y_max), 1.0))
    inset.set_ylim(min(0.0, y_min) - y_pad, max(0.0, y_max) + y_pad)
    inset.tick_params(axis='both', which='major', labelsize=7, length=2)
    for spine in inset.spines.values():
        spine.set_linewidth(0.8)


def percentile_envelope(data, lower=10, upper=90):
    """Return a subtle percentile band that summarizes the full dataset."""
    lower_band = np.percentile(data, lower, axis=0)
    upper_band = np.percentile(data, upper, axis=0)
    return lower_band, upper_band


def signed_log1p(values):
    """Compact signed transform used for representative-case selection."""
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def nearest_index(metric_x, metric_y, target_x, target_y, used_indices, mask=None):
    """Pick the nearest unused sample to a target point in normalized metric space."""
    candidate_mask = np.ones_like(metric_x, dtype=bool) if mask is None else mask.copy()
    for idx in used_indices:
        candidate_mask[idx] = False

    candidate_indices = np.where(candidate_mask)[0]
    if candidate_indices.size == 0:
        candidate_indices = np.array([idx for idx in range(metric_x.size) if idx not in used_indices], dtype=int)

    distances = (metric_x[candidate_indices] - target_x) ** 2 + (metric_y[candidate_indices] - target_y) ** 2
    return int(candidate_indices[np.argmin(distances)])


def select_representative_samples_for_panel(panel_data, forced_sample_idx=None):
    """Select six panel samples, including extremes and envelope-dominant cases."""
    terminal_values = panel_data[:, -1]
    amplitudes = np.max(panel_data, axis=1) - np.min(panel_data, axis=1)
    mean_values = np.mean(panel_data, axis=1)

    terminal_norm = (terminal_values - terminal_values.min()) / max(terminal_values.max() - terminal_values.min(), 1e-9)
    amplitude_norm = (amplitudes - amplitudes.min()) / max(amplitudes.max() - amplitudes.min(), 1e-9)
    mean_norm = (mean_values - mean_values.min()) / max(mean_values.max() - mean_values.min(), 1e-9)

    min_sample_idx = int(np.unravel_index(np.argmin(panel_data), panel_data.shape)[0])
    max_sample_idx = int(np.unravel_index(np.argmax(panel_data), panel_data.shape)[0])
    envelope_min_indices = np.argmin(panel_data, axis=0)
    envelope_max_indices = np.argmax(panel_data, axis=0)
    min_envelope_counts = np.bincount(envelope_min_indices, minlength=panel_data.shape[0])
    max_envelope_counts = np.bincount(envelope_max_indices, minlength=panel_data.shape[0])
    min_envelope_dominant_idx = int(np.argmax(min_envelope_counts))
    max_envelope_dominant_idx = int(np.argmax(max_envelope_counts))

    low_terminal = terminal_values <= np.quantile(terminal_values, 0.3)
    high_terminal = terminal_values >= np.quantile(terminal_values, 0.7)
    low_amplitude = amplitudes <= np.quantile(amplitudes, 0.3)
    high_amplitude = amplitudes >= np.quantile(amplitudes, 0.7)
    central_mean = (mean_values >= np.quantile(mean_values, 0.4)) & (mean_values <= np.quantile(mean_values, 0.6))

    selection_specs = [
        (0.12, 0.18, low_terminal & low_amplitude),
        (0.28, 0.82, low_terminal & high_amplitude),
        (0.50, 0.50, central_mean),
        (0.62, 0.45, high_terminal & central_mean),
        (0.90, 0.88, high_terminal & high_amplitude),
    ]

    chosen = []
    if forced_sample_idx is not None:
        chosen.append(int(forced_sample_idx))

    for idx in (min_sample_idx, max_sample_idx, max_envelope_dominant_idx, min_envelope_dominant_idx):
        if idx not in chosen:
            chosen.append(idx)

    for target_terminal, target_amplitude, mask in selection_specs:
        if len(chosen) >= 6:
            break
        idx = nearest_index(terminal_norm, amplitude_norm, target_terminal, target_amplitude, chosen, mask=mask)
        chosen.append(idx)

    if len(set(chosen)) < 6:
        fallback_specs = [
            (0.15, 0.25),
            (0.35, 0.75),
            (0.50, 0.50),
            (0.65, 0.35),
            (0.88, 0.85),
        ]
        for target_terminal, target_amplitude in fallback_specs:
            if len(chosen) >= 6:
                break
            idx = nearest_index(terminal_norm, amplitude_norm, target_terminal, target_amplitude, chosen)
            chosen.append(idx)

    return chosen


def select_diverse_samples_for_panel(panel_data, n_samples=4, forced_sample_idx=None):
    """Select a small set of visually separated curves for uncluttered overlays."""
    panel_data = np.asarray(panel_data, dtype=float)
    terminal_values = panel_data[:, -1]
    amplitudes = np.max(panel_data, axis=1) - np.min(panel_data, axis=1)
    mean_values = np.mean(panel_data, axis=1)
    min_values = np.min(panel_data, axis=1)
    max_values = np.max(panel_data, axis=1)

    features = np.column_stack([
        terminal_values,
        amplitudes,
        mean_values,
        min_values,
        max_values,
    ])
    feature_min = np.min(features, axis=0)
    feature_range = np.maximum(np.max(features, axis=0) - feature_min, 1e-9)
    feature_norm = (features - feature_min) / feature_range

    curve_min = float(np.min(panel_data))
    curve_range = max(float(np.max(panel_data) - curve_min), 1e-9)
    curve_norm = (panel_data - curve_min) / curve_range

    chosen = []
    if forced_sample_idx is not None:
        chosen.append(int(forced_sample_idx))
    else:
        chosen.append(int(np.argmin(mean_values)))

    while len(chosen) < min(n_samples, panel_data.shape[0]):
        best_idx = None
        best_score = -np.inf
        for candidate_idx in range(panel_data.shape[0]):
            if candidate_idx in chosen:
                continue
            feature_dist = np.min(
                np.linalg.norm(feature_norm[candidate_idx] - feature_norm[chosen], axis=1)
            )
            curve_dist = np.min(
                np.sqrt(np.mean((curve_norm[candidate_idx] - curve_norm[chosen]) ** 2, axis=1))
            )
            score = feature_dist + 0.6 * curve_dist
            if score > best_score:
                best_score = score
                best_idx = candidate_idx
        chosen.append(int(best_idx))

    return chosen


def select_quantile_spread_samples_for_panel(panel_data, n_samples=4, metric='mean', forced_sample_idx=None):
    """Select curves near evenly spaced quantiles of a chosen panel metric."""
    panel_data = np.asarray(panel_data, dtype=float)
    metric_values = {
        'terminal': panel_data[:, -1],
        'amplitude': np.max(panel_data, axis=1) - np.min(panel_data, axis=1),
        'mean': np.mean(panel_data, axis=1),
        'minimum': np.min(panel_data, axis=1),
    }[metric]

    quantiles = np.linspace(0.02, 0.98, n_samples)
    chosen = []
    if forced_sample_idx is not None:
        chosen.append(int(forced_sample_idx))

    for quantile in quantiles:
        if len(chosen) >= min(n_samples, panel_data.shape[0]):
            break
        target = np.quantile(metric_values, quantile)
        ranked_indices = np.argsort(np.abs(metric_values - target))
        for candidate_idx in ranked_indices:
            candidate_idx = int(candidate_idx)
            if candidate_idx not in chosen:
                chosen.append(candidate_idx)
                break

    return chosen


def select_target_metric_samples_for_panel(panel_data, targets, metric='mean'):
    """Select curves closest to explicit visual target levels."""
    panel_data = np.asarray(panel_data, dtype=float)
    metric_values = {
        'terminal': panel_data[:, -1],
        'maximum': np.max(panel_data, axis=1),
        'mean': np.mean(panel_data, axis=1),
        'minimum': np.min(panel_data, axis=1),
    }[metric]

    chosen = []
    for target in targets:
        ranked_indices = np.argsort(np.abs(metric_values - target))
        for candidate_idx in ranked_indices:
            candidate_idx = int(candidate_idx)
            if candidate_idx not in chosen:
                chosen.append(candidate_idx)
                break

    return chosen


def sample_color_palette():
    """Colorblind-friendly palette for representative curves."""
    return ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']


def fill_phase_envelope(ax, x, lower_band, upper_band, color):
    """Fill one panel envelope with phase-specific alpha levels."""
    phase_spans = [
        (0, 50, 0.10),
        (50, 70, 0.20),
        (70, x[-1], 0.10),
    ]
    for start, end, alpha in phase_spans:
        phase_mask = (x >= start) & (x <= end)
        ax.fill_between(
            x[phase_mask],
            lower_band[phase_mask],
            upper_band[phase_mask],
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=0,
        )


def plot_panel_envelope_and_samples(
    ax,
    data,
    panel_color,
    ylabel,
    panel_label,
    xlabel=None,
    yticks=None,
    yticklabels=None,
    ylimit_expansion=0.0,
    ylim_top=None,
    forced_sample_idx=None,
    drop_selected_curve=None,
    representative_count=None,
    selection_strategy='default',
    quantile_metric='mean',
    target_metric=None,
    target_values=None,
):
    """Plot a min-max fade band with six selected panel-specific samples."""
    x = np.arange(data.shape[1])
    lower_band = np.min(data, axis=0)
    upper_band = np.max(data, axis=0)

    fill_phase_envelope(ax, x, lower_band, upper_band, panel_color)

    if selection_strategy == 'target_values':
        selected_indices = select_target_metric_samples_for_panel(
            data,
            targets=target_values,
            metric=target_metric,
        )
    elif selection_strategy == 'quantile_spread':
        selected_indices = select_quantile_spread_samples_for_panel(
            data,
            n_samples=representative_count or 4,
            metric=quantile_metric,
            forced_sample_idx=forced_sample_idx,
        )
    elif selection_strategy == 'diverse':
        selected_indices = select_diverse_samples_for_panel(
            data,
            n_samples=representative_count or 4,
            forced_sample_idx=forced_sample_idx,
        )
    else:
        selected_indices = select_representative_samples_for_panel(data, forced_sample_idx=forced_sample_idx)

    if drop_selected_curve == 'middle':
        selected_means = np.mean(data[selected_indices], axis=1)
        sorted_positions = np.argsort(selected_means)
        selected_indices.pop(int(sorted_positions[len(sorted_positions) // 2]))
    elif drop_selected_curve == 'second_lowest':
        selected_levels = data[selected_indices, 0]
        sorted_positions = np.argsort(selected_levels)
        if len(sorted_positions) > 1:
            selected_indices.pop(int(sorted_positions[1]))
    elif drop_selected_curve == 'level_0p2_to_0p5':
        selected_levels = data[selected_indices, 0]
        matching_positions = np.where((selected_levels >= 0.2) & (selected_levels <= 0.5))[0]
        if matching_positions.size > 0:
            selected_indices.pop(int(matching_positions[0]))

    if representative_count is not None:
        selected_indices = selected_indices[:representative_count]

    colors = sample_color_palette()
    for curve_idx, sample_idx in enumerate(selected_indices):
        ax.plot(x, data[sample_idx], color=colors[curve_idx], linewidth=1.0, marker='o', markersize=2.4, markevery=1, alpha=0.95, zorder=2)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=STYLE["axis_label"])
    if yticks is not None:
        ax.set_yticks(yticks)
    if yticklabels is not None:
        ax.set_yticklabels(yticklabels)
    if ylimit_expansion > 0.0:
        y_min = float(np.min(lower_band))
        y_max = float(np.max(upper_band))
        y_pad = 0.5 * ylimit_expansion * (y_max - y_min + 1e-12)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
    if ylim_top is not None:
        ax.set_ylim(top=ylim_top)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(True, which='major', alpha=0.14, linewidth=0.6)
    ax.tick_params(axis='both', which='major', labelsize=STYLE["tick"])


def add_force_phase_markers(ax):
    """Add load/dwell/unload boundary markers without text labels."""
    phase_boundaries = [50, 70]

    for boundary in phase_boundaries:
        ax.axvline(boundary, color='0.35', linestyle=':', linewidth=0.8, alpha=0.45, zorder=1)


def add_group_frame(
    fig,
    axes_group,
    label,
    frame_label,
    label_x=0.070,
    label_fontsize=STYLE["axis_label"],
    frame_label_fontsize=STYLE["panel_label"],
):
    """Draw a manuscript-style group frame and vertical group label."""
    positions = [ax.get_position() for ax in axes_group]
    x0 = 0.015
    x1 = 0.985
    y0 = min(pos.y0 for pos in positions) - 0.006
    y1 = max(pos.y1 for pos in positions) + 0.006

    background = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        linewidth=0,
        edgecolor='none',
        facecolor='#f7f7f7',
        transform=fig.transFigure,
        clip_on=False,
        zorder=-10,
    )
    fig.add_artist(background)

    frame = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle="round,pad=0.004,rounding_size=0.006",
        linewidth=1.1,
        edgecolor='black',
        facecolor='none',
        transform=fig.transFigure,
        clip_on=False,
        zorder=10,
    )
    fig.add_artist(frame)
    fig.text(
        label_x,
        0.5 * (y0 + y1),
        label,
        rotation=90,
        va='center',
        ha='center',
        fontsize=label_fontsize,
    )
    fig.text(
        x1 - 0.020,
        y1 - 0.018,
        frame_label,
        va='top',
        ha='right',
        fontsize=frame_label_fontsize,
    )


def build_raw_inputs_outputs_overlay(time_arr, displacement_arr, tabor_arr, force_arr, output_path):
    """Create one four-panel overlay containing inputs and force output."""
    text_size = STYLE["axis_label"]
    fig, axes = plt.subplots(4, 1, figsize=figure_size("0.5x1.0"), sharex=True)

    plot_panel_envelope_and_samples(
        axes[0],
        time_arr,
        panel_color='#6B6ECF',
        ylabel='$\\widehat{t}$',
        panel_label='(a)',
        representative_count=4,
        selection_strategy='target_values',
        target_metric='terminal',
        target_values=[0, 120, 200, 270],
    )
    plot_panel_envelope_and_samples(
        axes[1],
        displacement_arr,
        panel_color='#4C9F70',
        ylabel='$\\widehat{\\delta}$',
        panel_label='(b)',
        representative_count=4,
        selection_strategy='target_values',
        target_metric='maximum',
        target_values=[2, 40, 70, 100],
    )
    plot_panel_envelope_and_samples(
        axes[2],
        tabor_arr,
        panel_color='#B07AA1',
        ylabel='$\\mu$',
        panel_label='(c)',
        representative_count=4,
        selection_strategy='target_values',
        target_metric='mean',
        target_values=[0.4, 1.2, 1.9, 3.2],
    )
    plot_panel_envelope_and_samples(
        axes[3],
        force_arr,
        panel_color='#6E7DBA',
        ylabel='$\\widehat{P}$',
        panel_label='(d)',
        xlabel='Measurement steps',
        yticks=[0, -1e4, -2e4, -3e4],
        yticklabels=[r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'],
        representative_count=4,
        selection_strategy='target_values',
        target_metric='minimum',
        target_values=[0, -5e3, -1.6e4, -3.4e4],
    )
    axes[3].yaxis.set_major_formatter(EngFormatter())
    add_force_phase_markers(axes[3])

    for ax in axes:
        ax.set_xlim(0, 120)
        ax.set_xticks(np.arange(0, 121, 20))
        ax.tick_params(axis='both', which='major', labelsize=text_size)
        ax.yaxis.label.set_size(text_size)
        ax.xaxis.label.set_size(text_size)

    fig.align_ylabels()
    fig.tight_layout(rect=[0.135, 0.045, 0.900, 0.990], h_pad=1.10)
    for ax in axes:
        pos = ax.get_position()
        ax.set_position([0.235, pos.y0, 0.690, pos.height])
    add_group_frame(fig, [axes[0], axes[1]], "sequence input", "(a)")
    add_group_frame(fig, [axes[2]], "Tabor parameter\n(static feature)", "(b)")
    add_group_frame(fig, [axes[3]], "output", "(c)")
    save_paper_figure(fig, output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_spread_and_curves(ax, data, selected_indices, panel_color, ylabel, panel_label, xlabel=None):
    """Plot a subtle percentile envelope with four representative curves on top."""
    x = np.arange(data.shape[1])
    lower_band, upper_band = percentile_envelope(data, 10, 90)
    ax.fill_between(x, lower_band, upper_band, color=panel_color, alpha=0.14, linewidth=0, zorder=0)

    colors = sample_color_palette()
    for curve_idx, sample_idx in enumerate(selected_indices):
        ax.plot(x, data[sample_idx], color=colors[curve_idx], linewidth=1.9, zorder=2)

    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.grid(True, which='major', alpha=0.14, linewidth=0.6)
    ax.text(0.97, 0.93, panel_label, transform=ax.transAxes, va='top', ha='right', fontsize=STYLE["panel_label"])

    y_min = float(np.min(lower_band))
    y_max = float(np.max(upper_band))
    y_pad = max(0.08 * (y_max - y_min + 1e-12), 0.06 * max(abs(y_min), abs(y_max), 1.0))
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    return colors


def symlog_histogram_bins(values, linthresh=1.0, n_negative=44, n_linear=22, n_positive=14):
    """Build histogram bins that remain readable for signed ratios spanning decades."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return 20

    v_min = float(np.min(finite_values))
    v_max = float(np.max(finite_values))
    edges = []

    if v_min < -linthresh:
        edges.extend(-np.logspace(np.log10(abs(v_min) * 1.001), np.log10(linthresh), n_negative))

    linear_left = max(v_min, -linthresh)
    linear_right = min(v_max, linthresh)
    if linear_left < linear_right:
        edges.extend(np.linspace(linear_left, linear_right, n_linear))

    if v_max > linthresh:
        edges.extend(np.logspace(np.log10(linthresh), np.log10(v_max * 1.001), n_positive))

    edges = np.unique(np.asarray(edges, dtype=float))
    if edges.size < 2:
        return 20
    return edges


def add_histogram_sample_markers(ax, values, selected_indices, colors):
    """Mark representative samples in a histogram without adding trajectory markers."""
    for color, sample_idx in zip(colors, selected_indices):
        value = values[sample_idx]
        if np.isfinite(value):
            ax.axvline(value, color=color, linewidth=1.2, alpha=0.95, zorder=3)


def build_representative_force_figure(time_arr, force_arr, simulation_times, output_path):
    """Create the manuscript-ready Figure 2 composite panel layout."""
    pull_idx = np.argmax(np.abs(force_arr), axis=1)
    row_idx = np.arange(force_arr.shape[0])
    pull_times = time_arr[row_idx, pull_idx]
    pull_forces = force_arr[row_idx, pull_idx]

    positive_peaks = np.array([
        np.max(force_arr[i, :pull_idx[i] + 1]) if pull_idx[i] > 0 else force_arr[i, 0]
        for i in range(force_arr.shape[0])
    ])
    positive_ratio = positive_peaks / (np.abs(pull_forces) + 1e-9)

    log_t = np.log10(np.clip(pull_times, 1e-6, None))
    force_metric = signed_log1p(pull_forces)
    force_min = np.min(force_arr, axis=1)
    force_max = np.max(force_arr, axis=1)
    force_ratio = np.abs(force_min) / np.where(force_max > 1e-12, force_max, np.nan)

    # The manuscript refers to 1-based measurement points: 50 is the load end,
    # and 120 is the final point for the current fixed-measurement-step data.
    load_end_idx = min(50 - 1, time_arr.shape[1] - 1)
    sequence_end_idx = time_arr.shape[1] - 1
    time_ratio = time_arr[:, load_end_idx] / np.where(
        np.abs(time_arr[:, sequence_end_idx]) > 1e-12,
        time_arr[:, sequence_end_idx],
        np.nan,
    )

    log_t_norm = (log_t - log_t.min()) / max(log_t.max() - log_t.min(), 1e-9)
    force_norm = (force_metric - force_metric.min()) / max(force_metric.max() - force_metric.min(), 1e-9)

    short_mask = log_t <= np.quantile(log_t, 0.35)
    long_mask = log_t >= np.quantile(log_t, 0.65)
    extreme_long_mask = log_t >= np.quantile(log_t, 0.9)
    weak_force_mask = np.abs(pull_forces) <= np.quantile(np.abs(pull_forces), 0.35)
    strong_negative_mask = pull_forces <= np.quantile(pull_forces, 0.15)
    moderate_negative_mask = (
        (pull_forces < 0)
        & (np.abs(pull_forces) >= np.quantile(np.abs(pull_forces), 0.35))
        & (np.abs(pull_forces) <= np.quantile(np.abs(pull_forces), 0.7))
    )
    positive_ratio_mask = positive_ratio >= np.quantile(positive_ratio, 0.8)
    typical_mask = (
        (log_t >= np.quantile(log_t, 0.45))
        & (log_t <= np.quantile(log_t, 0.6))
        & (np.abs(pull_forces) >= np.quantile(np.abs(pull_forces), 0.4))
        & (np.abs(pull_forces) <= np.quantile(np.abs(pull_forces), 0.6))
    )

    selection_specs = [
        ("(a)", 0.12, 0.72, short_mask & weak_force_mask),
        ("(b)", 0.18, 0.08, short_mask & strong_negative_mask),
        ("(c)", 0.22, 0.58, short_mask & positive_ratio_mask),
        ("(d)", 0.50, 0.48, typical_mask),
        ("(e)", 0.78, 0.28, long_mask & moderate_negative_mask),
        ("(f)", 0.95, 0.06, extreme_long_mask & strong_negative_mask),
    ]

    chosen_indices = []
    selected_cases = []
    for label, tx, ty, mask in selection_specs:
        idx = nearest_index(log_t_norm, force_norm, tx, ty, chosen_indices, mask=mask)
        chosen_indices.append(idx)
        selected_cases.append((label, idx))

    trajectory_color = '#1f3b73'

    panel_width, panel_height = figure_size("0.3x0.3")
    fig = plt.figure(figsize=(3 * panel_width, 3 * panel_height), constrained_layout=False)
    grid = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.85], hspace=0.58, wspace=0.80)

    axes = [
        fig.add_subplot(grid[0, 0:2]),
        fig.add_subplot(grid[0, 2:4]),
        fig.add_subplot(grid[0, 4:6]),
        fig.add_subplot(grid[1, 0:2]),
        fig.add_subplot(grid[1, 2:4]),
        fig.add_subplot(grid[1, 4:6]),
    ]
    ax_hist_t = fig.add_subplot(grid[2, 0:2])
    ax_hist_force_ratio = fig.add_subplot(grid[2, 2:4])
    ax_hist_time_ratio = fig.add_subplot(grid[2, 4:6])

    for plot_idx, ((panel_label, sample_idx), ax) in enumerate(zip(selected_cases, axes)):
        t_curve = time_arr[sample_idx]
        f_curve = force_arr[sample_idx]

        ax.plot(t_curve, f_curve, color=trajectory_color, linewidth=2.0)
        ax.axhline(0, color='0.75', linewidth=0.8, zorder=0)
        ax.text(0.96, 0.93, panel_label, transform=ax.transAxes, va='top', ha='right', fontsize=STYLE["panel_label"])
        x_limit_scale = 1.17 if plot_idx in (1, 2, 3, 5) else 1.07
        ax.set_xlim(0.0, np.max(t_curve) * x_limit_scale)
        y_min = float(np.min(f_curve))
        y_max = float(np.max(f_curve))
        y_pad = max(0.08 * (y_max - y_min + 1e-12), 0.06 * max(abs(y_min), abs(y_max), 1.0))
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        if plot_idx in (3, 4, 5):
            ax.set_ylim(top=10)
        ax.set_xlabel(r'$\widehat{t}$')
        if plot_idx in (1, 2, 4, 5):
            ax.set_ylabel('')
        else:
            ax.set_ylabel(r'$\widehat{P}$')

    histogram_bar_count = 60
    total_sample_count = force_arr.shape[0]

    finite_pull_times = pull_times[np.isfinite(pull_times) & (pull_times > 0.0)]
    time_bins = np.logspace(
        np.log10(float(np.min(finite_pull_times))),
        np.log10(float(np.max(finite_pull_times)) * 1.05),
        histogram_bar_count + 1,
    )
    ax_hist_t.hist(
        finite_pull_times,
        bins=time_bins,
        weights=np.ones_like(finite_pull_times) / total_sample_count,
        color='#8cb7d8',
        edgecolor='black',
        linewidth=0.15,
    )
    ax_hist_t.set_xscale('log')
    ax_hist_t.set_xlabel(r'$\widehat{t}_\mathrm{po}$')
    ax_hist_t.set_ylabel('Fraction of samples')

    finite_force_ratio = force_ratio[np.isfinite(force_ratio) & (force_ratio > 0.0)]
    force_ratio_bar_count = histogram_bar_count * 2
    force_ratio_bins = np.logspace(
        np.log10(float(np.min(finite_force_ratio))),
        np.log10(float(np.max(finite_force_ratio)) * 1.05),
        force_ratio_bar_count + 1,
    )
    ax_hist_force_ratio.hist(
        finite_force_ratio,
        bins=force_ratio_bins,
        weights=np.ones_like(finite_force_ratio) / total_sample_count,
        color='#c9b36c',
        edgecolor='black',
        linewidth=0.15,
    )
    ax_hist_force_ratio.set_xscale('log')
    ax_hist_force_ratio.set_xlim(1e-3, 1e4)
    ax_hist_force_ratio.set_xlabel(r'$\widehat{P}_{\mathrm{po}}/\widehat{P}_{\mathrm{mc}}$')
    ax_hist_force_ratio.set_ylabel('Fraction of samples')

    # Panel (i): Simulation time distribution
    valid_sim_times = simulation_times[np.isfinite(simulation_times) & (simulation_times > 0.0)]
    sim_time_bins = np.logspace(
        np.log10(float(np.min(valid_sim_times))),
        np.log10(float(np.max(valid_sim_times)) * 1.05),
        histogram_bar_count + 1,
    )
    ax_hist_time_ratio.hist(
        valid_sim_times,
        bins=sim_time_bins,
        weights=np.ones_like(valid_sim_times) / total_sample_count,
        color='#89bda9',
        edgecolor='black',
        linewidth=0.6,
    )
    ax_hist_time_ratio.set_xscale('log')
    ax_hist_time_ratio.set_xlim(sim_time_bins[0], sim_time_bins[-1])
    ax_hist_time_ratio.set_xlabel(r'$t_{\mathrm{CPU}}$ (s)', fontsize=STYLE["axis_label"])
    ax_hist_time_ratio.set_ylabel('Fraction of samples')

    for panel_label, ax in zip(['(g)', '(h)', '(i)'], [ax_hist_t, ax_hist_force_ratio, ax_hist_time_ratio]):
        ax.text(0.97, 0.92, panel_label, transform=ax.transAxes, va='top', ha='right', fontsize=STYLE["panel_label"])
        ax.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
        ax.xaxis.label.set_size(STYLE["axis_label"])
        ax.yaxis.label.set_size(STYLE["axis_label"])

    save_paper_figure(fig, output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    def save_single_trajectory_panel(panel_key, panel_label, sample_idx, plot_idx):
        local_style = apply_style(panel_key, plt)
        fig_panel, ax_panel = plt.subplots(figsize=figure_size(panel_key))
        t_curve = time_arr[sample_idx]
        f_curve = force_arr[sample_idx]
        ax_panel.plot(t_curve, f_curve, color=trajectory_color, linewidth=1.1)
        ax_panel.axhline(0, color='0.75', linewidth=0.6, zorder=0)
        ax_panel.text(
            0.96,
            0.93,
            panel_label,
            transform=ax_panel.transAxes,
            va='top',
            ha='right',
            fontsize=local_style["panel_label"],
        )
        x_limit_scale = 1.17 if plot_idx in (1, 2, 3, 5) else 1.07
        ax_panel.set_xlim(0.0, np.max(t_curve) * x_limit_scale)
        y_min = float(np.min(f_curve))
        y_max = float(np.max(f_curve))
        y_pad = max(0.08 * (y_max - y_min + 1e-12), 0.06 * max(abs(y_min), abs(y_max), 1.0))
        ax_panel.set_ylim(y_min - y_pad, y_max + y_pad)
        if plot_idx in (3, 4, 5):
            ax_panel.set_ylim(top=10)
        ax_panel.set_xlabel(r'$\widehat{t}$')
        ax_panel.set_ylabel(r'$\widehat{P}$')
        fig_panel.subplots_adjust(left=0.28, right=0.94, bottom=0.30, top=0.92)
        save_panel(
            fig_panel,
            f"figures/generated/{panel_key}.png",
            panel_key,
        )
        plt.close(fig_panel)

    def save_single_histogram_panel(panel_key, panel_label, source_ax_builder):
        local_style = apply_style(panel_key, plt)
        fig_panel, ax_panel = plt.subplots(figsize=figure_size(panel_key))
        source_ax_builder(ax_panel)
        ax_panel.text(
            0.97,
            0.92,
            panel_label,
            transform=ax_panel.transAxes,
            va='top',
            ha='right',
            fontsize=local_style["panel_label"],
        )
        ax_panel.tick_params(axis='both', which='major', labelsize=local_style["tick"])
        ax_panel.xaxis.label.set_size(local_style["axis_label"])
        ax_panel.yaxis.label.set_size(local_style["axis_label"])
        fig_panel.subplots_adjust(left=0.30, right=0.94, bottom=0.30, top=0.92)
        save_panel(
            fig_panel,
            f"figures/generated/{panel_key}.png",
            panel_key,
        )
        plt.close(fig_panel)

    for plot_idx, (panel_label, sample_idx) in enumerate(selected_cases):
        save_single_trajectory_panel(
            f"figure_2{chr(ord('a') + plot_idx)}",
            panel_label,
            sample_idx,
            plot_idx,
        )

    def build_pull_time_hist(axis):
        axis.hist(
            finite_pull_times,
            bins=time_bins,
            weights=np.ones_like(finite_pull_times) / total_sample_count,
            color='#8cb7d8',
            edgecolor='black',
            linewidth=0.15,
        )
        axis.set_xscale('log')
        axis.set_xlabel(r'$\widehat{t}_\mathrm{po}$')
        axis.set_ylabel('Fraction of samples')

    def build_force_ratio_hist(axis):
        axis.hist(
            finite_force_ratio,
            bins=force_ratio_bins,
            weights=np.ones_like(finite_force_ratio) / total_sample_count,
            color='#c9b36c',
            edgecolor='black',
            linewidth=0.15,
        )
        axis.set_xscale('log')
        axis.set_xlim(1e-3, 1e4)
        axis.set_xlabel(r'$\widehat{P}_{\mathrm{po}}/\widehat{P}_{\mathrm{mc}}$')
        axis.set_ylabel('Fraction of samples')

    def build_sim_time_hist(axis):
        axis.hist(
            valid_sim_times,
            bins=sim_time_bins,
            weights=np.ones_like(valid_sim_times) / total_sample_count,
            color='#89bda9',
            edgecolor='black',
            linewidth=0.4,
        )
        axis.set_xscale('log')
        axis.set_xlim(sim_time_bins[0], sim_time_bins[-1])
        axis.set_xlabel(r'$t_{\mathrm{CPU}}$ (s)')
        axis.set_ylabel('Fraction of samples')

    save_single_histogram_panel("figure_2g", "(g)", build_pull_time_hist)
    save_single_histogram_panel("figure_2h", "(h)", build_force_ratio_hist)
    save_single_histogram_panel("figure_2i", "(i)", build_sim_time_hist)
    apply_paper_style(plt)


# Plot the manuscript-ready Figure 2.
plot_force_vs_time = True

if plot_force_vs_time:
    build_representative_force_figure(
        time_data,
        force_data,
        simulation_times,
        output_path="figures/generated/force_vs_time_unsteady.png",
    )


# Define a flag to control whether to plot force vs displacement colormap
plot_force_vs_displacement = False

if plot_force_vs_displacement:
    plot_y_vs_x_colormap(
        time_data,
        displacement_data,
        filename="force_vs_displacement_unsteady.png",
        xlabel=r'$\widehat{t}$',
        ylabel=r'$\widehat{\delta}$',
        yticks=[1e1, 0],
        yticklabels=[r'$10^1$', r'$0$'],
        xlim=(0, 200),
        ylim=(-1, 100),
        colormap='viridis',
        alpha=0.3,
        linewidth=1
    )

# Define a flag to control whether to plot the raw input/output overlays
plot_raw_overlay = True

if plot_raw_overlay:
    fig_inputs, axes = plt.subplots(3, 1, figsize=figure_size("0.5x1.0"))

    # 1. Time
    plot_panel_envelope_and_samples(
        axes[0],
        time_data,
        panel_color='#6B6ECF',
        ylabel='$\\widehat{t}$',
        panel_label='(a)',
        drop_selected_curve='middle',
    )

    # 2. Displacement
    plot_panel_envelope_and_samples(
        axes[1],
        displacement_data,
        panel_color='#4C9F70',
        ylabel='$\\widehat{\\delta}$',
        panel_label='(b)',
    )

    # 3. Tabor Parameter
    plot_panel_envelope_and_samples(
        axes[2],
        tabor_param_data,
        panel_color='#B07AA1',
        ylabel='$\\mu$',
        panel_label='(c)',
        xlabel='Measurement steps',
        drop_selected_curve='level_0p2_to_0p5',
    )

    fig_inputs.tight_layout()
    save_paper_figure(fig_inputs, "figures/generated/raw_inputs_overlay.png", dpi=300, bbox_inches='tight')
    plt.close(fig_inputs)

    # 4. Force
    fig_force, ax_force = plt.subplots(1, 1, figsize=figure_size("0.5x0.5"))
    plot_panel_envelope_and_samples(
        ax_force,
        force_data,
        panel_color='#6E7DBA',
        ylabel='$\\widehat{P}$',
        panel_label='(d)',
        xlabel='Measurement steps',
        yticks=[0, -1e4, -2e4, -3e4],
        yticklabels=[r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'],
        forced_sample_idx=np.argmin(force_data[:, 60]),
    )
    add_force_phase_markers(ax_force)

    fig_force.tight_layout()
    save_paper_figure(fig_force, "figures/generated/raw_output_force_overlay.png", dpi=300, bbox_inches='tight')
    plt.close(fig_force)

    build_raw_inputs_outputs_overlay(
        time_data,
        displacement_data,
        tabor_param_data,
        force_data,
        output_path="figures/generated/raw_inputs_outputs_overlay.png",
    )

# Define a flag to control whether to run the code from this point onward
run_from_here = False

if run_from_here:
    # Call the recommend_log_transform_numpy function
    arrays = [time_data, displacement_data, force_data, tabor_param_data]
    names = ['time', 'displacement', 'force', 'tabor_param'
    ]
    results = recommend_log_transform_numpy(arrays, names)
    # Pretty print the results
    print(pd.DataFrame(results))

    # Check the size of each numpy array
    print(f"Time's dimension: {time_data.shape}")
    print(f"Displacement's dimension: {displacement_data.shape}")
    print(f"Force's dimension: {force_data.shape}")
    print(f"Tabor parameter's dimension: {tabor_param_data.shape}")

    # Compare the size of each channel
    if time_data.shape == displacement_data.shape == force_data.shape == tabor_param_data.shape:
        print("The sizes of all channels are the same. The data is OK.")
    else:
        print("The sizes of the channels are not the same. Please check the data.")

    # Compute the symmetric logarithm base 10 of the neg and pos input value.
    time_data_scl = sym_log(sym_log(time_data))
    displacement_data_scl = sym_log(displacement_data)
    force_data_scl = sym_log(force_data)
    tabor_param_data_scl = sym_log(tabor_param_data)

    # Run the visualizer
    # Ask the user if they want to visualize the data
    visualize = False

    if visualize:
        visualize_flat_distribution(time_data, time_data_scl, "time")
        visualize_flat_distribution(displacement_data, displacement_data_scl, "displacement")
        visualize_flat_distribution(force_data, force_data_scl, "force")
        visualize_flat_distribution(tabor_param_data, tabor_param_data_scl, "tabor_param")

    # Call the recommend_log_transform_numpy function
    arrays = [time_data_scl, displacement_data_scl, force_data_scl, tabor_param_data_scl]
    names = ['time_scaled', 'displacement_scaled', 'force_scaled', 'tabor_param_scaled']
    results = recommend_log_transform_numpy(arrays, names)
    # Pretty print the results
    print(pd.DataFrame(results))

    # Create a 3D matrix that contains time, displacement, and Tabor parameter in each channel
    input_data = np.stack((time_data_scl, displacement_data_scl, tabor_param_data_scl), axis=-1)

    # Print the shape of the combined data to verify
    print(f"Input data shape: {input_data.shape}")

    # The output data is the force data
    output_data = force_data_scl

    # Print the shape of the output data to verify
    print(f"Output data shape: {output_data.shape}")

    ################################ Deep Learning Implementation #######################################
    # number of samples, number of timesteps, number of features
    num_samples = input_data.shape[0]
    num_timesteps = input_data.shape[1]
    num_features = input_data.shape[2]
    print("Number of samples:", num_samples)
    print("Number of steps:", num_timesteps)
    print("Number of features:", num_features)



    # Split the data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        input_data, output_data, test_size=0.2, random_state=42)
    # Further split the training data into training and validation
    X_test, X_val, y_test, y_val = train_test_split(
        X_test, y_test, test_size=0.5, random_state=42)
    
    # Run all models (0-5) automatically
    models_to_run = [0, 1, 2, 3, 4, 5]  # Add or remove model numbers as needed
    
    # Choose whether to train the model or load the trained model
    #==========================================================================
    train = False  # Set this to False if you want to load and predict
    #==========================================================================

    # Loop through all models
    for model_number in models_to_run:
        print(f"\n{'='*60}")
        print(f"RUNNING MODEL {model_number}")
        print(f"{'='*60}")
        
        # Set model name based on model number
        if model_number==0:
            model_name = "LSTM_unsteady_base.h5"
        elif model_number==1:
            model_name = "LSTM_unsteady_model1.h5"
        elif model_number==2:
            model_name = "LSTM_unsteady_model2.h5"
        elif model_number==3:
            model_name = "LSTM_unsteady_model3.h5"
        elif model_number==4:
            model_name = "LSTM_unsteady_model4.h5"
        elif model_number==5:
            model_name = "LSTM_unsteady_model5.h5"
        else:
            model_name = "LSTM_unsteady.h5"
        if train:
            print(f"[INFO] Training enabled for model {model_number}")

            # Reshape to 2D for scaling
            num_samples, num_timesteps, num_features = X_train.shape
            X_train_2d = X_train.reshape(-1, num_features)
            X_val_2d   = X_val.reshape(-1, num_features)
            X_test_2d  = X_test.reshape(-1, num_features)
            y_train_2d = y_train.reshape(-1, 1)
            y_val_2d   = y_val.reshape(-1, 1)
            y_test_2d  = y_test.reshape(-1, 1)

            # Fit scaler on training input data
            scaler_X = StandardScaler()
            scaler_X.fit(X_train_2d)
            X_train_scaled = scaler_X.transform(X_train_2d).reshape(num_samples, num_timesteps, num_features)
            X_val_scaled   = scaler_X.transform(X_val_2d).reshape(X_val.shape[0], num_timesteps, num_features)
            X_test_scaled  = scaler_X.transform(X_test_2d).reshape(X_test.shape[0], num_timesteps, num_features)
            joblib.dump(scaler_X, "results/models/scaler_X.pkl")

            # Fit scaler on training output data
            scaler_y = StandardScaler()
            scaler_y.fit(y_train_2d)
            y_train_scaled = scaler_y.transform(y_train_2d).reshape(y_train.shape)
            y_val_scaled   = scaler_y.transform(y_val_2d).reshape(y_val.shape)
            y_test_scaled  = scaler_y.transform(y_test_2d).reshape(y_test.shape)
            joblib.dump(scaler_y, "results/models/scaler_y.pkl")

            if model_number==0:
                print(f"[INFO] Building model {model_number} (Base LSTM)")
                # Define LSTM Base Model0
                model = Sequential([
                    InputLayer(input_shape=(num_timesteps, num_features)),
                    LSTM(256, return_sequences=True, activation='tanh'),
                    LSTM(128, return_sequences=True, activation='tanh'),
                    TimeDistributed(Dense(64, activation='relu')),
                    # explicit per-timestep dense
                    TimeDistributed(Dense(1, activation='linear'))
                    # per-timestep scalar output
                ])
            elif model_number==1:
                print(f"[INFO] Building model {model_number} (LSTM + LN)")
                # Define LSTM Model1
                model1 = Sequential([
                InputLayer(input_shape=(num_timesteps, num_features)),
                LSTM(256, return_sequences=True, activation='tanh',
                dropout=0.1, recurrent_dropout=0.1),
                LayerNormalization(),                             # stabilizes long seqs
                LSTM(128, return_sequences=True, activation='tanh',
                dropout=0.1, recurrent_dropout=0.1),
                LayerNormalization(),
                TimeDistributed(Dense(64, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-5))),
                Dropout(0.1),
                TimeDistributed(Dense(1))
                ])  
                model = model1
            elif model_number==2:
                print(f"[INFO] Building model {model_number} (Conv + LSTM)")
                # Define LSTM Model2
                x_in = tf.keras.Input((num_timesteps, num_features))
                x = Conv1D(64, 5, padding='same', activation='relu')(x_in)
                x = Conv1D(64, 5, padding='same', activation='relu')(x)
                # x = MaxPooling1D(2)(x)          # length -> 60
                x = Dropout(0.1)(x)
                x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
                x = LayerNormalization()(x)
                x = TimeDistributed(Dense(64, activation='relu'))(x)
                y = TimeDistributed(Dense(1))(x)
                model2 = tf.keras.Model(x_in, y)
                model = model2
            elif model_number==3:
                print(f"[INFO] Building model {model_number} (TCN)")
                # Define TCN Model3
                x_in = tf.keras.Input((num_timesteps, num_features))
                x = tcn_block(x_in, 64, dilation=1)
                x = tcn_block(x,   64, dilation=2)
                x = tcn_block(x,  128, dilation=4)
                x = tcn_block(x,  128, dilation=8)
                x = TimeDistributed(Dense(64, activation='relu'))(x)
                y = TimeDistributed(Dense(1))(x)
                model3 = tf.keras.Model(x_in, y)
                model = model3
            elif model_number==4:
                print(f"[INFO] Building model {model_number} (Transformer encoder)")
                # Define Transformer Model4
                x_in = tf.keras.Input((num_timesteps, num_features))
                x = Dense(128)(x_in)                                 # token projection
                x = encoder_block(x, heads=4, dim=64, dropout=0.1, causal=False)
                x = encoder_block(x, heads=4, dim=64, dropout=0.1, causal=False)
                x = TimeDistributed(Dense(64, activation='relu'))(x)
                y = TimeDistributed(Dense(1))(x)
                model4 = tf.keras.Model(x_in, y)
                model = model4
            elif model_number==5:
                print(f"[INFO] Building model {model_number} (Residual LSTM)")
                # Define LSTM Model5
                x_in = tf.keras.Input((num_timesteps, num_features))
                x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x_in)
                res = x
                x = LSTM(128, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
                x = Add()([x, res])              # residual
                x = LayerNormalization()(x)
                x = LSTM(64, return_sequences=True, dropout=0.1, recurrent_dropout=0.1)(x)
                x = TimeDistributed(Dense(64, activation='relu'))(x)
                y = TimeDistributed(Dense(1))(x)
                model5 = tf.keras.Model(x_in, y)
                model = model5

                # fall through to shared training block

            # Compile Model
            print(f"[INFO] Compiling model {model_number}")
            model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError(), metrics=['mae'])
            model.summary()

            # EarlyStopping callback to avoid overfitting
            early_stopping = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True)
            pull_off_callback = PullOffTimeMAE(X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, time_index=0)
            # Train the model
            print(f"[INFO] Fitting model {model_number} ...")
            history = model.fit(
                X_train_scaled, y_train_scaled,
                validation_data=(X_val_scaled, y_val_scaled),
                epochs=200,
                batch_size=32,
                callbacks=[early_stopping, pull_off_callback],
                verbose=1
            )

            # Save the trained model
            model.save(model_name)
            print(f"Model saved as '{model_name}'")

            # Plot learning curves (for current training)
            plt.figure(figsize=figure_size("0.5x1.0"))

            # Loss curves subplot
            plt.subplot(2, 2, 1)
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            plt.xlabel('Epochs')
            plt.ylabel('Loss (nMSE)')
            plt.title('Loss Curve')
            plt.legend()

            # Pull-off Time MAE subplot
            plt.subplot(2, 2, 2)
            plt.plot(pull_off_callback.train_mae, label='Pull-off Time MAE (Train)')
            plt.plot(pull_off_callback.val_mae, label='Pull-off Time MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel(r'$\widehat{t}_{po}$ (MAE)')
            plt.title('Pull-off Time MAE')
            plt.legend()

            # Pull-off Force MAE subplot
            plt.subplot(2, 2, 3)
            plt.plot(pull_off_callback.train_force_mae, label='Pull-off Force MAE (Train)')
            plt.plot(pull_off_callback.val_force_mae, label='Pull-off Force MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel(r'$\widehat{P}_{po}$ (MAE)')
            plt.title('Pull-off Force MAE')
            plt.legend()

            # Pull-off Work MAE subplot
            plt.subplot(2, 2, 4)
            plt.plot(pull_off_callback.train_work_mae, label='Pull-off Work MAE (Train)')
            plt.plot(pull_off_callback.val_work_mae, label='Pull-off Work MAE (Val)')
            plt.xlabel('Epochs')
            plt.ylabel('Work (MAE)')
            plt.title('Pull-off Work MAE')
            plt.legend()

            plt.tight_layout()
            # Save per-model learning curves to avoid overwrite
            save_paper_figure(plt.gcf(), f"figures/generated/all_learning_curves_model{model_number}.png", dpi=300, bbox_inches='tight')
            if train==False:
                plt.show()

            # Save training history and pull-off callback metrics to a JSON file
            training_history = {
                "loss": history.history['loss'],
                "val_loss": history.history['val_loss'],
                "pull_off_time_mae_train": pull_off_callback.train_mae,
                "pull_off_time_mae_val": pull_off_callback.val_mae,
                "pull_off_force_mae_train": pull_off_callback.train_force_mae,
                "pull_off_force_mae_val": pull_off_callback.val_force_mae,
                "pull_off_work_mae_train": pull_off_callback.train_work_mae,
                "pull_off_work_mae_val": pull_off_callback.val_work_mae,
            }
            # When saving (train = True):
            history_filename = f"results/training/training_history_model{model_number}.json"
            with open(history_filename, "w") as f:
                json.dump(training_history, f)
            print(f"[INFO] Saved training history to {history_filename}")
        else: # if not train
            print(f"[INFO] Training disabled. Loading model {model_number} from '{model_name}'")
            # Load the trained model
            model = load_model(model_name)
            # Load the scaler
            scaler_X = joblib.load("results/models/scaler_X.pkl")
            scaler_y = joblib.load("results/models/scaler_y.pkl")
            # Reshape to 2D for scaling
            num_samples_test, num_timesteps, num_features = X_test.shape
            num_samples_val = X_val.shape[0]
            num_samples_train = X_train.shape[0]

            X_test_2d = X_test.reshape(-1, num_features)
            X_val_2d = X_val.reshape(-1, num_features)
            X_train_2d = X_train.reshape(-1, num_features)

            X_test_scaled = scaler_X.transform(X_test_2d).reshape(num_samples_test, num_timesteps, num_features)
            X_val_scaled = scaler_X.transform(X_val_2d).reshape(num_samples_val, num_timesteps, num_features)
            X_train_scaled = scaler_X.transform(X_train_2d).reshape(num_samples_train, num_timesteps, num_features)

            y_test_2d = y_test.reshape(-1, 1)
            y_val_2d = y_val.reshape(-1, 1)
            y_train_2d = y_train.reshape(-1, 1)

            y_test_scaled = scaler_y.transform(y_test_2d).reshape(y_test.shape)
            y_val_scaled = scaler_y.transform(y_val_2d).reshape(y_val.shape)
            y_train_scaled = scaler_y.transform(y_train_2d).reshape(y_train.shape)
        
            print(f"Model loaded from '{model_name}'")

            # Load the saved training history
            # import json
            history_filename = f"results/training/training_history_model{model_number}.json"
            with open(history_filename, "r") as f:
                training_history = json.load(f)

            plot_saved_learning_curves = True

            if plot_saved_learning_curves:
            # Plot all learning curves from saved training history
                plt.figure(figsize=figure_size("0.5x1.0"))
                # Loss curves subplot (log scale)
                plt.subplot(2,2,1)
                plt.plot(training_history['loss'], label='Train')
                plt.plot(training_history['val_loss'], label='Validation')
                plt.xlabel('Epochs')
                plt.ylabel('Loss (MSE)')
                plt.yscale('log')
                plt.legend()
                # Pull-off Time MAE subplot
                plt.subplot(2,2,2)
                plt.plot(training_history['pull_off_time_mae_train'], label='Train')
                plt.plot(training_history['pull_off_time_mae_val'], label='Validation')
                plt.xlabel('Epochs')
                plt.ylabel(r'$\widehat{t}_{po}$ (MAE)')
                plt.legend()
                # Pull-off Force MAE subplot
                plt.subplot(2,2,3)
                plt.plot(training_history['pull_off_force_mae_train'], label='Train')
                plt.plot(training_history['pull_off_force_mae_val'], label='Validation')
                plt.xlabel('Epochs')
                plt.ylabel(r'$\widehat{P}_{po}$ (MAE)')
                plt.legend()
                # Pull-off Work MAE subplot
                plt.subplot(2,2,4)
                plt.plot(training_history['pull_off_work_mae_train'], label='Train')
                plt.plot(training_history['pull_off_work_mae_val'], label='Validation')
                plt.xlabel('Epochs')
                plt.ylabel(r'$\widehat{w}_{po}$ (MAE)')
                plt.legend()

                plt.tight_layout()
                save_paper_figure(plt.gcf(), "figures/generated/all_learning_curves.png", dpi=300, bbox_inches='tight')
                plt.show()

            # Continue with prediction and visualization below...

            # Predict on training data
            # Y_pred = model.predict(X_test)

            # Predict on test data
            # Reshape if needed
            num_samples, num_timesteps, num_features = X_test.shape
            X_test_2d = X_test.reshape(-1, num_features)
            X_test_scaled = scaler_X.transform(X_test_2d).reshape(num_samples, num_timesteps, num_features)

            Y_pred_scaled = model.predict(X_test_scaled)

            # Reshape for inverse scaling
            Y_pred_2d = Y_pred_scaled.reshape(-1, 1)
            Y_pred = scaler_y.inverse_transform(Y_pred_2d).reshape(Y_pred_scaled.shape)
            # Compute per-sample MAE (works for 2D or 3D arrays)
            def per_sample_mae(y_true, y_pred):
                # Squeeze both arrays to ensure they have the same shape
                y_t = np.squeeze(y_true)
                y_p = np.squeeze(y_pred)
                return np.mean(np.abs(y_t - y_p), axis=1)

            errors = per_sample_mae(y_test, Y_pred)
            n_samples = errors.shape[0]
            k = min(5, n_samples)

            # Get indices of the k best (lowest error) and k worst (highest error)
            idx_sorted = np.argsort(errors)
            best_idx = idx_sorted[:k]
            worst_idx = idx_sorted[-k:][::-1]

            # Plot the k best
            for rank, i in enumerate(best_idx, start=1):
                plt.figure(figsize=(6, 2.5))
                y_true = np.squeeze(y_test[i])
                y_pred = np.squeeze(Y_pred[i])
                plt.plot(y_true, label="True force", color='#FFA500', linewidth=2, alpha=0.8)
                plt.plot(y_pred, label="Predicted force", linestyle='dashed', marker='o', markersize=4)
                plt.xlabel("Measurement Steps")
                plt.ylabel(r"$\widehat{P}$")
                plt.title(f"Best {rank} (sample {i}) — MAE: {errors[i]:.4e}")
                plt.legend()
                plt.tight_layout()
                plt.show()

            # Plot the k worst
            for rank, i in enumerate(worst_idx, start=1):
                plt.figure(figsize=(6, 2.5))
                y_true = np.squeeze(y_test[i])
                y_pred = np.squeeze(Y_pred[i])
                plt.plot(y_true, label="True force", color='#FFA500', linewidth=2, alpha=0.8)
                plt.plot(y_pred, label="Predicted force", linestyle='dashed', marker='o', markersize=4)
                plt.xlabel("Measurement Steps")
                plt.ylabel(r"$\widehat{P}$")
                plt.title(f"Worst {rank} (sample {i}) — MAE: {errors[i]:.4e}")
                plt.legend()
                plt.tight_layout()
                plt.show()

            # Add this check when train = False (model-specific history)
            history_filename = f"results/training/training_history_model{model_number}.json"
            if not train and not os.path.exists(history_filename):
                print(f"Warning: No training history found for model {model_number}")
                print("Learning curves may not match the loaded model!")

        print(f"Completed Model {model_number}")
        print(f"{'='*60}\n")

print("All models completed!")
