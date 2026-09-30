import numpy as np
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from paper_figure_style import STYLE, apply_paper_style, figure_size, save_paper_figure
from utilities_unsteady import plot_y_vs_x_colormap

"""
input_output_plot.py
Generates force vs time unsteady visualization in THREE modes.
Outputs:
- figures/generated/force_vs_time_unsteady.png
- figures/generated/raw_inputs_outputs_overlay.png
- figures/generated/raw_inputs_outputs_overlay2.png
"""

os.makedirs("figures/generated", exist_ok=True)
apply_paper_style(plt)

# ------------------- clarity controls -------------------
MAX_TRACES = 40             # used in subset_band
RANDOM_SEED = 1337

TRACE_ALPHA = 0.20
TRACE_LW = 0.9
BAND_ALPHA = 0.20
MEDIAN_LW = 2.0

DENSITY_YBINS = 180         # used in density
# --------------------------------------------------------

def _plot_panel(ax, data, color, ylabel, tag, mode="spaghetti"):
    """
    data: (n_samples, timesteps)
    mode: "spaghetti" | "subset_band" | "density"
    """
    n, t = data.shape
    x = np.arange(t)

    if mode == "spaghetti":
        for i in range(n):
            ax.plot(x, data[i], color=color, alpha=0.25, linewidth=0.8)

    elif mode == "subset_band":
        rng = np.random.default_rng(RANDOM_SEED)
        k = min(MAX_TRACES, n)
        idx = rng.choice(n, size=k, replace=False)

        # subset traces
        for i in idx:
            ax.plot(x, data[i], color=color, alpha=TRACE_ALPHA, linewidth=TRACE_LW)

        # quantile band + median (all samples)
        q10 = np.quantile(data, 0.10, axis=0)
        q50 = np.quantile(data, 0.50, axis=0)
        q90 = np.quantile(data, 0.90, axis=0)

        ax.fill_between(x, q10, q90, color=color, alpha=BAND_ALPHA, linewidth=0)
        ax.plot(x, q50, color=color, alpha=0.95, linewidth=MEDIAN_LW)

    elif mode == "density":
        # 2D histogram density over (time index j, value)
        x_rep = np.tile(x, n)
        y_flat = data.reshape(-1)

        # robust y-limits to avoid extreme tails dominating bins
        ylo, yhi = np.quantile(y_flat, [0.01, 0.99])
        y_bins = np.linspace(ylo, yhi, DENSITY_YBINS + 1)
        x_bins = np.arange(t + 1)

        H, _, _ = np.histogram2d(x_rep, y_flat, bins=[x_bins, y_bins])
        H = H.T  # (y, x) for imshow

        ax.imshow(
            H,
            aspect="auto",
            origin="lower",
            extent=[0, t - 1, ylo, yhi],
            cmap="magma",
            norm=LogNorm(vmin=1, vmax=max(2, int(H.max()))),
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    ax.set_ylabel(ylabel)
    ax.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    ax.text(0.997, 0.02, tag, transform=ax.transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')


def generate_overlay_plot(time_data, displacement_data, tabor_param_data, force_data, mode, filename):
    """Generate and save overlay plot in given mode."""
    fig, axes = plt.subplots(4, 1, figsize=figure_size("0.5x1.0"), sharex=True)

    _plot_panel(axes[0], time_data, color='tab:purple', ylabel=r'$\widehat{t}$', tag='(a)', mode=mode)
    _plot_panel(axes[1], displacement_data, color='tab:blue', ylabel=r'$\delta$', tag='(b)', mode=mode)
    _plot_panel(axes[2], tabor_param_data, color='purple', ylabel=r'$\mu$', tag='(c)', mode=mode)
    _plot_panel(axes[3], force_data, color='navy', ylabel=r'$\widehat{P}$', tag='(d)', mode=mode)

    axes[3].set_xlabel(r'$j$', fontsize=STYLE["axis_label"])
    axes[3].set_yticks([0, -1e4, -2e4, -3e4], [r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'])

    plt.tight_layout()
    save_paper_figure(fig, filename, dpi=300, bbox_inches='tight')
    plt.close(fig)


def generate_overlay_colormap(time_data, displacement_data, tabor_param_data, force_data, filename):
    """Generate 4-panel overlay with colormap coloring (like force_vs_time plot)."""
    fig, axes = plt.subplots(4, 1, figsize=figure_size("0.5x1.0"), sharex=True)
    
    n = time_data.shape[0]
    cmap = plt.colormaps['viridis']
    colors = [cmap(i / max(1, n - 1)) for i in range(n)]
    
    # Panel 1: Time
    for i in range(n):
        axes[0].plot(time_data[i], color=colors[i], alpha=0.7, linewidth=0.8)
    axes[0].set_ylabel(r'$\widehat{t}$')
    axes[0].tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    axes[0].text(0.997, 0.02, '(a)', transform=axes[0].transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')
    
    # Panel 2: Displacement
    for i in range(n):
        axes[1].plot(displacement_data[i], color=colors[i], alpha=0.7, linewidth=0.8)
    axes[1].set_ylabel(r'$\delta$')
    axes[1].tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    axes[1].text(0.997, 0.02, '(b)', transform=axes[1].transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')
    
    # Panel 3: Tabor
    for i in range(n):
        axes[2].plot(tabor_param_data[i], color=colors[i], alpha=0.7, linewidth=0.8)
    axes[2].set_ylabel(r'$\mu$')
    axes[2].tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    axes[2].text(0.997, 0.02, '(c)', transform=axes[2].transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')
    
    # Panel 4: Force
    for i in range(n):
        axes[3].plot(force_data[i], color=colors[i], alpha=0.7, linewidth=0.8)
    axes[3].set_ylabel(r'$\widehat{P}$')
    axes[3].set_xlabel(r'$j$', fontsize=STYLE["axis_label"])
    axes[3].tick_params(axis='both', which='major', labelsize=STYLE["tick"])
    axes[3].set_yticks([0, -1e4, -2e4, -3e4], [r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'])
    axes[3].text(0.997, 0.02, '(d)', transform=axes[3].transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')
    
    plt.tight_layout()
    save_paper_figure(fig, filename, dpi=300, bbox_inches='tight')
    plt.close(fig)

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

# Identify and remove outliers
outlier_indices = [i for i in range(time_data.shape[0]) if np.any(time_data[i] > 300)]
outlier_indices += [i for i in range(displacement_data.shape[0]) if np.any(displacement_data[i] > 200)]
time_data = np.delete(time_data, outlier_indices, axis=0)
displacement_data = np.delete(displacement_data, outlier_indices, axis=0)
force_data = np.delete(force_data, outlier_indices, axis=0)
tabor_param_data = np.delete(tabor_param_data, outlier_indices, axis=0)

print(f"Removed {len(outlier_indices)} outlier sample(s).")
print("\n[PROCESSING] Generating plot 1: force_vs_time_unsteady.png...")

# Plot force vs time
plot_y_vs_x_colormap(
    time_data,
    force_data,
    filename="figures/generated/force_vs_time_unsteady.png",
    xlabel=r'$\widehat{t}$',
    ylabel=r'$\widehat{P}$',
    yticks=[0, -1e4, -2e4, -3e4],
    yticklabels=[r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'],
    xlim=(0, 300),
    colormap='viridis',
    alpha=0.3,
    linewidth=1,
)

print("[SAVED] figures/generated/force_vs_time_unsteady.png")

# Plot raw inputs/outputs overlay
print("[PROCESSING] Generating plot 2: raw_inputs_outputs_overlay.png...")
plt.figure(figsize=figure_size("0.5x1.0"))

# 1. Time
plt.subplot(4, 1, 1)
for i in range(time_data.shape[0]):
    plt.plot(time_data[i], color='tab:purple', alpha=0.7)  
plt.ylabel('$\\widehat{t}$')
plt.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
# Add (a) annotation
plt.text(0.997, 0.02, '(a)', transform=plt.gca().transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')

# 2. Displacement
plt.subplot(4, 1, 2)
for i in range(displacement_data.shape[0]):
    plt.plot(displacement_data[i], color='tab:blue', alpha=0.7) 
plt.ylabel('$\\delta$')
plt.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
# Add (b) annotation
plt.text(0.997, 0.02, '(b)', transform=plt.gca().transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')

# 3. Tabor Parameter
plt.subplot(4, 1, 3)
for i in range(tabor_param_data.shape[0]):
    plt.plot(tabor_param_data[i], color='purple', alpha=0.7)  
plt.ylabel('$\\mu$')
plt.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
# Add (c) annotation
plt.text(0.997, 0.02, '(c)', transform=plt.gca().transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')

# 4. Force
plt.subplot(4, 1, 4)
for i in range(force_data.shape[0]):
    plt.plot(force_data[i], color='navy', alpha=0.7)
plt.xlabel('$j$', fontsize=STYLE["axis_label"])
plt.tick_params(axis='both', which='major', labelsize=STYLE["tick"])
plt.ylabel('$\\widehat{P}$')
plt.yticks(ticks=[0, -1e4, -2e4, -3e4], labels=[r'$0$', r'$-10^{4}$', r'$-2 \times 10^{4}$', r'$-3 \times 10^{4}$'])
# Add (d) annotation
plt.text(0.997, 0.02, '(d)', transform=plt.gca().transAxes, fontsize=STYLE["panel_label"], va='bottom', ha='right')

save_paper_figure(plt.gcf(), "figures/generated/raw_inputs_outputs_overlay.png", dpi=300, bbox_inches='tight')
plt.close()

print("[SAVED] figures/generated/raw_inputs_outputs_overlay.png")

# =====================================================================
# Plot 5: Colormap overlay (like force_vs_time)
# =====================================================================

print("\n[PROCESSING] Generating plot 5: raw_inputs_outputs_overlay2.png (colormap)...")
generate_overlay_colormap(
    time_data, displacement_data, tabor_param_data, force_data,
    filename="figures/generated/raw_inputs_outputs_overlay2.png"
)
print("[SAVED] figures/generated/raw_inputs_outputs_overlay2.png")

print("\n" + "="*50)
print("[FINISHED] All plots generated successfully!")
print("="*50)
