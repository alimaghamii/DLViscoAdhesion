"""
plot_simulation_time_distribution.py

Analyzes and visualizes the distribution of simulation times from the HDF5 file.
This script reads simulation time data, computes statistics (min, max), and
creates a histogram plot similar to panel (i) in Figure 2.

Output: Prints statistics and saves simulation_time_distribution.png
"""

import os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Use absolute paths relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "seq2seq", "simulationtime_vector.h5")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "figures", "generated", "simulation_time_distribution.png")

# ---------------------------------------------------------------------------
# Load simulation time data
# ---------------------------------------------------------------------------
print("Loading simulation time data...")
with h5py.File(DATA_PATH, 'r') as f:
    # Print keys to see what's in the file
    print(f"Keys in HDF5 file: {list(f.keys())}")
    
    # Assuming the data is stored under a key like 'simulationtime' or similar
    # We'll try to read the first key
    key = list(f.keys())[0]
    simulation_times = f[key][:]
    print(f"Loaded data from key: '{key}'")
    print(f"Data shape: {simulation_times.shape}")

# Flatten the array if it's multi-dimensional
simulation_times = simulation_times.flatten()

# Remove any invalid values (NaN, inf, or negative times)
valid_mask = np.isfinite(simulation_times) & (simulation_times > 0)
simulation_times = simulation_times[valid_mask]

# ---------------------------------------------------------------------------
# Compute statistics
# ---------------------------------------------------------------------------
min_time = np.min(simulation_times)
max_time = np.max(simulation_times)
mean_time = np.mean(simulation_times)
median_time = np.median(simulation_times)
std_time = np.std(simulation_times)

print("\n" + "=" * 60)
print("SIMULATION TIME STATISTICS")
print("=" * 60)
print(f"Number of samples:  {len(simulation_times)}")
print(f"Minimum time:       {min_time:.6e} s")
print(f"Maximum time:       {max_time:.6e} s")
print(f"Mean time:          {mean_time:.6e} s")
print(f"Median time:        {median_time:.6e} s")
print(f"Std deviation:      {std_time:.6e} s")
print(f"Time range span:    {max_time / min_time:.2f}x")
print("=" * 60 + "\n")

# ---------------------------------------------------------------------------
# Create histogram plot (similar to panel (i) in Figure 2)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4.8))

# Create logarithmic bins
log_bins = np.logspace(
    np.log10(max(min_time, 1e-9)),
    np.log10(max_time * 1.05),
    50
)

# Plot histogram with styling matching panel (i) in Figure 2
ax.hist(
    simulation_times,
    bins=log_bins,
    color='#89bda9',  # Teal/green color from Figure 2 panel (i)
    edgecolor='black',
    linewidth=0.6
)

# Set log scale for x-axis
ax.set_xscale('log')
ax.set_xlim(log_bins[0], log_bins[-1])

# Labels and styling
ax.set_xlabel('Simulation time (s)', fontsize=13)
ax.set_ylabel('Samples', fontsize=13)
ax.grid(True, which='major', axis='y', alpha=0.15)

# Add panel label (similar to Figure 2)
ax.text(
    0.97, 0.92,
    '(i)',
    transform=ax.transAxes,
    va='top',
    ha='right',
    fontsize=12
)

# Tick parameters
ax.tick_params(axis='both', which='major', labelsize=9)

# Save figure
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches='tight')
fig.savefig(os.path.splitext(OUTPUT_PATH)[0] + '.svg', bbox_inches='tight')
print(f"Figure saved to: {OUTPUT_PATH}")
plt.close(fig)

print("\nDone!")
