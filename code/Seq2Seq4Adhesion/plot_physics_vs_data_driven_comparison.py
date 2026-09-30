"""
compare_physics_vs_datadriven.py

Plots the validation-MSE learning curves comparing:
        - Config A  (data-driven):        time + indentation only (2 channels)
        - Config D  (physics-guided):     + velocity + edge detection (4 channels)

Both trained on M0 (LSTM 256->128 + concat Tabor conditioning) with identical
hyperparameters and the same 80/10/10 train/val/test split (seed=42).

History files:
  - Figures/training_history_M0_concat_config_a.json   (Config A)
  - Figures/training_history_model0_concat.json          (Config D)

Output:
  - Figures/physics_informed_vs_data_driven_comparison.png
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel, save_paper_figure
from appendix_g11_style import (
    DATA_DRIVEN_COLOR, PAPER_100_COLOR, PANEL_LABEL_X, PANEL_LABEL_Y, apply_shared_axes,
    PANEL_SIZE, X_LIMITS, Y_LIMITS,
)

# ---------------------------------------------------------------------------
# Style — matches the rest of the paper (see intuition_forward_pass.py and
# pareto.py for the canonical rcParams and margin conventions used here).
# ---------------------------------------------------------------------------
apply_paper_style(plt)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HISTORY_A = 'results/training/training_history_M0_concat_config_a.json'
HISTORY_D = 'results/training/training_history_model0_concat.json'
OUTPUT    = 'figures/generated/physics_informed_vs_data_driven_comparison.png'

for path in (HISTORY_A, HISTORY_D):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"History file not found: {path}\n"
            "Run main_M0_ConfigA_vs_ConfigD.py (Config A) and "
            "main_comparison_Tier1_D.py (Config D) first."
        )

# ---------------------------------------------------------------------------
# Load histories
# ---------------------------------------------------------------------------
with open(HISTORY_A) as f:
    hist_a = json.load(f)
with open(HISTORY_D) as f:
    hist_d = json.load(f)

val_a = np.asarray(hist_a['val_loss'], dtype=float)
val_d = np.asarray(hist_d['val_loss'], dtype=float)

epochs_a = np.arange(1, len(val_a) + 1)
epochs_d = np.arange(1, len(val_d) + 1)

best_a = float(np.min(val_a))
best_d = float(np.min(val_d))

print(f"Data-driven — epochs: {len(val_a)}, best val MSE: {best_a:.6f}")
print(f"Physics-guided — epochs: {len(val_d)}, best val MSE: {best_d:.6f}")
print(f"Improvement: {best_a / best_d:.1f}x")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
COLOR_A = DATA_DRIVEN_COLOR
COLOR_D = PAPER_100_COLOR

fig, ax = plt.subplots(figsize=figure_size(PANEL_SIZE))

ax.plot(epochs_a, val_a, color=COLOR_A, linewidth=2.0,
        label='Data-driven', zorder=3)
ax.plot(epochs_d, val_d, color=COLOR_D, linewidth=2.0,
        label='Physics-guided', zorder=3)

# Horizontal dashed reference lines at best val_loss
x_right = max(len(val_a), len(val_d))
ax.axhline(best_a, color=COLOR_A, linewidth=1.0, linestyle='--', alpha=0.6, zorder=2)
ax.axhline(best_d, color=COLOR_D, linewidth=1.0, linestyle='--', alpha=0.6, zorder=2)

apply_shared_axes(ax)
ax.set_xlabel('Epoch')
ax.set_ylabel('Validation MSE')
ax.legend(frameon=False, loc='upper right', handlelength=2.2)
ax.tick_params(axis='both', labelsize=STYLE["tick"])
ax.text(PANEL_LABEL_X, PANEL_LABEL_Y, '(a)', transform=ax.transAxes, ha='left', va='top',
        fontsize=STYLE['panel_label'], fontweight='normal')

# Fixed margins tuned to the appendix learning-curve style used in pareto.py.
fig.subplots_adjust(left=0.18, right=0.96, bottom=0.18, top=0.95)

save_paper_figure(fig, OUTPUT, dpi=300)
save_panel(fig, 'figures/generated/figure_H11.png', PANEL_SIZE, fixed_layout=False)
plt.close(fig)

print(f"\nSaved: {OUTPUT}")
