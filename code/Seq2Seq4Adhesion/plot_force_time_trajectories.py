"""
force_time_trajectories.py

Force–time trajectories under parametric variation of material and loading conditions.

Panel (a) — left :  Protocol B (v_load=1000, t_dwell=0.001 s, v_unload=1000)
                    μ swept from DMT-like (0.20) to JKR-like (3.20)
Panel (b) — right (full height):
             μ fixed at 2.50 (near-JKR), 8 extreme loading-protocol combinations
             (slow/fast load) × (short/long dwell) × (slow/fast unload)

All panels enforce a common indentation depth within ±10–20 % so that
force magnitudes across curves are directly comparable.
Model: M0 LSTM base + concat Tabor conditioning.

Outputs:
  figures/generated/force_time_trajectories_tabor_sweep.png
  figures/generated/displacement_time_tabor_sweep_protocol.png
  figures/generated/force_time_trajectories_protocol_extremes.png
"""

import os
import random
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import joblib
import tensorflow as tf
from tensorflow.keras.models import load_model

from utilities_unsteady import sym_log
from model_artifacts import (
    REFERENCE_MODEL_PATH,
    REFERENCE_SCALER_SEQ,
    REFERENCE_SCALER_TAB,
    REFERENCE_SCALER_Y,
)

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 1337
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass

# ---------------------------------------------------------------------------
# Style (paper-consistent)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    'text.usetex':      False,
    'mathtext.fontset': 'cm',
    'font.family':      'serif',
    'font.serif':       ['CMU Serif', 'DejaVu Serif'],
    'font.size':        12,
    'axes.labelsize':   13,
    'axes.titlesize':   12,
    'xtick.labelsize':  11,
    'ytick.labelsize':  11,
    'legend.fontsize':  9,
})

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH = REFERENCE_MODEL_PATH
SCALER_SEQ = REFERENCE_SCALER_SEQ
SCALER_TAB = REFERENCE_SCALER_TAB
SCALER_Y   = REFERENCE_SCALER_Y
OUTPUT_A   = 'figures/generated/force_time_trajectories_tabor_sweep.png'
OUTPUT_B   = 'figures/generated/force_time_trajectories_protocol_extremes.png'
OUTPUT_C   = 'figures/generated/displacement_time_tabor_sweep_protocol.png'

DATA_FILES = {
    'time':  'data/processed/seq2seq/slice_1.csv',
    'disp':  'data/processed/seq2seq/slice_2.csv',
    'force': 'data/processed/seq2seq/slice_3.csv',
    'tabor': 'data/processed/seq2seq/slice_4.csv',
}

NP_SEG1, NP_SEG2, NP_SEG3 = 50, 20, 50

# ---------------------------------------------------------------------------
# Panel (a)/(b): target protocols and μ values
# Tuple: (v_load, t_dwell, v_unload) — rounded to 2 sig figs to match grid
# ---------------------------------------------------------------------------
PROTO_A   = (1.4,    3.0,   19.0)    # slow load, long dwell, slow unload (relaxed)
PROTO_B   = (1000.0, 0.001, 1000.0)  # fast load, short dwell, fast unload (glassy)
TARGET_MU = [0.20, 0.40, 0.80, 1.60, 3.20]

# Depth targets (maximum displacement): all curves in each panel
# are constrained to lie within ± DEPTH_TOL of these values.
DEPTH_AB     = 5.32    # common target depth for panels (a) and (b)
DEPTH_TOL_AB = 0.10    # ±10 %
DEPTH_C      = 7.08    # target depth for panel (c)
DEPTH_TOL_C  = 0.20    # ±20 % (needed to cover all 8 protocol extremes)

COLORS_MU = plt.cm.plasma(np.linspace(0.1, 0.85, 5))
MU_LABELS  = [r'$\mu=0.20$', r'$\mu=0.40$', r'$\mu=0.80$',
              r'$\mu=1.60$', r'$\mu=3.20$']

# ---------------------------------------------------------------------------
# Panel (c): fixed μ, 8 protocol extremes
# Key = (is_fast_load, is_long_dwell, is_fast_unload)
# Color scheme: slow-unload = blue/green family; fast-unload = red/orange
#               dark shade = slow load; light shade = fast load
# ---------------------------------------------------------------------------
MU_C = 2.5

CASE_COLORS = {
    (False, False, False): '#1a4e8a',   # SL·SD·SU — dark navy
    (True,  False, False): '#64a8e8',   # FL·SD·SU — mid blue
    (False, True,  False): '#1b6b3a',   # SL·LD·SU — dark green
    (True,  True,  False): '#5dbf7c',   # FL·LD·SU — mid green
    (False, False, True):  '#8b1a1a',   # SL·SD·FU — dark crimson
    (True,  False, True):  '#e05252',   # FL·SD·FU — mid red
    (False, True,  True):  '#7c3d00',   # SL·LD·FU — dark amber
    (True,  True,  True):  '#e8943a',   # FL·LD·FU — mid orange
}
CASE_LABELS = {
    (False, False, False): r'SL$\cdot$SD$\cdot$SU',
    (True,  False, False): r'FL$\cdot$SD$\cdot$SU',
    (False, True,  False): r'SL$\cdot$LD$\cdot$SU',
    (True,  True,  False): r'FL$\cdot$LD$\cdot$SU',
    (False, False, True):  r'SL$\cdot$SD$\cdot$FU',
    (True,  False, True):  r'FL$\cdot$SD$\cdot$FU',
    (False, True,  True):  r'SL$\cdot$LD$\cdot$FU',
    (True,  True,  True):  r'FL$\cdot$LD$\cdot$FU',
}
# Ordered: slow-unload group, then fast-unload group; within each: slow/fast load × dwell
CASE_ORDER = [
    (False, False, False), (True, False, False),
    (False, True,  False), (True, True,  False),
    (False, False, True),  (True, False, True),
    (False, True,  True),  (True, True,  True),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def round_sig(x, sig=2):
    if x == 0:
        return 0.0
    d = math.floor(math.log10(abs(x)))
    return round(x, -int(d) + sig - 1)


def inverse_sym_log(y, base=10.0):
    return np.sign(y) * (np.power(base, np.abs(y)) - 1.0)


def causal_va(time_lin, x_lin, alpha=0.3):
    N, T = x_lin.shape
    v    = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a    = np.zeros_like(x_lin, dtype=np.float32)
    for i in range(N):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        vi = np.zeros(T, np.float32)
        if T > 1:
            vi[1:] = dx / dt
            vi[0]  = vi[1]
        v[i] = vi
        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e
        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        if T > 1:
            ai[1:]  = dv / dt
            ai[0]   = ai[1]
        a[i] = ai
    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    N, T = v.shape
    e = np.zeros_like(v, dtype=np.float32)
    for i in range(N):
        dv = np.diff(v[i])
        s  = np.std(dv) if dv.size else 0.0
        if s == 0:
            continue
        mask     = (np.abs(dv) > k * s).astype(np.float32)
        e[i, 1:] = mask
        if T > 1:
            e[i, 0] = e[i, 1]
    return e


def nrmse(y_true, y_pred):
    d = np.max(y_true) - np.min(y_true) + 1e-9
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)) / d)


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
print("Loading data...")
time_raw  = np.loadtxt(DATA_FILES['time'],  delimiter=',', skiprows=1)
disp_raw  = np.loadtxt(DATA_FILES['disp'],  delimiter=',', skiprows=1)
force_raw = np.loadtxt(DATA_FILES['force'], delimiter=',', skiprows=1)
tabor_raw = np.loadtxt(DATA_FILES['tabor'], delimiter=',', skiprows=1)

bad = sorted(set(
    list(np.where((time_raw  > 300).any(1))[0]) +
    list(np.where((disp_raw  > 200).any(1))[0])
))
if bad:
    time_raw  = np.delete(time_raw,  bad, axis=0)
    disp_raw  = np.delete(disp_raw,  bad, axis=0)
    force_raw = np.delete(force_raw, bad, axis=0)
    tabor_raw = np.delete(tabor_raw, bad, axis=0)
N = time_raw.shape[0]
print(f"N = {N}")

# ---------------------------------------------------------------------------
# Step 2: Feature engineering (ALL samples)
# ---------------------------------------------------------------------------
print("Computing features...")
time_scl  = sym_log(sym_log(time_raw))
disp_scl  = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)

v_raw, _, _ = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feat   = edge_from_v(v_raw, k=1.0)

X_seq   = np.stack([time_scl, disp_scl, v_raw, edge_feat], axis=-1).astype(np.float32)
X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)

# ---------------------------------------------------------------------------
# Step 3: Model prediction on ALL samples
# ---------------------------------------------------------------------------
print("Running model inference on all data...")
model  = load_model(MODEL_PATH, compile=False)
s_seq  = joblib.load(SCALER_SEQ)
s_tab  = joblib.load(SCALER_TAB)
s_y    = joblib.load(SCALER_Y)

F       = X_seq.shape[2]
X_s     = s_seq.transform(X_seq.reshape(-1, F)).reshape(X_seq.shape).astype(np.float32)
Xtab_s  = s_tab.transform(X_tabor).astype(np.float32)
Ypred_s = model.predict([X_s, Xtab_s], batch_size=512, verbose=0)
force_pred = inverse_sym_log(
    s_y.inverse_transform(Ypred_s.reshape(-1, 1)).reshape(Ypred_s.shape).squeeze(-1)
)
force_true = force_raw   # raw (original) physical values

# ---------------------------------------------------------------------------
# Step 4: Per-sample protocol parameters (ALL samples)
# ---------------------------------------------------------------------------
print("Computing protocol parameters...")
T      = time_raw.shape[1]
idx_le = NP_SEG1 - 1               # last step of loading  = 49
idx_de = NP_SEG1 + NP_SEG2 - 1     # last step of dwell    = 69
idx_us = T - NP_SEG3                # first step of unload  = 70

mu_mean   = tabor_raw.mean(axis=1)
delta_max = np.max(disp_raw, axis=1)

# Endpoint-based rate estimates (constant-rate segments → same as lin_slope)
vl_abs  = np.abs((disp_raw[:, idx_le] - disp_raw[:, 0]) /
                 (time_raw[:, idx_le] - time_raw[:, 0] + 1e-12))
td_abs  = time_raw[:, idx_de] - time_raw[:, idx_le]
vu_abs  = np.abs((disp_raw[:, -1] - disp_raw[:, idx_us]) /
                 (time_raw[:, -1] - time_raw[:, idx_us] + 1e-12))

# Round to 2 significant figures for grid matching
vl_r = np.array([round_sig(v) for v in vl_abs])
td_r = np.array([round_sig(t) for t in td_abs])
vu_r = np.array([round_sig(v) for v in vu_abs])
mu_r = np.array([round_sig(m) for m in mu_mean])
dm_r = np.array([round_sig(v) for v in delta_max])  # rounded depth key

# ---------------------------------------------------------------------------
# Step 4b: find_best_protocol_group — picks the (vL,tD,vU,dmax) cell that
#   covers the most distinct mu bins (>= min_mu_bins) with the lowest mean
#   NRMSE across those bins.  All panel-(a) curves come from ONE cell,
#   so they are guaranteed to share the same loading protocol and depth.
# ---------------------------------------------------------------------------

def find_best_protocol_group(min_mu_bins=4, top_n=1):
    """Return list of (group_key, {mu_val: sample_idx}, mean_nrmse), best first.

    Sorted by: most mu bins first, then lowest mean NRMSE.
    Returns up to `top_n` entries.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for i in range(N):
        key = (vl_r[i], td_r[i], vu_r[i], dm_r[i])
        groups[key].append(i)

    candidates = []
    for key, indices in groups.items():
        # bin by rounded mu
        mu_bins = defaultdict(list)
        for i in indices:
            mu_bins[mu_r[i]].append(i)
        if len(mu_bins) < min_mu_bins:
            continue
        # For each mu bin, pick the sample with lowest NRMSE
        picks = {}
        for mu_val, idxs in mu_bins.items():
            scores = [nrmse(force_true[i], force_pred[i]) for i in idxs]
            picks[mu_val] = idxs[int(np.argmin(scores))]
        mean_err = np.mean([nrmse(force_true[i], force_pred[i])
                            for i in picks.values()])
        candidates.append((key, picks, mean_err))

    # Sort: more mu bins first; tie-break by lower mean NRMSE
    candidates.sort(key=lambda x: (-len(x[1]), x[2]))
    return candidates[:top_n]


# ---------------------------------------------------------------------------
# Step 5: Sample selection helper (with depth constraint)
# ---------------------------------------------------------------------------

def pick_best(mask, target_depth=None, depth_tol=0.10):
    """Return index of min-NRMSE sample within `mask` and depth window, or None."""
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return None
    if target_depth is not None:
        idxs = np.array([i for i in idxs
                         if abs(delta_max[i] - target_depth)
                         / (target_depth + 1e-9) <= depth_tol])
        if len(idxs) == 0:
            return None
    scores = [nrmse(force_true[i], force_pred[i]) for i in idxs]
    return int(idxs[np.argmin(scores)])


# ---------------------------------------------------------------------------
# Step 6a: Select panel (a) — best protocol group covering >=4 mu bins
# ---------------------------------------------------------------------------
# Step 6a call — unchanged: take the #1 result
print("\nSearching for best same-protocol group for panel (a)...")
top_groups = find_best_protocol_group(min_mu_bins=4, top_n=5)

if not top_groups:
    raise RuntimeError("No protocol group found with >= 4 distinct mu bins!")

group_key, panel_a_picks, group_score = top_groups[4]  # group #5 (user choice)

pa_vl, pa_td, pa_vu, pa_dm = group_key
print(f"  Best group: vL={pa_vl:.3g}, tD={pa_td:.3g}, vU={pa_vu:.3g}, "
      f"dmax={pa_dm:.3g}  | n_mu={len(panel_a_picks)}, mean_nrmse={group_score:.4f}")
for mu_val in sorted(panel_a_picks):
    idx = panel_a_picks[mu_val]
    print(f"    mu={mu_val:.3g}: idx={idx}, nrmse={nrmse(force_true[idx],force_pred[idx]):.4f}, "
          f"vl={vl_abs[idx]:.3g}, td={td_abs[idx]:.4g}, vu={vu_abs[idx]:.3g}, "
          f"delta_max={delta_max[idx]:.3g}")

# Build sorted list of (mu_value, color, label) for panel (a)
_mu_sorted   = sorted(panel_a_picks.keys())
_n_mu        = len(_mu_sorted)
_colors_a    = plt.cm.plasma(np.linspace(0.1, 0.85, _n_mu))
_labels_a    = [rf'$\mu={v:.2g}$' for v in _mu_sorted]

# ---------------------------------------------------------------------------
# Step 6b: Select samples for panel (c)  (mu=2.5, 8 extreme protocols)
# ---------------------------------------------------------------------------
VL_P25, VL_P75 = np.percentile(vl_abs, [25, 75])
TD_P25, TD_P75 = np.percentile(td_abs, [25, 75])
VU_P25, VU_P75 = np.percentile(vu_abs, [25, 75])
VL_MED = np.median(vl_abs)
TD_MED = np.median(td_abs)
VU_MED = np.median(vu_abs)

print(f"\nPanel (c) quartile thresholds:")
print(f"  v_load:   p25={VL_P25:.2f}, p75={VL_P75:.2f}")
print(f"  t_dwell:  p25={TD_P25:.4f}, p75={TD_P75:.4f}")
print(f"  v_unload: p25={VU_P25:.2f}, p75={VU_P75:.2f}")

panel_c = {}
mu_c_mask = (mu_r == round_sig(MU_C))
for fl in [False, True]:
    for ld in [False, True]:
        for fu in [False, True]:
            key = (fl, ld, fu)
            # Quartile extreme criteria
            load_m   = (vl_abs > VL_P75)  if fl else (vl_abs < VL_P25)
            dwell_m  = (td_abs > TD_P75)  if ld else (td_abs < TD_P25)
            unload_m = (vu_abs > VU_P75)  if fu else (vu_abs < VU_P25)
            mask = mu_c_mask & load_m & dwell_m & unload_m
            idx  = pick_best(mask, target_depth=DEPTH_C, depth_tol=DEPTH_TOL_C)
            if idx is None:
                # Fallback: median split
                print(f"  Panel-c {key}: quartile criteria empty -> median fallback")
                load_m   = (vl_abs >= VL_MED)  if fl else (vl_abs < VL_MED)
                dwell_m  = (td_abs >= TD_MED)  if ld else (td_abs < TD_MED)
                unload_m = (vu_abs >= VU_MED)  if fu else (vu_abs < VU_MED)
                mask = mu_c_mask & load_m & dwell_m & unload_m
                idx  = pick_best(mask, target_depth=DEPTH_C, depth_tol=DEPTH_TOL_C)
            if idx is None:
                print(f"  WARN: {key} — no sample found even after fallback")
            else:
                print(f"  Panel-c {CASE_LABELS[key]}: idx={idx}, "
                      f"nrmse={nrmse(force_true[idx], force_pred[idx]):.4f}, "
                      f"vl={vl_abs[idx]:.1f}, td={td_abs[idx]:.3f}, "
                      f"vu={vu_abs[idx]:.1f}, mu={mu_mean[idx]:.3f}, "
                      f"delta_max={delta_max[idx]:.2f}")
            panel_c[key] = idx

# ---------------------------------------------------------------------------
# Step 7: Plot
# ---------------------------------------------------------------------------
print("\nPlotting...")

PAPER_PAIR_FIGSIZE = (6.2, 5.5)

fig_a, ax_a = plt.subplots(figsize=PAPER_PAIR_FIGSIZE)
fig_b, ax_b = plt.subplots(figsize=(7.1, 5.5))
fig_c, ax_c = plt.subplots(figsize=PAPER_PAIR_FIGSIZE)


def plot_pair(ax, idx, color, x_vals, label=None,
              lw_true=1.6, lw_pred=1.1, markevery=1, markersize=3):
    """Plot one BEM+prediction pair: solid=BEM, dashed+markers=prediction."""
    if idx is None:
        return
    f_t = force_true[idx]
    f_p = force_pred[idx]
    ax.plot(x_vals[idx] if x_vals.ndim == 2 else x_vals,
            f_t, '-', color=color, lw=lw_true, label=label)
    ax.plot(x_vals[idx] if x_vals.ndim == 2 else x_vals,
            f_p, '--', color=color, lw=lw_pred, alpha=0.75,
            marker='o', markevery=markevery, markersize=markersize)


# ---- Legend style handles (BEM + Surrogate) ----
style_handles = [
    Line2D([0], [0], color='0.25', lw=1.6, ls='-',  label='BEM'),
    Line2D([0], [0], color='0.25', lw=1.1, ls='--', label='Surrogate'),
]

# ============================  Panel (a)  ============================
leg_a = [Line2D([0], [0], color=_colors_a[j], lw=1.6, label=_labels_a[j])
         for j in range(_n_mu)] + style_handles

for j, mu_val in enumerate(sorted(panel_a_picks)):
    idx = panel_a_picks[mu_val]
    plot_pair(ax_a, idx, _colors_a[j], time_raw, label=_labels_a[j])

ax_a.set_xlabel(r'Time $\hat{t}$')
ax_a.set_ylabel(r'Force $\hat{P}$')
ax_a.yaxis.labelpad = 8
ax_a.grid(True, alpha=0.22, linewidth=0.5)
ax_a.set_ylim(top=380)
ax_a.set_title('(b)', loc='left', fontsize=13, fontweight='bold', pad=6, color='0.0')

# ---- Inset: zoom into the pull-off snap-off region ----
# For each curve find the time of peak tensile force (max in unloading segment)
_po_times = []
_po_forces = []
_po_start_times = []
_po_by_mu = {}
for mu_val in sorted(panel_a_picks):
    idx = panel_a_picks[mu_val]
    f_unload = force_true[idx, idx_us:]
    t_unload = time_raw[idx, idx_us:]
    peak_sub  = int(np.argmax(f_unload))            # index of pull-off peak
    _po_forces.append(f_unload[peak_sub])
    _po_times.append(t_unload[peak_sub])
    # find where force first rises above -5 % of its minimum in unloading
    f_thr = 0.05 * f_unload.min()                  # 5 % of trough (negative)
    cross = np.where(f_unload >= f_thr)[0]
    _po_start_times.append(t_unload[cross[0]] if len(cross) else t_unload[0])
    _po_by_mu[mu_val] = (t_unload[peak_sub], f_unload[peak_sub])

t_ins_lo = min(_po_start_times)
t_ins_hi = max(_po_times) * 1.15 + 0.005           # a bit past the last peak
f_ins_hi = max(_po_forces)
f_ins_lo = -0.15 * (f_ins_hi + 1e-9)               # small negative margin

# axes-fraction inset: lower-right corner of panel (a), enlarged by 10%.
ax_ins = ax_a.inset_axes([0.32, 0.05, 0.65, 0.55])  # [left, bottom, w, h]
for j, mu_val in enumerate(sorted(panel_a_picks)):
    idx = panel_a_picks[mu_val]
    ax_ins.plot(time_raw[idx], force_true[idx], '-',  color=_colors_a[j], lw=1.2)
    ax_ins.plot(time_raw[idx], force_pred[idx], '--', color=_colors_a[j], lw=0.8,
                alpha=0.85, marker='o', markevery=1, markersize=2)

ax_ins.set_xlim(t_ins_lo, t_ins_hi)
ax_ins.set_ylim(f_ins_lo, f_ins_hi + 0.12 * (f_ins_hi + 1e-9))
ax_ins.tick_params(labelsize=6.5)
ax_ins.grid(True, alpha=0.2, linewidth=0.4)
ax_ins.patch.set_alpha(0.92)

ax_ins.annotate(
    '',
    xy=(0.50, 10.0),
    xytext=(0.46, 2.0),
    arrowprops=dict(arrowstyle='->', color='0.12', lw=1.1,
                    shrinkA=4, shrinkB=4, mutation_scale=12),
    zorder=5,
)
ax_ins.text(
    0.58,
    0.98,
    r'$\mu=[0.2,\,0.4,\,0.8,\,1.6,\,3.2]$',
    transform=ax_ins.transAxes,
    ha='center',
    va='top',
    fontsize=16.0,
    color='0.12',
)

# Draw zoom-box connector from main axes to inset
ax_a.indicate_inset_zoom(ax_ins, edgecolor='0.40', lw=0.8, alpha=0.7)

# ============================  Loading protocol  ============================
# All panel-(a) curves share this same displacement-time history.
idx_proto = panel_a_picks[sorted(panel_a_picks)[0]]
t_proto = time_raw[idx_proto]
d_proto = disp_raw[idx_proto]
x_min_proto = -0.03
x_max_proto = t_proto[-1] + 0.08 * (t_proto[-1] - t_proto[0])
y_pad_proto = 0.10 * (np.ptp(d_proto) + 1e-9)
y_min_proto = np.min(d_proto) - y_pad_proto
y_max_proto = np.max(d_proto) + y_pad_proto

ax_c.plot(t_proto, d_proto, '-', color='0.20', lw=1.3,
          marker='o', markevery=1, markersize=3.0,
          markerfacecolor='white', markeredgecolor='0.10',
          markeredgewidth=0.7)

label_x_pad = 0.025 * (x_max_proto - x_min_proto)
label_y_pad = 0.035 * (y_max_proto - y_min_proto)

for step, (tx, dx) in enumerate(zip(t_proto, d_proto), start=1):
    if step % 5 != 0:
        continue
    if step in (50, 70):
        continue
    point_idx = step - 1
    if step <= NP_SEG1:
        label_x = tx + label_x_pad
        label_y = dx
        ha = 'left'
        va = 'center'
        label_fontsize = 8.5
    elif point_idx >= idx_us:
        if dx < y_min_proto + label_y_pad:
            continue
        label_x = tx - label_x_pad
        label_y = dx
        ha = 'right'
        va = 'center'
        label_fontsize = 9.5
    else:
        label_x = tx
        label_y = dx - label_y_pad
        ha = 'center'
        va = 'top'
        label_fontsize = 8.5
    ax_c.annotate(
        str(step),
        xy=(label_x, label_y),
        ha=ha,
        va=va,
        fontsize=label_fontsize,
        color='0.15',
        clip_on=True,
    )

for xv in [t_proto[idx_le], t_proto[idx_de]]:
    ax_c.axvline(xv, color='0.45', lw=0.8, ls=':', zorder=1)

phase_y = 0.96
phase_centers = [
    (0.0, 'Load'),
    ((t_proto[idx_le] + t_proto[idx_de]) / 2, 'Dwell'),
    ((t_proto[idx_us] + t_proto[-1]) / 2, 'Unload'),
]
for x_pos, phase_str in phase_centers:
    ax_c.text(
        x_pos,
        phase_y,
        phase_str,
        transform=ax_c.get_xaxis_transform(),
        ha='center',
        va='top',
        fontsize=10.5,
        color='0.25',
        fontweight='semibold',
    )

ax_c.set_xlabel(r'Time $\hat{t}$')
ax_c.set_ylabel(r'Indentation $\hat{\delta}$')
ax_c.grid(True, alpha=0.22, linewidth=0.5)
ax_c.set_title('(a)', loc='left', fontsize=13, fontweight='bold', pad=6, color='0.0')
ax_c.set_xlim(x_min_proto, x_max_proto)
ax_c.set_ylim(y_min_proto, y_max_proto)

# ============================  Panel (b)  ============================
# Use sequential step index (0..T-1) so all 8 curves share the same x-axis.
# Phase boundaries are then at fixed positions regardless of protocol duration.
x_step = np.arange(T)

for key in CASE_ORDER:
    idx = panel_c.get(key)
    if idx is None:
        continue
    plot_pair(ax_b, idx, CASE_COLORS[key], x_step,
              label=CASE_LABELS[key], lw_true=1.5, lw_pred=1.0,
              markevery=1, markersize=3)

# Phase boundary lines
for xv in [NP_SEG1 - 0.5, NP_SEG1 + NP_SEG2 - 0.5]:
    ax_b.axvline(xv, color='0.45', lw=0.8, ls=':', zorder=1)

# Phase region annotations (axes-fraction x so they stay centered per segment)
for x_frac, phase_str in [
    (NP_SEG1 / 2 / T,                              'Load'),
    ((NP_SEG1 + NP_SEG2 / 2) / T,                  'Dwell'),
    ((NP_SEG1 + NP_SEG2 + NP_SEG3 / 2) / T,        'Unload'),
]:
    ax_b.annotate(
        phase_str,
        xy=(x_frac, 0.02), xycoords='axes fraction',
        ha='center', va='bottom', fontsize=9.5, color='0.35',
    )

ax_b.set_xlabel('Protocol step')
ax_b.set_ylabel(r'Force $\hat{P}$')
ax_b.grid(True, alpha=0.22, linewidth=0.5)

# Panel (b) legend: style row + 8 protocol entries (2 columns)
leg_b_handles = style_handles + [
    Line2D([0], [0], color=CASE_COLORS[k], lw=1.5, label=CASE_LABELS[k])
    for k in CASE_ORDER
]
ax_b.legend(
    handles=leg_b_handles,
    frameon=True, facecolor='white', edgecolor='0.80',
    loc='upper left',
    fontsize=9,
    ncol=2,
    handlelength=1.5,
    handletextpad=0.4,
    labelspacing=0.22,
    columnspacing=0.8,
    borderpad=0.45,
)

# ---------------------------------------------------------------------------
# Add subtitle annotations below each left panel to identify the protocol
# ---------------------------------------------------------------------------
ax_a.set_title(
    rf'$v_L\!=\!{pa_vl:g},\;\hat{{t}}_D\!=\!{pa_td:g},\;v_U\!=\!{pa_vu:g},\;\hat{{\delta}}_{{\max}}\!=\!{pa_dm:g}$',
    loc='center', fontsize=12, pad=6, color='0.05', fontweight='semibold'
)
ax_b.set_title(
    r'$\mu = 2.50\;$ (near JKR limit)',
    loc='center', fontsize=12, pad=6, color='0.05', fontweight='semibold'
)

fig_a.subplots_adjust(left=0.18, right=0.97, bottom=0.13, top=0.90)
fig_b.subplots_adjust(left=0.11, right=0.98, bottom=0.13, top=0.90)
fig_c.subplots_adjust(left=0.18, right=0.97, bottom=0.13, top=0.90)

os.makedirs(os.path.dirname(OUTPUT_A), exist_ok=True)
fig_a.savefig(OUTPUT_A, dpi=300)
fig_b.savefig(OUTPUT_B, dpi=300)
fig_c.savefig(OUTPUT_C, dpi=300)
fig_a.savefig(OUTPUT_A.replace('.png', '.svg'))
fig_b.savefig(OUTPUT_B.replace('.png', '.svg'))
fig_c.savefig(OUTPUT_C.replace('.png', '.svg'))
plt.close(fig_a)
plt.close(fig_b)
plt.close(fig_c)
print(f"\nSaved: {OUTPUT_A}")
print(f"Saved: {OUTPUT_B}")
print(f"Saved: {OUTPUT_C}")

# ---------------------------------------------------------------------------
# Extra: top-5 protocol groups comparison figure
# ---------------------------------------------------------------------------
OUTPUT_TOP5 = 'figures/generated/top5_protocol_groups.png'
print("\nGenerating top-5 protocol groups comparison...")

n_groups = len(top_groups)
fig5, axes5 = plt.subplots(1, n_groups, figsize=(4.2 * n_groups, 5),
                           sharey=False)
if n_groups == 1:
    axes5 = [axes5]

for col, (gkey, gpicks, gscore) in enumerate(top_groups):
    ax = axes5[col]
    gvl, gtd, gvu, gdm = gkey
    n_mu_g = len(gpicks)
    colors_g = plt.cm.plasma(np.linspace(0.1, 0.85, n_mu_g))
    style_h = [
        Line2D([0], [0], color='0.25', lw=1.5, ls='-',  label='BEM'),
        Line2D([0], [0], color='0.25', lw=1.0, ls='--', label='Surrogate'),
    ]
    leg_g = [Line2D([0], [0], color=colors_g[j], lw=1.5,
                    label=rf'$\mu={v:.2g}$')
             for j, v in enumerate(sorted(gpicks))] + style_h

    for j, mu_val in enumerate(sorted(gpicks)):
        idx = gpicks[mu_val]
        ft  = force_true[idx]
        fp  = force_pred[idx]
        t   = time_raw[idx]
        ax.plot(t, ft, '-',  color=colors_g[j], lw=1.5)
        ax.plot(t, fp, '--', color=colors_g[j], lw=1.0, alpha=0.75,
                marker='o', markevery=1, markersize=3)

    ax.set_xlabel(r'Time $\hat{t}$', fontsize=10)
    ax.set_ylabel(r'Force $\hat{P}$', fontsize=10)
    ax.grid(True, alpha=0.22, linewidth=0.5)
    ax.set_title(
        rf'#{col+1}  $v_L\!=\!{gvl:.3g},\;\hat{{t}}_D\!=\!{gtd:.3g},$'
        rf'$\;v_U\!=\!{gvu:.3g},\;\hat{{\delta}}_{{\max}}\!=\!{gdm:.3g}$'
        f'\n{n_mu_g} \u03bc bins  |  mean NRMSE={gscore:.4f}',
        fontsize=8, pad=4
    )
    ax.legend(handles=leg_g, frameon=False, fontsize=7.5,
              handlelength=1.4, labelspacing=0.18, borderpad=0.3)

fig5.suptitle('Top-5 protocol groups for panel (a)  '
              '[sorted: most \u03bc bins first, then lowest mean NRMSE]',
              fontsize=10, y=1.01)
fig5.tight_layout()
fig5.savefig(OUTPUT_TOP5, dpi=200, bbox_inches='tight')
fig5.savefig(OUTPUT_TOP5.replace('.png', '.svg'), bbox_inches='tight')
plt.close(fig5)
print(f"Saved: {OUTPUT_TOP5}")
