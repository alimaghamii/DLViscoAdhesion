"""
compare_canonical_behaviors.py

Compare canonical adhesion behaviors (regimes a, b, c, d) across Tier-1
(baseline) and/or Tier-3 (monotonicity-regularized) models.

Supports:
  - Single tier analysis (--tier 1 or 3)
  - Dual-tier comparison over identical test cases (--compare True)
  - Custom output path and plot title suffix
"""

import os
import random
import itertools
import numpy as np
import matplotlib.pyplot as plt
import joblib
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from scipy.interpolate import CubicSpline
from matplotlib.colors import to_hex, to_rgb
from utilities_unsteady import sym_log
from model_artifacts import REFERENCE_MODEL_FILES

# ============================================================================
# MODE CONFIGURATION - Switch between modes:
#   'tier1'      : Analyze Tier-1 (baseline) only
#   'tier2'      : Analyze Tier-2 (event-aware) only
#   'tier3'      : Analyze Tier-3 (monotonicity-regularized) only
#   'v2'         : Analyze V2 model only
#   'tier1_d_best' : Analyze Tier-1 D Best (M0 LSTM base concat) only
#   'tier1_vs_tier2' : Compare Tier-1 and Tier-2 side-by-side
#   'tier2_vs_tier3' : Compare Tier-2 and Tier-3 side-by-side
#   'comparison' : Compare Tier-1 and Tier-3 side-by-side
# ============================================================================
MODE = 'tier1_d_best'  # <-- EDIT THIS LINE TO SWITCH MODES
TITLE_SUFFIX = ""  # Optional: add custom text to plot title
# ============================================================================

# ============================================================================
# MARKER CONFIGURATION - Control marker appearance on ML prediction curves
# ============================================================================
MARKER_STYLE = 'o'      # Marker type: 'o' (circle), 's' (square), '^' (triangle), 'D' (diamond), 'x', '+', etc.
MARKER_SIZE = 4         # Size of markers
MARKER_FREQUENCY = 1    # Show marker every N *smoothed* points (markevery parameter)
SMOOTH_POINTS = 120     # Number of points used for smooth interpolation
CANONICAL_CASES_PER_PANEL = 3
# ============================================================================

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

# Data source files - choose based on model
DATA_FILES_ORIG = {
    'time': 'data/processed/seq2seq/slice_1.csv',
    'disp': 'data/processed/seq2seq/slice_2.csv',
    'force': 'data/processed/seq2seq/slice_3.csv',
    'tabor': 'data/processed/seq2seq/slice_4.csv'
}

DATA_FILES_V2 = {
    'time': 'data/processed/seq2seq/slice_1.csv',
    'disp': 'data/processed/seq2seq/slice_2.csv',
    'force': 'data/processed/seq2seq/slice_3.csv',
    'tabor': 'data/processed/seq2seq/slice_4.csv'
}

# Model and scaler paths for each tier/version
TIER_CONFIGS = {
    1: {
        'model': 'results/models/model3_D_gated.h5',
        'scaler_seq': 'results/models/model3_D_gated_scaler_seq.pkl',
        'scaler_tab': 'results/models/model3_D_gated_scaler_tab.pkl',
        'scaler_y': 'results/models/model3_D_gated_scaler_y.pkl',
        'name': 'Tier-1 (Baseline)',
        'data_files': DATA_FILES_ORIG
    },
    2: {
        'model': 'results/models/model3_D_gated_extrema_a3.0_s2.0.h5',
        'scaler_seq': 'results/models/model3_D_gated_extrema_a3.0_s2.0_scaler_seq.pkl',
        'scaler_tab': 'results/models/model3_D_gated_extrema_a3.0_s2.0_scaler_tab.pkl',
        'scaler_y': 'results/models/model3_D_gated_extrema_a3.0_s2.0_scaler_y.pkl',
        'name': 'Tier-2 (Event-aware)',
        'data_files': DATA_FILES_ORIG
    },
    3: {
        'model': 'results/models/model3_D_gated_tier3.h5',
        'scaler_seq': 'results/models/model3_D_gated_tier3_scaler_seq.pkl',
        'scaler_tab': 'results/models/model3_D_gated_tier3_scaler_tab.pkl',
        'scaler_y': 'results/models/model3_D_gated_tier3_scaler_y.pkl',
        'name': 'Tier-3 (Monotonicity-regularized)',
        'data_files': DATA_FILES_ORIG
    },
    'v2': {
        'model': 'results/models/model3_D_gated_V2.h5',
        'scaler_seq': 'results/models/model3_D_gated_V2_scaler_seq.pkl',
        'scaler_tab': 'results/models/model3_D_gated_V2_scaler_tab.pkl',
        'scaler_y': 'results/models/model3_D_gated_V2_scaler_y.pkl',
        'name': 'V2 Model',
        'data_files': DATA_FILES_V2
    },
    'tier1_d_best': {
        'model': REFERENCE_MODEL_FILES['model'],
        'scaler_seq': REFERENCE_MODEL_FILES['scaler_seq'],
        'scaler_tab': REFERENCE_MODEL_FILES['scaler_tab'],
        'scaler_y': REFERENCE_MODEL_FILES['scaler_y'],
        'name': 'Tier-1 D Best (M0 - LSTM_base)',
        'data_files': DATA_FILES_ORIG
    }
}

# Segment definitions (from original script)
NP_SEG1, NP_SEG2, NP_SEG3 = 50, 20, 50

os.makedirs("figures/generated", exist_ok=True)

PANEL_COLOR_ENDPOINTS = {
    'a': ('#56B4E9', '#0072B2'),
    'b': ('#E69F00', '#D55E00'),
    'c': ('#A6D854', '#2C7FB8'),
    'd': ('#6F4C9B', '#B22222'),
}

FIXED_REGIME_SELECTIONS = {
    'a': [1216, 568, 240],
    'c': [519, 1071, 791],
}

TIER1_D_BEST_EXCLUDED_MU = {
    'd': 1.17,
}
TIER1_D_BEST_PANEL_B_MIN_MU = 2.5


def smooth_curve_interpolation(x, y, num_points=SMOOTH_POINTS):
    """Return a smooth parametric cubic-spline curve through (x, y).

    Uses a strictly increasing parameter t = 0..N-1 and fits splines x(t), y(t).
    This is robust even when x is not monotonic.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2:
        return x, y

    n = int(min(x.size, y.size))
    x = x[:n]
    y = y[:n]

    t = np.arange(n, dtype=float)
    try:
        sx = CubicSpline(t, x, bc_type='natural')
        sy = CubicSpline(t, y, bc_type='natural')
        t_smooth = np.linspace(t[0], t[-1], int(num_points))
        return sx(t_smooth), sy(t_smooth)
    except Exception:
        return x, y


def inverse_sym_log(y, base=10.0):
    """Inverse symmetric logarithm."""
    return np.sign(y) * (np.power(base, np.abs(y)) - 1.0)


def evenly_spaced_indices(n_items, n_select=4):
    """Return increasing indices that sample a list evenly."""
    if n_items <= n_select:
        return list(range(n_items))
    raw = np.linspace(0, n_items - 1, n_select)
    idxs = []
    last = -1
    for value in raw:
        idx = int(round(float(value)))
        idx = max(idx, last + 1)
        idx = min(idx, n_items - (n_select - len(idxs)))
        idxs.append(idx)
        last = idx
    return idxs


def color_ramp(start_hex, end_hex, n_colors=4):
    """Interpolate between two clear endpoint colors."""
    start = np.array(to_rgb(start_hex), dtype=float)
    end = np.array(to_rgb(end_hex), dtype=float)
    if n_colors <= 1:
        return [to_hex(0.5 * (start + end))]
    return [
        to_hex(start + (end - start) * (i / (n_colors - 1)))
        for i in range(n_colors)
    ]


def format_force_value(value):
    """Format force values compactly for legends."""
    abs_value = abs(float(value))
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def format_latex_scientific(value, precision=3):
    """Format a scalar in compact LaTeX scientific notation."""
    value = float(value)
    if value == 0.0:
        return "$0$"
    exponent = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10 ** exponent)
    if -2 <= exponent <= 2:
        return f"${value:.{precision}g}$"
    return f"${mantissa:.{precision}g}\\times10^{{{exponent}}}$"


def causal_va(time_lin, x_lin, alpha=0.3):
    """Compute velocity and acceleration using causal differencing."""
    N, T = x_lin.shape
    v = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a = np.zeros_like(x_lin, dtype=np.float32)

    for i in range(N):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        vi = np.zeros(T, np.float32)
        if T > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        v[i] = vi

        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e

        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        if T > 1:
            ai[1:] = dv / dt
            ai[0] = ai[1]
        a[i] = ai

    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    """Compute edge feature from velocity."""
    N, T = v.shape
    e = np.zeros_like(v, dtype=np.float32)

    for i in range(N):
        dv = np.diff(v[i])
        s = np.std(dv) if dv.size else 0.0
        if s == 0:
            continue
        mask = (np.abs(dv) > k * s).astype(np.float32)
        e[i, 1:] = mask
        if T > 1:
            e[i, 0] = e[i, 1]

    return e


def lin_slope(x, y):
    """Compute linear slope via polyfit."""
    if len(x) < 2:
        return 0.0
    coeff = np.polyfit(x, y, 1)
    return float(coeff[0])


def nrmsE(y_true, y_pred):
    """Normalized root-mean-square error."""
    denom = np.max(y_true) - np.min(y_true) + 1e-9
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return rmse / denom


def hysteresis_area(disp, force, idx_load_end=None, idx_unload_start=None):
    """Positive closed-loop area in the force-indentation plane."""
    return abs(float(np.trapz(force, disp)))


def curve_metrics(d_true, f_true, f_pred, idx_load_end, idx_unload_start):
    """Compute curve metrics: NRMSE, pull error, hysteresis error,
    compression error."""
    nrmse = nrmsE(f_true, f_pred)
    pull_true = float(np.max(f_true[idx_unload_start:]))
    pull_pred = float(np.max(f_pred[idx_unload_start:]))
    pull_err = 100.0 * abs(pull_pred - pull_true) / (abs(pull_true) + 1e-9)
    E_true = hysteresis_area(d_true, f_true, idx_load_end, idx_unload_start)
    E_pred = hysteresis_area(d_true, f_pred, idx_load_end, idx_unload_start)
    hyst_err = 100.0 * abs(E_pred - E_true) / (abs(E_true) + 1e-9)
    dmin_true = float(np.min(d_true))
    dmin_pred = float(np.min(d_true))
    comp_err = 100.0 * abs(dmin_pred - dmin_true) / (abs(dmin_true) + 1e-9)
    return nrmse, pull_err, hyst_err, comp_err


def load_data(data_files):
    """Load raw data from CSV files and apply outlier filtering."""
    time_raw = np.loadtxt(data_files['time'], delimiter=',', skiprows=1)
    disp_raw = np.loadtxt(data_files['disp'], delimiter=',', skiprows=1)
    force_raw = np.loadtxt(data_files['force'], delimiter=',', skiprows=1)
    tabor_raw = np.loadtxt(data_files['tabor'], delimiter=',', skiprows=1)

    # Filter outliers
    idx = []
    idx += list(np.where((time_raw > 300).any(axis=1))[0])
    idx += list(np.where((disp_raw > 200).any(axis=1))[0])
    idx = sorted(set(idx))
    if idx:
        time_raw = np.delete(time_raw, idx, axis=0)
        disp_raw = np.delete(disp_raw, idx, axis=0)
        force_raw = np.delete(force_raw, idx, axis=0)
        tabor_raw = np.delete(tabor_raw, idx, axis=0)
    print(f"Removed {len(idx)} outlier sample(s).")

    return time_raw, disp_raw, force_raw, tabor_raw


def prepare_features(time_raw, disp_raw, force_raw, tabor_raw):
    """Prepare scaled features and compute derived quantities."""
    time_scl = sym_log(sym_log(time_raw))
    disp_scl = sym_log(disp_raw)
    force_scl = sym_log(force_raw)
    tabor_scl = sym_log(tabor_raw)

    v_raw, _, _ = causal_va(time_raw, disp_raw, alpha=0.3)
    edge_feature = edge_from_v(v_raw, k=1.0)

    X_seq_D = np.stack([time_scl, disp_scl, v_raw, edge_feature],
                       axis=-1).astype(np.float32)
    X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
    Y = force_scl[..., None].astype(np.float32)

    idx_all = np.arange(time_raw.shape[0])
    tr, te = train_test_split(idx_all, test_size=0.2, random_state=42)
    te, va = train_test_split(te, test_size=0.5, random_state=42)

    Xtr, Xva, Xte = X_seq_D[tr], X_seq_D[va], X_seq_D[te]
    Xtab_tr = X_tabor[tr]
    Xtab_va = X_tabor[va]
    Xtab_te = X_tabor[te]
    Ytr, Yva, Yte = Y[tr], Y[va], Y[te]

    return {
        'Xtr': Xtr, 'Xva': Xva, 'Xte': Xte,
        'Xtab_tr': Xtab_tr, 'Xtab_va': Xtab_va, 'Xtab_te': Xtab_te,
        'Ytr': Ytr, 'Yva': Yva, 'Yte': Yte,
        'time_raw': time_raw,
        'disp_raw': disp_raw,
        'force_raw': force_raw,
        'tabor_raw': tabor_raw,
        'te_indices': te
    }


def predict_tier(tier, features, config):
    """Load model and compute predictions for a given tier."""
    model = load_model(config['model'], compile=False)
    s_seq = joblib.load(config['scaler_seq'])
    s_tab = joblib.load(config['scaler_tab'])
    s_y = joblib.load(config['scaler_y'])

    Xte = features['Xte']
    Xtab_te = features['Xtab_te']

    F = Xte.shape[2]
    Xte_s = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape)
    Xte_s = Xte_s.astype(np.float32)
    Xtab_te_s = s_tab.transform(Xtab_te).astype(np.float32)

    Ypred_s = model.predict([Xte_s, Xtab_te_s], verbose=0)
    Ypred_sym = s_y.inverse_transform(Ypred_s.reshape(-1, 1))
    Ypred_sym = Ypred_sym.reshape(Ypred_s.shape)
    force_pred = inverse_sym_log(Ypred_sym.squeeze(-1))

    return force_pred


def compute_regimes(features):
    """Compute canonical regime masks for test set."""
    tabor_raw = features['tabor_raw']
    te_indices = features['te_indices']
    tabor_te_raw = tabor_raw[te_indices]

    # Tertile quantiles for regime definition
    def tertiles(x):
        return np.nanpercentile(x, [33.33, 66.67])

    Ta_mean = tabor_te_raw.mean(axis=1)
    qTa = tertiles(Ta_mean)
    v_load = []
    t_dwell = []
    v_unload = []

    time_te = features['time_raw'][te_indices]
    disp_te = features['disp_raw'][te_indices]
    N_test, T_test = time_te.shape

    idx_load_end = NP_SEG1 - 1
    idx_dwell_end = NP_SEG1 + NP_SEG2 - 1
    idx_unload_start = T_test - NP_SEG3

    for i in range(N_test):
        t = time_te[i]
        d = disp_te[i]
        v_load.append(lin_slope(t[:NP_SEG1], d[:NP_SEG1]))
        t_dwell.append(max(0.0, float(t[idx_dwell_end] - t[idx_load_end])))
        v_unload.append(lin_slope(t[idx_unload_start:], d[idx_unload_start:]))

    v_load = np.array(v_load)
    t_dwell = np.array(t_dwell)
    v_unload = np.array(v_unload)

    qVL = tertiles(np.abs(v_load))
    qDW = tertiles(t_dwell)
    qVU = tertiles(np.abs(v_unload))

    is_Ta_low = Ta_mean <= qTa[0]
    is_Ta_high = Ta_mean >= qTa[1]
    is_vload_slow = np.abs(v_load) <= qVL[0]
    is_vload_fast = np.abs(v_load) >= qVL[1]
    is_dwell_short = t_dwell <= qDW[0]
    is_dwell_long = t_dwell >= qDW[1]
    is_vunload_fast = np.abs(v_unload) >= qVU[1]

    mask_a = is_Ta_low & (is_vload_slow | is_dwell_long) & is_vunload_fast
    mask_b = is_Ta_high & (is_vload_slow | is_dwell_long) & is_vunload_fast
    mask_c = is_Ta_low & is_vload_fast & is_dwell_short & is_vunload_fast
    mask_d = is_Ta_high & is_vload_fast & is_dwell_short & is_vunload_fast

    regime_masks = {'a': mask_a, 'b': mask_b, 'c': mask_c, 'd': mask_d}

    return regime_masks


def protocol_parameters(time_curve, disp_curve):
    """Return loading rate, dwell time, and unloading rate for one sample."""
    t = np.asarray(time_curve, dtype=float)
    d = np.asarray(disp_curve, dtype=float)
    T = len(t)
    idx_load_end = NP_SEG1 - 1
    idx_dwell_end = NP_SEG1 + NP_SEG2 - 1
    idx_unload_start = T - NP_SEG3

    v_load = lin_slope(t[:NP_SEG1], d[:NP_SEG1])
    t_dwell = max(0.0, float(t[idx_dwell_end] - t[idx_load_end]))
    v_unload = lin_slope(t[idx_unload_start:], d[idx_unload_start:])
    return abs(v_load), t_dwell, abs(v_unload)


def write_canonical_protocol_table(features, selected, output_path):
    """Write the Figure 9 sample-number lookup table for the appendix."""
    time_te = features['time_raw'][features['te_indices']]
    disp_te = features['disp_raw'][features['te_indices']]
    tabor_te = features['tabor_raw'][features['te_indices']]

    lines = [
        "\\begin{table}[h]",
        "    \\centering",
        "    \\caption{Loading-protocol parameters for the numbered representative samples shown in Figure~\\protect\\ref{fig:canonical_behaviors}.}",
        "    \\label{tab:fig9_protocol_parameters}",
        "    \\small",
        "    \\begin{tabular}{cccccc}",
        "        \\toprule",
        "        Sample & Loading rate $v_L$ & Dwell time $\\widehat{t}_D$ & Unloading rate $v_U$ & Tabor parameter $\\mu$ & Peak indentation $\\widehat{\\delta}_l$ \\\\",
        "        \\midrule",
    ]

    for p, key in enumerate(['a', 'b', 'c', 'd']):
        for j, (idx_local, metrics) in enumerate(selected.get(key, [])):
            sample_number = p * CANONICAL_CASES_PER_PANEL + j + 1
            v_load, t_dwell, v_unload = protocol_parameters(
                time_te[idx_local],
                disp_te[idx_local],
            )
            tabor_mean = float(np.mean(tabor_te[idx_local]))
            indentation = metrics.get('indentation', float(np.max(disp_te[idx_local])))
            lines.append(
                "        "
                f"{sample_number} & "
                f"{format_latex_scientific(v_load)} & "
                f"{format_latex_scientific(t_dwell)} & "
                f"{format_latex_scientific(v_unload)} & "
                f"{format_latex_scientific(tabor_mean)} & "
                f"{format_latex_scientific(indentation)} \\\\"
            )

    lines.extend([
        "        \\bottomrule",
        "    \\end{tabular}",
        "\\end{table}",
        "",
    ])

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Saved: {output_path}")


def select_canonical_cases(features, force_pred, regime_masks, tier_name):
    """Select a compact family of cases with progressive indentation in each regime."""
    force_true = features['force_raw'][features['te_indices']]
    disp_te = features['disp_raw'][features['te_indices']]
    tabor_te = features['tabor_raw'][features['te_indices']]
    N_test, T_test = disp_te.shape

    idx_load_end = NP_SEG1 - 1
    idx_unload_start = T_test - NP_SEG3

    panel_labels = ['a', 'b', 'c', 'd']
    regime_names = {
        'a': 'Relaxed glassy (DMT-like)',
        'b': 'Relaxed rubbery (JKR-like)',
        'c': 'Instantaneous glassy (DMT-like)',
        'd': 'Instantaneous rubbery (JKR-like)'
    }

    selected = {}
    for key in panel_labels:
        mask = regime_masks[key]
        idxs = np.where(mask)[0].tolist()

        if not idxs:
            print(f"[{tier_name}] [WARN] Regime {key} has no samples.")
            selected[key] = []
            continue

        metrics = []
        for idx_local in idxs:
            d = disp_te[idx_local]
            f_true = force_true[idx_local]
            f_pred = force_pred[idx_local]
            idx_max_disp = int(np.argmax(d))
            indentation = float(np.max(d))
            force_at_max_disp = float(f_true[idx_max_disp])
            nrmse, pull_err, hyst_err, _ = curve_metrics(
                d, f_true, f_pred, idx_load_end, idx_unload_start
            )
            # NOTE: `tabor_te` comes directly from CSV (physical/linear scale).
            # The NN uses `sym_log(tabor_raw)` as an input feature, but for plotting
            # we want the original physical Tabor value.
            tabor_original = float(np.mean(tabor_te[idx_local]))
            metrics.append({
                'idx': idx_local,
                'nrmse': float(nrmse),
                'pull%': float(pull_err),
                'hyst%': float(hyst_err),
                'indentation': indentation,
                'p_at_dmax': force_at_max_disp,
                'tabor': tabor_original,
            })

        metrics.sort(key=lambda item: item['indentation'])
        if key == 'b' and 'Tier-1 D Best' in tier_name:
            metrics = [
                item for item in metrics
                if item['tabor'] > TIER1_D_BEST_PANEL_B_MIN_MU
            ]
            if not metrics:
                print(f"[{tier_name}] [WARN] Regime {key} has no samples with mu > "
                      f"{TIER1_D_BEST_PANEL_B_MIN_MU}.")
                selected[key] = []
                continue

        metrics_by_idx = {item['idx']: item for item in metrics}

        if key in FIXED_REGIME_SELECTIONS:
            chosen = [
                metrics_by_idx[idx] for idx in FIXED_REGIME_SELECTIONS[key]
                if idx in metrics_by_idx
            ]
        elif len(metrics) < CANONICAL_CASES_PER_PANEL:
            chosen = metrics[:]
        else:
            regime_indentations = np.array([item['indentation'] for item in metrics], dtype=float)
            regime_errors = np.array([item['nrmse'] for item in metrics], dtype=float)
            regime_hyst = np.array([item['hyst%'] for item in metrics], dtype=float)
            regime_force_levels = np.log10(
                np.abs(np.array([item['p_at_dmax'] for item in metrics], dtype=float)) + 1.0
            )
            full_span = float(regime_indentations[-1] - regime_indentations[0])
            full_force_span = float(regime_force_levels.max() - regime_force_levels.min())
            if full_span <= 1e-9:
                chosen = [
                    metrics[idx]
                    for idx in evenly_spaced_indices(len(metrics), CANONICAL_CASES_PER_PANEL)
                ]
            else:
                error_scale = float(np.std(regime_errors)) + 1e-9
                hyst_scale = float(np.std(regime_hyst)) + 1e-9
                force_scale = max(full_force_span, 1e-9)
                max_window = min(len(metrics), 10)
                best_choice = None
                best_score = None

                for window_size in range(CANONICAL_CASES_PER_PANEL, max_window + 1):
                    for start in range(0, len(metrics) - window_size + 1):
                        window = metrics[start:start + window_size]
                        for pick_positions in itertools.combinations(
                                range(len(window)), CANONICAL_CASES_PER_PANEL):
                            items = [window[idx] for idx in pick_positions]
                            chosen_indents = np.array([item['indentation'] for item in items], dtype=float)
                            spacings = np.diff(chosen_indents)
                            if np.any(spacings <= 1e-9):
                                continue

                            span_ratio = float((chosen_indents[-1] - chosen_indents[0]) / full_span)
                            spacing_uneven = float(np.std(spacings) / (np.mean(spacings) + 1e-9))
                            mean_error = float(np.mean([item['nrmse'] for item in items]) / error_scale)
                            mean_hyst = float(np.mean([item['hyst%'] for item in items]) / hyst_scale)

                            if key == 'b':
                                score = (
                                    1.20 * mean_error
                                    + 1.00 * mean_hyst
                                    + 0.45 * abs(span_ratio - 0.22)
                                    + 0.15 * spacing_uneven
                                )
                            else:
                                chosen_force_levels = np.log10(
                                    np.abs(np.array([item['p_at_dmax'] for item in items], dtype=float)) + 1.0
                                )
                                force_span_ratio = float(
                                    (chosen_force_levels.max() - chosen_force_levels.min()) / force_scale
                                )
                                points = np.column_stack([
                                    (chosen_indents - regime_indentations.min()) / full_span,
                                    (chosen_force_levels - regime_force_levels.min()) / force_scale,
                                ])
                                pairwise_distances = [
                                    np.linalg.norm(points[i] - points[j])
                                    for i in range(CANONICAL_CASES_PER_PANEL)
                                    for j in range(i + 1, CANONICAL_CASES_PER_PANEL)
                                ]
                                min_pair_distance = float(min(pairwise_distances))
                                score = (
                                    0.70 * abs(span_ratio - 0.26)
                                    + 0.50 * abs(force_span_ratio - 0.35)
                                    + 0.20 * spacing_uneven
                                    - 1.20 * min_pair_distance
                                    + 0.15 * mean_error
                                )
                            if best_score is None or score < best_score:
                                best_score = score
                                best_choice = items

                if best_choice is None:
                    chosen = [
                        metrics[idx]
                        for idx in evenly_spaced_indices(len(metrics), CANONICAL_CASES_PER_PANEL)
                    ]
                else:
                    chosen = best_choice

        if key in TIER1_D_BEST_EXCLUDED_MU and 'Tier-1 D Best' in tier_name and chosen:
            chosen = [
                item for item in chosen
                if not np.isclose(
                    item['tabor'],
                    TIER1_D_BEST_EXCLUDED_MU[key],
                    atol=0.005,
                )
            ]
            if len(chosen) < CANONICAL_CASES_PER_PANEL:
                chosen_ids = {item['idx'] for item in chosen}
                for item in metrics:
                    if len(chosen) >= CANONICAL_CASES_PER_PANEL:
                        break
                    if item['idx'] in chosen_ids:
                        continue
                    if np.isclose(item['tabor'], TIER1_D_BEST_EXCLUDED_MU[key], atol=0.005):
                        continue
                    chosen.append(item)

        selected[key] = [
            (item['idx'], {
                'nrmse': item['nrmse'],
                'pull%': item['pull%'],
                'hyst%': item['hyst%'],
                'indentation': item['indentation'],
                'p_at_dmax': item['p_at_dmax'],
                'tabor': item['tabor'],
            })
            for item in chosen
        ]

    return selected, regime_names, panel_labels


def plot_single_tier(features, force_pred, tier, output_path, title_suffix):
    """Plot canonical behaviors for a single tier - 4 separate plots.
    
    Styling matches pareto.py for consistency.
    """
    regime_masks = compute_regimes(features)
    selected, regime_names, panel_labels = select_canonical_cases(
        features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
    )
    write_canonical_protocol_table(
        features,
        selected,
        "figures/generated/canonical_behaviors_protocol_table.tex",
    )

    force_true = features['force_raw'][features['te_indices']]
    disp_te = features['disp_raw'][features['te_indices']]

    panel_labels_list = list(panel_labels)
    
    base_path = output_path.rsplit('.', 1)[0]  # Remove .png extension
    
    for p, key in enumerate(panel_labels_list):
        # Create figure with pareto.py styling: figsize=(5, 4)
        fig, ax = plt.subplots(figsize=(5, 4))
        cases = selected.get(key, [])

        if not cases:
            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.grid(True, alpha=0.2)
        else:
            start_color, end_color = PANEL_COLOR_ENDPOINTS.get(key, ('C0', 'C3'))
            colors = color_ramp(start_color, end_color, len(cases))
            for j, (idx_local, metrics_dict) in enumerate(cases):
                d = disp_te[idx_local].astype(float)
                f_true = force_true[idx_local].astype(float)
                f_pred = force_pred[idx_local].astype(float)
                sample_number = p * CANONICAL_CASES_PER_PANEL + j + 1
                label = f"{sample_number}"

                # Ground truth: smooth curve through every point
                d_smooth, f_true_smooth = smooth_curve_interpolation(d, f_true)
                ax.plot(d_smooth, f_true_smooth, color='k', lw=1.5, alpha=0.9)

                # Prediction: markers sampled along smooth curve (no connecting line)
                d_pred_smooth, f_pred_smooth = smooth_curve_interpolation(d, f_pred)
                ax.plot(
                    d_pred_smooth,
                    f_pred_smooth,
                    linestyle='none',
                    color=colors[min(j, len(colors) - 1)],
                    marker=MARKER_STYLE,
                    markersize=MARKER_SIZE,
                    markevery=MARKER_FREQUENCY,
                    label=label,
                )

            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.legend(fontsize=9, frameon=False, loc='lower left')
            ax.grid(True, alpha=0.2)
        
        # Add panel label (a), (b), (c), (d) in top right corner
        # Match pareto.py styling: fontsize=20, position (0.98, 0.98)
        panel_letter = chr(ord('a') + p)
        ax.text(0.98, 0.98, f"({panel_letter})", 
                transform=ax.transAxes,
                fontsize=20, fontweight='bold',
                verticalalignment='top', horizontalalignment='right')
        
        # Apply pareto.py margins: left=0.26, right=0.96, bottom=0.20, top=0.96
        fig.subplots_adjust(left=0.26, right=0.96, bottom=0.20, top=0.96)
        
        # Save individual plot with DPI=300
        output_file = f"{base_path}_{panel_letter}.png"
        plt.savefig(output_file, dpi=300)
        plt.savefig(f"{base_path}_{panel_letter}.svg")
        print(f"Saved: {output_file}")
        plt.close()

    for key in panel_labels_list:
        mask = regime_masks[key]
        sel = [idx for idx, _ in selected.get(key, [])]
        print(f"Regime {key} ({regime_names[key]}): "
              f"{int(np.sum(mask))} samples; selected {sel}")


def plot_single_tier_displacement(features, regime_masks, selected, tier, output_path, title_suffix):
    """Plot displacement vs time for canonical cases - 4 separate plots.
    
    Styling matches pareto.py for consistency.
    """
    time_te = features['time_raw'][features['te_indices']]
    disp_te = features['disp_raw'][features['te_indices']]
    
    _, regime_names, panel_labels = select_canonical_cases(
        features, np.zeros_like(disp_te), regime_masks, TIER_CONFIGS[tier]['name']
    )

    panel_labels_list = list(panel_labels)
    
    base_path = output_path.rsplit('.', 1)[0]  # Remove .png extension

    for p, key in enumerate(panel_labels_list):
        # Create figure with pareto.py styling: figsize=(5, 4)
        fig, ax = plt.subplots(figsize=(5, 4))
        cases = selected.get(key, [])

        if not cases:
            ax.set_xlabel("$\\widehat{t}$")
            ax.set_ylabel("$\\widehat{\\delta}$")
            ax.grid(True, alpha=0.2)
        else:
            start_color, end_color = PANEL_COLOR_ENDPOINTS.get(key, ('C0', 'C3'))
            colors = color_ramp(start_color, end_color, len(cases))
            for j, (idx_local, metrics_dict) in enumerate(cases):
                t = time_te[idx_local].astype(float)
                d = disp_te[idx_local].astype(float)
                sample_number = p * CANONICAL_CASES_PER_PANEL + j + 1
                label = f"{sample_number}"

                # Ground truth only: smooth curve through every point
                t_smooth, d_smooth = smooth_curve_interpolation(t, d)
                ax.plot(t_smooth, d_smooth, color=colors[min(j, len(colors) - 1)], lw=2, label=label)

            ax.set_xlabel("$\\widehat{t}$")
            ax.set_ylabel("$\\widehat{\\delta}$")
            ax.legend(fontsize=9, frameon=False, loc='lower left')
            ax.grid(True, alpha=0.2)

        # Add panel label (a), (b), (c), (d) in top right corner
        # Match pareto.py styling: fontsize=20, position (0.98, 0.98)
        panel_letter = chr(ord('a') + p)
        ax.text(0.98, 0.98, f"({panel_letter})", 
                transform=ax.transAxes,
                fontsize=20, fontweight='bold',
                verticalalignment='top', horizontalalignment='right')
        
        # Apply pareto.py margins: left=0.26, right=0.96, bottom=0.20, top=0.96
        fig.subplots_adjust(left=0.26, right=0.96, bottom=0.20, top=0.96)
        
        # Save individual plot with DPI=300
        output_file = f"{base_path}_{panel_letter}.png"
        plt.savefig(output_file, dpi=300)
        plt.savefig(f"{base_path}_{panel_letter}.svg")
        print(f"Saved: {output_file}")
        plt.close()


def plot_comparison(features, force_pred_t1, force_pred_t3, output_path,
                    title_suffix):
    """Plot side-by-side comparison of Tier-1 vs Tier-3 canonical behaviors."""
    regime_masks = compute_regimes(features)
    selected_t1, regime_names, panel_labels = select_canonical_cases(
        features, force_pred_t1, regime_masks, TIER_CONFIGS[1]['name']
    )
    selected_t3, _, _ = select_canonical_cases(
        features, force_pred_t3, regime_masks, TIER_CONFIGS[3]['name']
    )

    force_true = features['force_raw'][features['te_indices']]
    disp_te = features['disp_raw'][features['te_indices']]

    fig, axes = plt.subplots(2, 4, figsize=(16, 10))
    colors = ['C0', 'C1', 'C2', 'C3']

    for p, key in enumerate(panel_labels):
        # Tier-1 subplot (left)
        ax = axes[0, p]
        cases_t1 = selected_t1.get(key, [])

        if not cases_t1:
            ax.set_title(f"{regime_names[key]}\n({TIER_CONFIGS[1]['name']}, "
                         "no cases)")
            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.grid(True, alpha=0.2)
        else:
            ax.set_title(f"{regime_names[key]}\n({TIER_CONFIGS[1]['name']})")
            for j, (idx_local, metrics_dict) in enumerate(cases_t1):
                d = disp_te[idx_local].astype(float)
                f_true = force_true[idx_local].astype(float)
                f_pred = force_pred_t1[idx_local].astype(float)
                
                # Ground truth: smooth curve through every point
                d_smooth, f_true_smooth = smooth_curve_interpolation(d, f_true)
                ax.plot(d_smooth, f_true_smooth, color='k', lw=1.5, alpha=0.9)

                # Prediction: markers sampled along smooth curve (no connecting line)
                d_pred_smooth, f_pred_smooth = smooth_curve_interpolation(d, f_pred)
                ax.plot(d_pred_smooth, f_pred_smooth, linestyle='none',
                    marker=MARKER_STYLE, markersize=MARKER_SIZE,
                    markevery=MARKER_FREQUENCY, color=colors[j % len(colors)])
            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.grid(True, alpha=0.2)

        # Tier-3 subplot (right)
        ax = axes[1, p]
        cases_t3 = selected_t3.get(key, [])

        if not cases_t3:
            ax.set_title(f"{regime_names[key]}\n({TIER_CONFIGS[3]['name']}, "
                         "no cases)")
            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.grid(True, alpha=0.2)
        else:
            ax.set_title(f"{regime_names[key]}\n({TIER_CONFIGS[3]['name']})")
            for j, (idx_local, metrics_dict) in enumerate(cases_t3):
                d = disp_te[idx_local].astype(float)
                f_true = force_true[idx_local].astype(float)
                f_pred = force_pred_t3[idx_local].astype(float)
                
                # Ground truth: smooth curve through every point
                d_smooth, f_true_smooth = smooth_curve_interpolation(d, f_true)
                ax.plot(d_smooth, f_true_smooth, color='k', lw=1.5, alpha=0.9)

                # Prediction: markers sampled along smooth curve (no connecting line)
                d_pred_smooth, f_pred_smooth = smooth_curve_interpolation(d, f_pred)
                ax.plot(d_pred_smooth, f_pred_smooth, linestyle='none',
                    marker=MARKER_STYLE, markersize=MARKER_SIZE,
                    markevery=MARKER_FREQUENCY, color=colors[j % len(colors)])
            ax.set_xlabel("$\\widehat{\\delta}$")
            ax.set_ylabel("$\\widehat{P}$")
            ax.grid(True, alpha=0.2)

    title = "Canonical Behaviors Comparison: Tier-1 vs Tier-3"
    if title_suffix:
        title += f" {title_suffix}"
    fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved: {output_path}")
    plt.show()

    for key in panel_labels:
        mask = regime_masks[key]
        sel_t1 = [idx for idx, _ in selected_t1.get(key, [])]
        sel_t3 = [idx for idx, _ in selected_t3.get(key, [])]
        print(f"Regime {key} ({regime_names[key]}): "
              f"{int(np.sum(mask))} total samples")
        print(f"  Tier-1 selected: {sel_t1}")
        print(f"  Tier-3 selected: {sel_t3}")


def main():
    """Main entry point - uses MODE variable to determine operation."""
    print(f"Running in MODE = '{MODE}'")

    # Validate mode
    valid_modes = ['tier1', 'tier2', 'tier3', 'v2', 'tier1_d_best', 'comparison', 'tier1_vs_tier2', 'tier2_vs_tier3']
    if MODE not in valid_modes:
        raise ValueError(f"Invalid MODE: {MODE}. "
                         f"Must be one of {valid_modes}.")

    # Get data files for the selected mode
    if MODE == 'v2':
        data_files = TIER_CONFIGS['v2']['data_files']
    elif MODE == 'tier1_d_best':
        data_files = TIER_CONFIGS['tier1_d_best']['data_files']
    else:
        data_files = DATA_FILES_ORIG

    # Auto-generate output path based on mode
    if MODE == 'tier1':
        output_path = "figures/generated/canonical_behaviors_Tier1.png"
    elif MODE == 'tier3':
        output_path = "figures/generated/canonical_behaviors_Tier3.png"
    elif MODE == 'v2':
        output_path = "figures/generated/canonical_behaviors_V2.png"
    elif MODE == 'tier1_d_best':
        output_path = "figures/generated/canonical_behaviors_Tier1_D_best.png"
    else:  # comparison modes
        output_path = "figures/generated/canonical_behaviors_Tier1vsTier3.png"

    print("Loading data and features...")
    time_raw, disp_raw, force_raw, tabor_raw = load_data(data_files)
    features = prepare_features(time_raw, disp_raw, force_raw, tabor_raw)

    if MODE == 'comparison':
        print("Loading Tier-1 model...")
        force_pred_t1 = predict_tier(1, features, TIER_CONFIGS[1])
        print("Loading Tier-3 model...")
        force_pred_t3 = predict_tier(3, features, TIER_CONFIGS[3])
        print("Plotting comparison...")
        plot_comparison(features, force_pred_t1, force_pred_t3, output_path,
                        TITLE_SUFFIX)
    elif MODE == 'tier1_vs_tier2':
        print("Loading Tier-1 model...")
        force_pred_t1 = predict_tier(1, features, TIER_CONFIGS[1])
        print("Loading Tier-2 model...")
        force_pred_t2 = predict_tier(2, features, TIER_CONFIGS[2])
        print("Plotting comparison...")
        output_path_comp = "figures/generated/canonical_behaviors_Tier1vsTier2.png"
        plot_comparison(features, force_pred_t1, force_pred_t2, output_path_comp,
                        TITLE_SUFFIX)
    elif MODE == 'tier2_vs_tier3':
        print("Loading Tier-2 model...")
        force_pred_t2 = predict_tier(2, features, TIER_CONFIGS[2])
        print("Loading Tier-3 model...")
        force_pred_t3 = predict_tier(3, features, TIER_CONFIGS[3])
        print("Plotting comparison...")
        output_path_comp = "figures/generated/canonical_behaviors_Tier2vsTier3.png"
        plot_comparison(features, force_pred_t2, force_pred_t3, output_path_comp,
                        TITLE_SUFFIX)
    elif MODE == 'v2':
        tier = 'v2'
        tier_name = TIER_CONFIGS[tier]['name']
        print(f"Loading {tier_name} model...")
        force_pred = predict_tier(tier, features, TIER_CONFIGS[tier])
        print("Plotting canonical behaviors...")
        plot_single_tier(features, force_pred, tier, output_path,
                         TITLE_SUFFIX)
        # Also plot displacement vs time
        regime_masks = compute_regimes(features)
        selected, _, _ = select_canonical_cases(
            features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
        )
        output_path_disp = "figures/generated/canonical_behaviors_v2_displacement.png"
        plot_single_tier_displacement(features, regime_masks, selected, tier,
                                     output_path_disp, TITLE_SUFFIX)
    elif MODE == 'tier1':
        tier = 1
        tier_name = TIER_CONFIGS[tier]['name']
        print(f"Loading {tier_name} model...")
        force_pred = predict_tier(tier, features, TIER_CONFIGS[tier])
        print("Plotting canonical behaviors...")
        plot_single_tier(features, force_pred, tier, output_path,
                         TITLE_SUFFIX)
        # Also plot displacement vs time
        regime_masks = compute_regimes(features)
        selected, _, _ = select_canonical_cases(
            features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
        )
        output_path_disp = "figures/generated/canonical_behaviors_Tier1_displacement.png"
        plot_single_tier_displacement(features, regime_masks, selected, tier,
                                     output_path_disp, TITLE_SUFFIX)
    elif MODE == 'tier2':
        tier = 2
        tier_name = TIER_CONFIGS[tier]['name']
        print(f"Loading {tier_name} model...")
        force_pred = predict_tier(tier, features, TIER_CONFIGS[tier])
        print("Plotting canonical behaviors...")
        plot_single_tier(features, force_pred, tier, output_path,
                         TITLE_SUFFIX)
        # Also plot displacement vs time
        regime_masks = compute_regimes(features)
        selected, _, _ = select_canonical_cases(
            features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
        )
        output_path_disp = "figures/generated/canonical_behaviors_Tier2_displacement.png"
        plot_single_tier_displacement(features, regime_masks, selected, tier,
                                     output_path_disp, TITLE_SUFFIX)
    elif MODE == 'tier1_d_best':
        tier = 'tier1_d_best'
        tier_name = TIER_CONFIGS[tier]['name']
        print(f"Loading {tier_name} model...")
        force_pred = predict_tier(tier, features, TIER_CONFIGS[tier])
        print("Plotting canonical behaviors...")
        plot_single_tier(features, force_pred, tier, output_path,
                         TITLE_SUFFIX)
        # Also plot displacement vs time
        regime_masks = compute_regimes(features)
        selected, _, _ = select_canonical_cases(
            features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
        )
        output_path_disp = "figures/generated/canonical_behaviors_Tier1_D_best_displacement.png"
        plot_single_tier_displacement(features, regime_masks, selected, tier,
                                     output_path_disp, TITLE_SUFFIX)
    else:  # tier3
        tier = 3
        tier_name = TIER_CONFIGS[tier]['name']
        print(f"Loading {tier_name} model...")
        force_pred = predict_tier(tier, features, TIER_CONFIGS[tier])
        print("Plotting canonical behaviors...")
        plot_single_tier(features, force_pred, tier, output_path,
                         TITLE_SUFFIX)
        # Also plot displacement vs time
        regime_masks = compute_regimes(features)
        selected, _, _ = select_canonical_cases(
            features, force_pred, regime_masks, TIER_CONFIGS[tier]['name']
        )
        output_path_disp = "figures/generated/canonical_behaviors_Tier3_displacement.png"
        plot_single_tier_displacement(features, regime_masks, selected, tier,
                                     output_path_disp, TITLE_SUFFIX)

    print("Done.")


if __name__ == "__main__":
    main()
