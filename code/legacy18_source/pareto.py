import numpy as np
from utilities_unsteady import sym_log
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error
import pandas as pd
from ssp.numpy import ssp as ssp_np
import json


def _set_log_major_ticks_only(ax):
    """Log axes with labels only at decades (10^n)."""
    major = LogLocator(base=10.0, subs=(1.0,))
    minor = LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1)
    fmt_major = LogFormatterMathtext(base=10.0)

    ax.xaxis.set_major_locator(major)
    ax.yaxis.set_major_locator(major)
    ax.xaxis.set_major_formatter(fmt_major)
    ax.yaxis.set_major_formatter(fmt_major)

    ax.xaxis.set_minor_locator(minor)
    ax.yaxis.set_minor_locator(minor)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def _set_log_limits_to_decades(ax, x_vals, y_vals):
    """Set x/y limits to the nearest decade bounds [10^floor, 10^ceil].

    Only uses finite, strictly-positive values (required for log scale).
    """
    x = np.asarray(x_vals, dtype=float)
    y = np.asarray(y_vals, dtype=float)

    x = x[np.isfinite(x) & (x > 0)]
    y = y[np.isfinite(y) & (y > 0)]

    if x.size >= 1:
        x_min = 10 ** np.floor(np.log10(x.min()))
        x_max = 10 ** np.ceil(np.log10(x.max()))
        if np.isfinite(x_min) and np.isfinite(x_max) and x_min > 0 and x_max > x_min:
            ax.set_xlim(x_min, x_max)

    if y.size >= 1:
        y_min = 10 ** np.floor(np.log10(y.min()))
        y_max = 10 ** np.ceil(np.log10(y.max()))
        if np.isfinite(y_min) and np.isfinite(y_max) and y_min > 0 and y_max > y_min:
            ax.set_ylim(y_min, y_max)


def _apply_common_figure_margins(ax):
    """Use fixed margins so saved figures have consistent boxes.

    Avoids plot-to-plot variation introduced by tight_layout/bbox_inches='tight'
    (which can change the effective image bounding box depending on label lengths).
    """
    fig = ax.figure
    # Chosen to accommodate the longest y-label (RelAbs t_po) without clipping.
    # Keep a slightly larger right margin so the rightmost log tick label (e.g. 10^0)
    # isn't clipped when saving.
    fig.subplots_adjust(left=0.26, right=0.96, bottom=0.20, top=0.96)

# --------------------------------------------------------------------------------------
# Helper functions
# --------------------------------------------------------------------------------------
def inverse_sym_log(y, base=10):
    """Inverse of symmetric log transform"""
    return np.sign(y) * (np.power(base, np.abs(y)) - 1)


def _dtw_distance_and_path_length(s1, s2):
    """
    Dynamic Time Warping cumulative squared error and optimal path length.
    Returns (total_cost, path_len).
    """
    n, m = len(s1), len(s2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = (s1[i - 1] - s2[j - 1]) ** 2
            dtw[i, j] = cost + min(
                dtw[i - 1, j],
                dtw[i, j - 1],
                dtw[i - 1, j - 1],
            )

    # backtrack to compute path length
    i, j = n, m
    path_len = 0
    while i > 0 or j > 0:
        path_len += 1
        # choices: up (i-1,j), left (i,j-1), diag (i-1,j-1)
        candidates = []
        if i > 0 and j > 0:
            candidates.append((dtw[i - 1, j - 1], i - 1, j - 1))
        if i > 0:
            candidates.append((dtw[i - 1, j], i - 1, j))
        if j > 0:
            candidates.append((dtw[i, j - 1], i, j - 1))
        # take argmin
        _, i, j = min(candidates, key=lambda x: x[0])

    return dtw[n, m], path_len


def dtw_rmse(s1, s2):
    """
    DTW-RMSE defined as sqrt(total aligned squared error / warping path length).
    """
    total_cost, path_len = _dtw_distance_and_path_length(s1, s2)
    path_len = max(path_len, 1)
    return float(np.sqrt(total_cost / path_len))


def _compute_work_to_peak(force, disp):
    """
    Compute work to pull-off peak on physical force-displacement.
    Integrates from last zero-crossing into the peak's sign up to the peak.
    """
    if len(force) != len(disp):
        return np.nan
    if np.any(np.isnan(force)) or np.any(np.isnan(disp)):
        return np.nan

    # Find pull-off index as peak by magnitude
    pull_off_index = np.argmax(np.abs(force))
    peak_value = force[pull_off_index]
    peak_sign = np.sign(peak_value)

    if peak_sign == 0:
        return 0.0  # No work if peak is zero

    # Find last zero-crossing before peak
    start_index = 0
    for j in range(pull_off_index - 1, -1, -1):
        if peak_sign > 0:
            # Crossing from <=0 to >0
            if force[j] <= 0 and force[j+1] > 0:
                start_index = j
                break
        else:  # peak_sign < 0
            # Crossing from >=0 to <0
            if force[j] >= 0 and force[j+1] < 0:
                start_index = j
                break

    # Integrate from start_index to pull_off_index
    if start_index < pull_off_index:
        work = np.trapz(force[start_index:pull_off_index+1], disp[start_index:pull_off_index+1])
    else:
        work = 0.0  # No integration if no range

    return work

# --------------------------------------------------------------------------------------
# Data loading (Config D: time, displacement, velocity, edge)
# --------------------------------------------------------------------------------------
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

# Identify outliers (collect + deduplicate)
outlier_indices = []
outlier_indices += [i for i in range(time_data.shape[0]) if np.any(time_data[i] > 300)]
outlier_indices += [i for i in range(displacement_data.shape[0]) if np.any(displacement_data[i] > 200)]
outlier_indices = sorted(set(outlier_indices))

# Remove outliers from all datasets
if outlier_indices:
    time_data = np.delete(time_data, outlier_indices, axis=0)
    displacement_data = np.delete(displacement_data, outlier_indices, axis=0)
    force_data = np.delete(force_data, outlier_indices, axis=0)
    tabor_param_data = np.delete(tabor_param_data, outlier_indices, axis=0)
print(f"Removed {len(outlier_indices)} outlier sample(s).")

# Keep original time and force for pull-off calculations
original_time = time_data.copy()
original_force = force_data.copy()

# --------------------------------------------------------------------------------------
# Feature engineering for Config D: velocity and edge detection
# --------------------------------------------------------------------------------------
def causal_va(time_lin, x_lin, alpha=0.3):
    """Compute causal velocity and acceleration from displacement."""
    N, T = x_lin.shape
    v = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a = np.zeros_like(x_lin, dtype=np.float32)
    
    for i in range(N):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])
        
        # Velocity
        vi = np.zeros(T, np.float32)
        if T > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        v[i] = vi
        
        # EMA-smoothed velocity
        vi_e = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e
        
        # Acceleration from smoothed velocity
        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        if T > 1:
            ai[1:] = dv / dt
            ai[0] = ai[1]
        a[i] = ai
    
    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    """Detect velocity edges (rapid changes) using statistical thresholding."""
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


# Compute velocity and edge features
print("Computing velocity and edge features for Config D...")
v_raw, v_ema, a_smooth = causal_va(time_data, displacement_data, alpha=0.3)
edge_feature = edge_from_v(v_raw, k=1.0)

# --------------------------------------------------------------------------------------
# Preprocess: symmetric log scaling (preserving sign)
# --------------------------------------------------------------------------------------
time_data_scl = sym_log(sym_log(time_data))
displacement_data_scl = sym_log(displacement_data)
force_data_scl = sym_log(force_data)
tabor_param_data_scl = sym_log(tabor_param_data)

# ----------------------------------------------------------------------------------
# Build inputs: sequence (Config D: time, disp, velocity, edge) vs static tabor
# ----------------------------------------------------------------------------------
# Sequence input: time, displacement, velocity, edge -> (N, T, 4)
X_seq = np.stack((time_data_scl, displacement_data_scl, v_raw, edge_feature), axis=-1)
# Static Tabor per sample: if already constant over time, mean==value -> (N,1)
X_tabor = tabor_param_data_scl.mean(axis=1, keepdims=True)

# Output is force sequence (N, T, 1)
Y = force_data_scl

# ----------------------------------------------------------------------------------
# Train/Val/Test split (same as original)
# ----------------------------------------------------------------------------------
X_seq_train, X_seq_tmp, X_tab_train, X_tab_tmp, y_train, y_tmp, \
time_train, time_tmp, disp_train_scl, disp_tmp_scl = train_test_split(
    X_seq, X_tabor, Y, time_data, displacement_data_scl,
    test_size=0.20, random_state=42
)

X_seq_val, X_seq_test, X_tab_val, X_tab_test, y_val, y_test, \
time_val, time_test, disp_val_scl, disp_test_scl = train_test_split(
    X_seq_tmp, X_tab_tmp, y_tmp, time_tmp, disp_tmp_scl,
    test_size=0.50, random_state=42
)

# ----------------------------------------------------------------------------------
# Load scalers
# ----------------------------------------------------------------------------------
scaler_Xseq = joblib.load("scaler_Xseq.pkl")
scaler_Xtab = joblib.load("scaler_Xtab.pkl")
scaler_y = joblib.load("scaler_y.pkl")

# Scale test data
n_te, nt, nf = X_seq_test.shape
X_seq_test_2d = X_seq_test.reshape(-1, nf)
X_test_scaled = scaler_Xseq.transform(X_seq_test_2d).reshape(n_te, nt, nf)
X_tab_test_s = scaler_Xtab.transform(X_tab_test)

y_test_2d = y_test.reshape(-1, 1)
y_test_scaled = scaler_y.transform(y_test_2d).reshape(y_test.shape)

# ----------------------------------------------------------------------------------
# Evaluate all 18 models or load from CSV
# ----------------------------------------------------------------------------------
csv_path = "Figures/model_evaluation_results_Tier1D.csv"
if os.path.exists(csv_path):
    print(f"Loading results from {csv_path}")
    df = pd.read_csv(csv_path)
    results = df.to_dict('records')
else:
    fusion_modes = ['concat', 'film', 'gated']
    model_numbers = list(range(6))  # 0 to 5

    results = []

    for fusion in fusion_modes:
        for model_number in model_numbers:
            model_name = f"SavedModels/LSTM_unsteady_model{model_number}_tabor_{fusion}.h5"
            if not os.path.exists(model_name):
                print(f"Model {model_name} not found, skipping.")
                continue
            try:
                model = load_model(model_name)
                print(f"Loaded model: {model_name}")
            except Exception as e:
                print(f"Failed to load {model_name}: {e}")
                continue

            # Predict
            Y_pred_scaled = model.predict([X_test_scaled, X_tab_test_s], verbose=0)
            Y_pred_2d = Y_pred_scaled.reshape(-1, 1)
            Y_pred = scaler_y.inverse_transform(Y_pred_2d).reshape(Y_pred_scaled.shape)

            # Compute MSE and MAE on sym_log scale
            mse = mean_squared_error(y_test.flatten(), Y_pred.flatten())
            mae = mean_absolute_error(y_test.flatten(), Y_pred.flatten())

            # Convert truth & preds to PHYSICAL force (unscaled) for pull-off metrics, dF/dt, and work
            y_test_phys  = inverse_sym_log(y_test)                      # (N, T)
            Y_pred_phys  = inverse_sym_log(Y_pred.squeeze(-1))          # (N, T)

            # ---- Pull-off metrics in physical units (RelAbs) ----
            p_relabs_list = []
            t_relabs_dur_list = []
            idx_us_po = y_test_phys.shape[1] - 50  # first index of unloading segment
            for i in range(len(y_test_phys)):
                i_true = idx_us_po + int(np.argmax(y_test_phys[i][idx_us_po:]))
                i_pred = idx_us_po + int(np.argmax(Y_pred_phys[i][idx_us_po:]))
                p_true = y_test_phys[i][i_true]
                p_pred = Y_pred_phys[i][i_pred]
                t_true = time_test[i][i_true]
                t_pred = time_test[i][i_pred]
                t_max = time_test[i][-1]
                p_relabs_i = abs(p_pred - p_true) / max(abs(p_true), 1e-9)
                t_relabs_i = abs(t_pred - t_true) / max(t_max, 1e-12)
                p_relabs_list.append(p_relabs_i)
                t_relabs_dur_list.append(t_relabs_i)
            p_relabs_mean = float(np.mean(p_relabs_list))
            t_relabs_dur_mean = float(np.mean(t_relabs_dur_list))

            # ---- dF/dt MAE (physical) ----
            df_dt_errors = []
            for i in range(len(y_test_phys)):
                t = time_test[i]
                f_true = y_test_phys[i]
                f_pred = Y_pred_phys[i]
                df_dt_true = np.gradient(f_true, t)
                df_dt_pred = np.gradient(f_pred, t)
                mask = np.isfinite(df_dt_true) & np.isfinite(df_dt_pred)
                if np.any(mask):
                    df_dt_errors.append(np.mean(np.abs(df_dt_true[mask] - df_dt_pred[mask])))
                else:
                    df_dt_errors.append(np.mean(np.abs(f_true - f_pred)))  # rare fallback
            df_dt_mae = float(np.nanmean(df_dt_errors))

            # ---- Work to pull-off MAE (physical disp + force) ----
            work_errors = []
            for i in range(len(y_test_phys)):
                disp_phys = inverse_sym_log(disp_test_scl[i])           # physical displacement
                work_true = _compute_work_to_peak(y_test_phys[i], disp_phys)
                work_pred = _compute_work_to_peak(Y_pred_phys[i], disp_phys)
                work_errors.append(np.nan if (np.isnan(work_true) or np.isnan(work_pred))
                                   else abs(work_true - work_pred))
            work_mae = float(np.nanmean(work_errors))



            # Compute SSP on physical (unscaled) force signals
            y_test_physical = inverse_sym_log(y_test)
            Y_pred_physical = inverse_sym_log(Y_pred).squeeze(axis=-1)
            ssp_avg = np.mean(ssp_np(y_test_physical, Y_pred_physical, batched=True))

            # Compute DTW-RMSE
            dtw_rmse_list = [dtw_rmse(y_test[i].flatten(), Y_pred[i].flatten()) for i in range(len(y_test))]
            dtw_rmse_avg = np.mean(dtw_rmse_list)

            results.append({
                'model_number': model_number,
                'fusion': fusion,
                'mse': mse,
                'mae': mae,
                'p_relabs_mean': p_relabs_mean,
                't_relabs_dur_mean': t_relabs_dur_mean,
                'df_dt_mae': df_dt_mae,
                'work_mae': work_mae,
                'ssp': ssp_avg,
                'dtw_rmse': dtw_rmse_avg
            })

# ----------------------------------------------------------------------------------
# Plot MSE vs MAE
# ----------------------------------------------------------------------------------
if results:
    df = pd.DataFrame(results)
    df.to_csv("Figures/model_evaluation_results_Tier1D.csv", index=False)
    print("Results saved to Figures/model_evaluation_results.csv")

    fusion_styles = {
        'concat': {'marker': '^'},
        'film': {'marker': '*'},
        'gated': {'marker': 'D'}
    }

    model_colors = {
        0: '#1f77b4',  # blue
        1: '#ff7f0e',  # orange
        2: '#2ca02c',  # green
        3: '#d62728',  # red
        4: '#9467bd',  # purple
        5: '#8c564b'   # brown
    }

    plt.figure(figsize=(5, 4))
    for res in results:
        style = fusion_styles[res['fusion']]
        plt.scatter(res['mse'], res['mae'], marker=style['marker'], color=model_colors[res['model_number']], label=f"M{res['model_number']+1} ({res['fusion']})", s=50)
    for res in results:
        plt.text(res['mse'], res['mae'], f"M{res['model_number']+1}", fontsize=8, ha='left', va='bottom')

    plt.xlabel('MSE')
    plt.ylabel('MAE')
    plt.xscale('log')
    plt.yscale('log')
    ax = plt.gca()
    _set_log_major_ticks_only(ax)
    _set_log_limits_to_decades(
        ax,
        [r.get('mse', np.nan) for r in results],
        [r.get('mae', np.nan) for r in results],
    )
    plt.text(0.02, 0.98, '(a)', transform=plt.gca().transAxes, fontsize=20, va='top', ha='left')
    _apply_common_figure_margins(ax)
    plt.savefig("Figures/mse_vs_mae_pareto_Tier1D.png", dpi=300)
    # plt.show()

    # ----------------------------------------------------------------------------------
    # Plot Pull-off Force RelAbs vs Pull-off Time RelAbs
    # ----------------------------------------------------------------------------------
    plt.figure(figsize=(5, 4))
    for res in results:
        style = fusion_styles[res['fusion']]
        plt.scatter(res['p_relabs_mean'], res['t_relabs_dur_mean'], marker=style['marker'], color=model_colors[res['model_number']], label=f"M{res['model_number']+1} ({res['fusion']})", s=50)
    for res in results:
        plt.text(res['p_relabs_mean'], res['t_relabs_dur_mean'], f"M{res['model_number']+1}", fontsize=8, ha='left', va='bottom')

    plt.xlabel('RelAbs $\widehat{P}_{po}$ (MAE)')
    plt.ylabel('RelAbs $\widehat{t}_{po}$ (MAE)')
    plt.xscale('log')
    plt.yscale('log')
    ax = plt.gca()
    _set_log_major_ticks_only(ax)
    _set_log_limits_to_decades(
        ax,
        [r.get('p_relabs_mean', np.nan) for r in results],
        [r.get('t_relabs_dur_mean', np.nan) for r in results],
    )

    plt.text(0.02, 0.98, '(b)', transform=plt.gca().transAxes, fontsize=20, va='top', ha='left')
    _apply_common_figure_margins(ax)
    plt.savefig("Figures/pull_off_mae_pareto_Tier1D.png", dpi=300)
    # plt.show()

    # ----------------------------------------------------------------------------------
    # Plot SSP vs DTW-RMSE
    # ----------------------------------------------------------------------------------
    plt.figure(figsize=(5, 4))
    for res in results:
        style = fusion_styles[res['fusion']]
        plt.scatter(res['ssp'], res['dtw_rmse'], marker=style['marker'], color=model_colors[res['model_number']], label=f"M{res['model_number']+1} ({res['fusion']})", s=50)
    for res in results:
        plt.text(res['ssp'], res['dtw_rmse'], f"M{res['model_number']+1}", fontsize=8, ha='left', va='bottom')

    plt.xlabel('SSP')
    plt.ylabel('DTW-RMSE')
    plt.xscale('log')
    plt.yscale('log')
    ax = plt.gca()
    _set_log_major_ticks_only(ax)
    _set_log_limits_to_decades(
        ax,
        [r.get('ssp', np.nan) for r in results],
        [r.get('dtw_rmse', np.nan) for r in results],
    )
    plt.text(0.02, 0.98, '(c)', transform=plt.gca().transAxes, fontsize=20, va='top', ha='left')
    _apply_common_figure_margins(ax)
    plt.savefig("Figures/ssp_vs_dtw_rmse_pareto_Tier1D.png", dpi=300)
    # plt.show()

    # ----------------------------------------------------------------------------------
    # Plot dF/dt MAE vs Work to Pull-off MAE
    # ----------------------------------------------------------------------------------
    plt.figure(figsize=(5, 4))
    for res in results:
        style = fusion_styles[res['fusion']]
        plt.scatter(res['df_dt_mae'], res['work_mae'], marker=style['marker'], color=model_colors[res['model_number']], label=f"M{res['model_number']+1} ({res['fusion']})", s=50)
    for res in results:
        plt.text(res['df_dt_mae'], res['work_mae'], f"M{res['model_number']+1}", fontsize=8, ha='left', va='bottom')

    plt.xlabel(r'${d\widehat{P}}/{d\widehat{t}}$ (MAE)')
    plt.ylabel(r'$\widehat{w}_{po}$ (MAE)')
    plt.xscale('log')
    plt.yscale('log')
    ax = plt.gca()
    _set_log_major_ticks_only(ax)
    _set_log_limits_to_decades(
        ax,
        [r.get('df_dt_mae', np.nan) for r in results],
        [r.get('work_mae', np.nan) for r in results],
    )
    plt.text(0.02, 0.98, '(d)', transform=plt.gca().transAxes, fontsize=20, va='top', ha='left')
    _apply_common_figure_margins(ax)
    plt.savefig("Figures/df_dt_vs_work_mae_pareto_Tier1D.png", dpi=300)
    # plt.show()

# ----------------------------------------------------------------------------------
# Matplotlib utility for plotting training curves
# ----------------------------------------------------------------------------------

def ema(y, alpha):
    """Exponential moving average smoothing."""
    y = np.asarray(y)
    ema_val = np.zeros_like(y)
    ema_val[0] = y[0]
    for i in range(1, len(y)):
        ema_val[i] = alpha * y[i] + (1 - alpha) * ema_val[i-1]
    return ema_val


def maybe_downsample(x, y, every):
    """Downsample x and y by taking every 'every' points."""
    if every is None or every <= 1:
        return x, y
    indices = np.arange(0, len(x), every)
    return x[indices], y[indices]


def plot_loss_3x6(
    histories,
    smooth_ema_alpha=0.3,
    use_log_y=False,
    figure_size=(16, 4.5),
    downsample_every=None,
    show_training=False,
    dpi=200,
    loss_metric_name="MSE",
):
    """
    Plot validation loss curves for 3 implementations x 6 models.

    Args:
        histories: dict with structure histories[impl][model_name] =
            {"val_loss": [...], ...}
        smooth_ema_alpha: EMA alpha for smoothing display (default 0.3)
        use_log_y: Use log scale for y-axis (default False)
        figure_size: Figure size (default (16, 4.5))
        downsample_every: Downsample factor (default None)
        show_training: Plot training loss if available (default False)
        dpi: DPI for saving (default 200)

    Returns:
        fig, axes
    """
    # Align with saved JSON filenames and keys (M1..M6, Concat/FiLM/Gated)
    impls = ["Concat", "FiLM", "Gated"]
    models = ["M1", "M2", "M3", "M4", "M5", "M6"]
    # Use the same colors as Pareto figures for consistency
    model_colors = {
        0: '#1f77b4',  # blue
        1: '#ff7f0e',  # orange
        2: '#2ca02c',  # green
        3: '#d62728',  # red
        4: '#9467bd',  # purple
        5: '#8c564b',  # brown
    }

    # Determine maximum epoch across all provided histories so we can
    # force x-axis to start at 1 and end at the longest history.
    max_epoch = 1
    for impl in impls:
        if impl not in histories:
            continue
        for model in models:
            if model in histories[impl]:
                val = histories[impl][model].get("val_loss", [])
                if len(val) > 0:
                    max_epoch = max(max_epoch, len(val))

    for idx, impl in enumerate(impls):
        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        # Faded grid: light gray, dashed, thin line and low alpha
        ax.grid(True, color='#bfbfbf', linestyle='--', linewidth=0.6, alpha=0.35)

        plotted_any = False
        all_val_losses = []  # per figure

        for m_idx, model in enumerate(models):
            if impl not in histories or model not in histories[impl]:
                print(f"Warning: Missing {impl} {model}")
                continue

            hist = histories[impl][model]
            val_loss = np.asarray(hist["val_loss"])
            epochs = np.arange(1, len(val_loss) + 1)

            # Compute best_epoch on raw
            best_epoch = hist.get("best_epoch")
            if best_epoch is None:
                best_epoch = np.argmin(val_loss) + 1  # 1-based

            # For display: smooth and downsample
            val_loss_smooth = ema(val_loss, smooth_ema_alpha)
            epochs_disp, val_loss_disp = maybe_downsample(
                epochs, val_loss_smooth, downsample_every
            )

            # Plot validation
            line, = ax.plot(
                epochs_disp, val_loss_disp, color=model_colors[m_idx],
                label=f"{model}", linewidth=2.0, alpha=0.95
            )

            # Add model label at the end of the curve
            ax.text(epochs_disp[-1], val_loss_disp[-1], model,
                    fontsize=12, ha='left', va='center', color='black')

            # Best-epoch markers/lines disabled by default to keep curves clean

            # Plot training if available and requested
            if show_training and "train_loss" in hist:
                train_loss = np.asarray(hist["train_loss"])
                train_loss_smooth = ema(train_loss, smooth_ema_alpha)
                epochs_train_disp, train_loss_disp = maybe_downsample(
                    epochs, train_loss_smooth, downsample_every
                )
                ax.plot(
                    epochs_train_disp, train_loss_disp, color=model_colors[m_idx],
                    linestyle=':', linewidth=0.8, alpha=0.7
                )

            all_val_losses.extend(val_loss_disp)
            plotted_any = True

        if not plotted_any:
            ax.text(
                0.5, 0.5, 'No data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, alpha=0.6
            )
            ax.set_xticks([])
            ax.set_yticks([])

        # Labels
        ax.set_xlabel("Epoch", fontsize=20)
        ax.set_ylabel(f"Validation loss ({loss_metric_name})", fontsize=20)

        # If we plotted curves here, set sensible integer x-ticks so epoch
        # numbers are visible (avoid default auto ticks which can be hidden).
        if plotted_any:
            # choose up to 10 ticks evenly spaced from 1..max_epoch
            n_ticks = min(max_epoch, 10)
            if n_ticks > 1:
                tick_positions = np.unique(
                    np.round(np.linspace(1, max_epoch, n_ticks)).astype(int)
                )
            else:
                tick_positions = np.array([1], dtype=int)
            ax.set_xticks(tick_positions)
            ax.set_xticklabels(tick_positions, fontsize=14)
            ax.tick_params(axis='x', labelsize=14)

        # Set y-limits
        if all_val_losses:
            all_vals = np.asarray(all_val_losses)
            if use_log_y:
                # Use only positive values for log-scale limits
                pos = all_vals[all_vals > 0]
                if pos.size == 0:
                    y_lower, y_upper = 1e-12, 1.0
                else:
                    y_min_pos = pos.min()
                    y_max = all_vals.max()
                    # pad roughly half a decade on both sides
                    y_lower = 10 ** (np.floor(np.log10(y_min_pos)) - 0.5)
                    y_upper = 10 ** (np.ceil(np.log10(y_max)) + 0.5)
                ax.set_yscale('log')
                ax.set_ylim(y_lower, y_upper)
            else:
                y_min, y_max = all_vals.min(), all_vals.max()
                if y_max != y_min:
                    margin = 0.05 * (y_max - y_min)
                else:
                    margin = 0.05 * (abs(y_max) + 1e-6)
                ax.set_ylim(y_min - margin, y_max + margin)

        # Legend
        # Removed, using text labels at curve ends instead

        # Panel label
        panel_label = ["(a)", "(b)", "(c)"][idx]
        ax.text(0.02, 0.98, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=20)

        plt.tight_layout()

        # Force x-axis to start at 1 and show the full epoch range
        ax.set_xlim(1, max_epoch)

        # Ensure uniform tick label sizes for x and y
        ax.tick_params(axis='x', labelsize=14)
        ax.tick_params(axis='y', labelsize=14)

        plt.savefig(f'Figures/learning_curves_Tier1D_{impl}.png', dpi=200, bbox_inches='tight')
        # plt.close(fig)
    plt.show()
    # Print table
    print("Best epochs and losses:")
    print(
        f"{'Impl':<8} {'Model':<12} {'Best Epoch':<10} {'Best Val Loss':<12}"
    )
    print("-" * 50)
    for impl in impls:
        for m_idx, model in enumerate(models):
            if impl in histories and model in histories[impl]:
                hist = histories[impl][model]
                val_loss = np.asarray(hist["val_loss"])
                best_epoch = hist.get(
                    "best_epoch", int(np.argmin(val_loss)) + 1
                )
                best_loss = float(val_loss[best_epoch - 1])
                print(
                    f"{impl:<8} {model:<12} {best_epoch:<10} {best_loss:.6f}"
                )

    return None


def load_histories_from_json():
    """Load histories from JSON files saved by main_unsteady_Tabor.py."""
    histories = {}
    impls = ["Concat", "FiLM", "Gated"]
    models = ["M1", "M2", "M3", "M4", "M5", "M6"]
    for impl in impls:
        histories[impl] = {}
        for m_idx, model in enumerate(models):
            filename = (
                f"Figures/training_history_model{m_idx}_{impl.lower()}.json"
            )
            if os.path.exists(filename):
                with open(filename, 'r') as f:
                    hist = json.load(f)
                entry = {"val_loss": hist.get("val_loss", [])}
                if "loss" in hist:
                    entry["train_loss"] = hist["loss"]
                histories[impl][model] = entry
            else:
                print(f"Warning: Missing {filename}")
    return histories


if __name__ == "__main__":
    # Try to load real histories, else use fake
    histories = load_histories_from_json()
    if not any(histories[impl] for impl in histories):
        print("No real histories found, using fake data.")
        np.random.seed(42)
        impls = ["Concat", "FiLM", "Gated"]
        models = ["M1", "M2", "M3", "M4", "M5", "M6"]
        n_epochs = 50
        histories = {}
        for impl in impls:
            histories[impl] = {}
            for model in models:
                val_loss = (
                    np.random.exponential(0.1, n_epochs).cumsum()
                    / np.arange(1, n_epochs + 1)
                    + 0.01
                )
                histories[impl][model] = {"val_loss": val_loss}

    plot_loss_3x6(
        histories,
        smooth_ema_alpha=1.0,
        use_log_y=True,
        downsample_every=None,
        show_training=False,
        loss_metric_name="MSE",
    )



