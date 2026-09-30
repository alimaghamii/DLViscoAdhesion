"""
Plot Table 1 canonical behaviors using Seq2Seq_Final_samples.

This is a safe v2 companion to plot_canonical_behaviors.py. It treats the
12 Table 1 rows as an external evaluation set, loads the headerless CSV slices
from MATLAB/Seq2Seq_Final_samples, predicts force with the Tier-1 D Best model,
and saves four panel images with _v2 names.
"""

from pathlib import Path

import numpy as np
from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel
from model_artifacts import REFERENCE_MODEL_FILES

try:
    from scipy.interpolate import CubicSpline
except Exception:  # pragma: no cover - fallback only for minimal environments
    CubicSpline = None


SEED = 1337
np.random.seed(SEED)

NP_SEG1, NP_SEG2, NP_SEG3 = 50, 20, 50
EXPECTED_SHAPE = (12, NP_SEG1 + NP_SEG2 + NP_SEG3)

# The first post-detachment FMS value for Figure 6 sample (6) retains a small
# interpolation/rounding residual.  The detached BEM force is zero there.
SAMPLE_6_POST_DETACHMENT_FMS = 80  # One-based measurement-step index.

MARKER_STYLE = "o"
MARKER_SIZE = 4
MARKER_FREQUENCY = 1
SMOOTH_POINTS = 120
PREDICTION_COLORS = ("#1F77B4", "#D62728", "#2CA02C")
AXIS_LABEL_FONTSIZE = STYLE["axis_label"]
TICK_LABEL_FONTSIZE = STYLE["tick"]
LEGEND_FONTSIZE = STYLE["legend"]
PANEL_LABEL_FONTSIZE = STYLE["panel_label"]
MU_LABEL_FONTSIZE = STYLE["annotation"]

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

DATA_DIR = REPO_ROOT / "MATLAB" / "Seq2Seq_Final_samples"
DATA_FILES = {
    "time": DATA_DIR / "slice_1.csv",
    "disp": DATA_DIR / "slice_2.csv",
    "force": DATA_DIR / "slice_3.csv",
    "tabor": DATA_DIR / "slice_4.csv",
}

MODEL_FILES = REFERENCE_MODEL_FILES

OUTPUT_BASE = REPO_ROOT / "figures" / "generated" / "canonical_behaviors_Tier1_D_best_v2"

PANEL_GROUPS = {
    "a": {
        "sample_ids": [1, 2, 3],
    },
    "b": {
        "sample_ids": [4, 5, 6],
    },
    "c": {
        "sample_ids": [7, 8, 9],
    },
    "d": {
        "sample_ids": [10, 11, 12],
    },
}

TABLE1 = {
    1: {"vL": 10, "tD": 1.0, "vU": 200, "mu": 0.2, "deltaL": 5},
    2: {"vL": 100, "tD": 2.0, "vU": 200, "mu": 0.2, "deltaL": 10},
    3: {"vL": 1000, "tD": 3.0, "vU": 200, "mu": 0.2, "deltaL": 15},
    4: {"vL": 10, "tD": 1.0, "vU": 1000, "mu": 3.2, "deltaL": 5},
    5: {"vL": 100, "tD": 2.0, "vU": 1000, "mu": 3.2, "deltaL": 10},
    6: {"vL": 1000, "tD": 3.0, "vU": 1000, "mu": 3.2, "deltaL": 15},
    7: {"vL": 10, "tD": 1.0e-3, "vU": 10, "mu": 0.2, "deltaL": 5},
    8: {"vL": 100, "tD": 4.5e-3, "vU": 100, "mu": 0.2, "deltaL": 10},
    9: {"vL": 1000, "tD": 8.0e-3, "vU": 1000, "mu": 0.2, "deltaL": 15},
    10: {"vL": 10, "tD": 1.0e-3, "vU": 10, "mu": 3.2, "deltaL": 5},
    11: {"vL": 100, "tD": 4.5e-3, "vU": 100, "mu": 3.2, "deltaL": 10},
    12: {"vL": 1000, "tD": 8.0e-3, "vU": 1000, "mu": 3.2, "deltaL": 15},
}


def sym_log(x, base=10.0):
    """Compute the symmetric logarithm used by the training scripts."""
    return np.sign(x) * np.log1p(np.abs(x)) / np.log(base)


def inverse_sym_log(y, base=10.0):
    """Invert the symmetric logarithm."""
    return np.sign(y) * (np.power(base, np.abs(y)) - 1.0)


def color_ramp(start_hex, end_hex, n_colors):
    """Interpolate between two hex colors."""
    import matplotlib.colors as mcolors

    start = np.array(mcolors.to_rgb(start_hex), dtype=float)
    end = np.array(mcolors.to_rgb(end_hex), dtype=float)
    if n_colors <= 1:
        return [mcolors.to_hex(0.5 * (start + end))]
    return [
        mcolors.to_hex(start + (end - start) * (i / (n_colors - 1)))
        for i in range(n_colors)
    ]


def smooth_curve_interpolation(x, y, num_points=SMOOTH_POINTS):
    """Return a smooth parametric curve through x/y points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = int(min(x.size, y.size))
    if n < 2:
        return x[:n], y[:n]

    x = x[:n]
    y = y[:n]
    t = np.arange(n, dtype=float)
    t_smooth = np.linspace(t[0], t[-1], int(num_points))

    if CubicSpline is None:
        return np.interp(t_smooth, t, x), np.interp(t_smooth, t, y)

    try:
        sx = CubicSpline(t, x, bc_type="natural")
        sy = CubicSpline(t, y, bc_type="natural")
        return sx(t_smooth), sy(t_smooth)
    except Exception:
        return x, y


def causal_va(time_lin, x_lin, alpha=0.3):
    """Compute velocity and acceleration using causal differencing."""
    n_samples, n_steps = x_lin.shape
    v = np.zeros_like(x_lin, dtype=np.float32)
    vema = np.zeros_like(x_lin, dtype=np.float32)
    a = np.zeros_like(x_lin, dtype=np.float32)

    for i in range(n_samples):
        dt = np.diff(time_lin[i])
        dt = np.where(dt == 0, 1e-9, dt)
        dx = np.diff(x_lin[i])

        vi = np.zeros(n_steps, np.float32)
        if n_steps > 1:
            vi[1:] = dx / dt
            vi[0] = vi[1]
        v[i] = vi

        vi_e = np.zeros(n_steps, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, n_steps):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e

        dv = np.diff(vi_e)
        ai = np.zeros(n_steps, np.float32)
        if n_steps > 1:
            ai[1:] = dv / dt
            ai[0] = ai[1]
        a[i] = ai

    return v.astype(np.float32), vema.astype(np.float32), a.astype(np.float32)


def edge_from_v(v, k=1.0):
    """Compute the velocity-change edge feature used by Config D."""
    n_samples, n_steps = v.shape
    edge = np.zeros_like(v, dtype=np.float32)
    for i in range(n_samples):
        dv = np.diff(v[i])
        scale = np.std(dv) if dv.size else 0.0
        if scale == 0:
            continue
        edge[i, 1:] = (np.abs(dv) > k * scale).astype(np.float32)
        if n_steps > 1:
            edge[i, 0] = edge[i, 1]
    return edge


def hysteresis_area(disp, force):
    """Positive closed-loop area in the force-indentation plane."""
    return abs(float(np.trapz(force, disp)))


def require_files(files_by_name):
    """Raise a clear error if any required files are missing."""
    missing = [f"{name}: {path}" for name, path in files_by_name.items() if not path.is_file()]
    if missing:
        joined = "\n  ".join(missing)
        raise FileNotFoundError(f"Missing required file(s):\n  {joined}")


def load_matrix(path):
    """Load one headerless CSV slice and enforce the expected Table 1 shape."""
    data = np.loadtxt(path, delimiter=",", skiprows=0)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape != EXPECTED_SHAPE:
        raise ValueError(
            f"{path} has shape {data.shape}; expected {EXPECTED_SHAPE}. "
            "Check that Seq2Seq_Final_samples contains the 12 Table 1 rows."
        )
    return data.astype(np.float32)


def load_data():
    """Load all four Seq2Seq_Final_samples slices."""
    require_files(DATA_FILES)
    time_raw = load_matrix(DATA_FILES["time"])
    disp_raw = load_matrix(DATA_FILES["disp"])
    force_raw = load_matrix(DATA_FILES["force"])
    tabor_raw = load_matrix(DATA_FILES["tabor"])
    force_raw[6 - 1, SAMPLE_6_POST_DETACHMENT_FMS - 1] = 0.0
    return time_raw, disp_raw, force_raw, tabor_raw


def prepare_features(time_raw, disp_raw, tabor_raw):
    """Prepare model inputs with the same feature pipeline as Tier-1 D Best."""
    time_scl = sym_log(sym_log(time_raw))
    disp_scl = sym_log(disp_raw)
    tabor_scl = sym_log(tabor_raw)

    v_raw, _, _ = causal_va(time_raw, disp_raw, alpha=0.3)
    edge_feature = edge_from_v(v_raw, k=1.0)

    x_seq = np.stack([time_scl, disp_scl, v_raw, edge_feature], axis=-1)
    x_tab = tabor_scl.mean(axis=1, keepdims=True)
    return x_seq.astype(np.float32), x_tab.astype(np.float32)


def predict_force(x_seq, x_tab):
    """Load the model/scalers and predict force for all 12 Table 1 samples."""
    require_files(MODEL_FILES)

    import joblib
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    tf.random.set_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    model = load_model(MODEL_FILES["model"], compile=False)
    scaler_seq = joblib.load(MODEL_FILES["scaler_seq"])
    scaler_tab = joblib.load(MODEL_FILES["scaler_tab"])
    scaler_y = joblib.load(MODEL_FILES["scaler_y"])

    n_samples, n_steps, n_features = x_seq.shape
    x_seq_scaled = scaler_seq.transform(x_seq.reshape(-1, n_features)).reshape(x_seq.shape)
    x_tab_scaled = scaler_tab.transform(x_tab)

    y_pred_scaled = model.predict(
        [x_seq_scaled.astype(np.float32), x_tab_scaled.astype(np.float32)],
        verbose=0,
    )
    y_pred_sym = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1))
    y_pred_sym = y_pred_sym.reshape(n_samples, n_steps)
    return inverse_sym_log(y_pred_sym)


def plot_panels(time_raw, disp_raw, force_raw, force_pred):
    """Save one PNG for each Table 1 panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    apply_paper_style(plt)

    del time_raw  # Kept in the signature to make data provenance explicit.
    OUTPUT_BASE.parent.mkdir(parents=True, exist_ok=True)

    for panel_key, panel in PANEL_GROUPS.items():
        fig, ax = plt.subplots(figsize=figure_size("0.5x0.5"))
        sample_ids = panel["sample_ids"]
        mu_values = {TABLE1[sample_id]["mu"] for sample_id in sample_ids}
        if len(mu_values) != 1:
            raise ValueError(f"Panel {panel_key} has multiple Tabor values: {sorted(mu_values)}")
        mu_label = rf"$\mu={next(iter(mu_values)):g}$"

        for color, sample_id in zip(PREDICTION_COLORS, sample_ids):
            row = sample_id - 1
            disp = disp_raw[row].astype(float)
            truth = force_raw[row].astype(float)
            pred = force_pred[row].astype(float)

            d_truth, f_truth = smooth_curve_interpolation(disp, truth)
            d_pred, f_pred = smooth_curve_interpolation(disp, pred)

            ax.plot(
                d_truth,
                f_truth,
                color="k",
                lw=1.5,
                alpha=0.9,
                label="BEM" if sample_id == sample_ids[0] else None,
            )
            ax.plot(
                d_pred,
                f_pred,
                linestyle="none",
                marker=MARKER_STYLE,
                markersize=MARKER_SIZE,
                markevery=MARKER_FREQUENCY,
                color=color,
                label=f"({sample_id})",
            )

        ax.set_xlabel("$\\widehat{\\delta}$", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_ylabel("$\\widehat{P}$", fontsize=AXIS_LABEL_FONTSIZE)
        ax.set_xlim(right=16.0)
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)
        ax.legend(fontsize=LEGEND_FONTSIZE, frameon=False, loc="lower left")
        ax.text(
            0.43,
            0.28,
            mu_label,
            transform=ax.transAxes,
            fontsize=MU_LABEL_FONTSIZE,
            verticalalignment="center",
            horizontalalignment="left",
        )
        ax.text(
            0.98,
            0.98,
            f"({panel_key})",
            transform=ax.transAxes,
            fontsize=PANEL_LABEL_FONTSIZE,
            fontweight="normal",
            verticalalignment="top",
            horizontalalignment="right",
        )
        output_path = OUTPUT_BASE.with_name(f"{OUTPUT_BASE.name}_{panel_key}.png")
        save_panel(fig, output_path, f"figure_6{panel_key}")
        plt.close(fig)
        print(f"Saved: {output_path}")


def main():
    print("Loading Table 1 Seq2Seq_Final_samples...")
    time_raw, disp_raw, force_raw, tabor_raw = load_data()
    print(f"Loaded slices with shape {time_raw.shape}.")

    print("Preparing Tier-1 D Best features...")
    x_seq, x_tab = prepare_features(time_raw, disp_raw, tabor_raw)

    print("Predicting force...")
    force_pred = predict_force(x_seq, x_tab)

    print("Plotting Table 1 canonical behavior panels...")
    plot_panels(time_raw, disp_raw, force_raw, force_pred)
    print("Done.")


if __name__ == "__main__":
    main()
