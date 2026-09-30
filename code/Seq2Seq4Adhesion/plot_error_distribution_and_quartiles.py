"""
plot_error_distribution_and_quartiles.py

Model performance stratified by prediction difficulty and protocol quartiles.

Computes four per-sample metrics on the held-out test set for the best
model (M0: LSTM base + concat Tabor conditioning), then bins samples by
per-sample MSE into four equal quartiles (Q1=easiest to Q4=hardest) and
reports mean +/- std for each metric per quartile.

Metrics (all consistent with pareto.py conventions):
  MSE               - mean squared error on unstandardized sym_log force
  Pull-off err      - relative pull-off force error x 100 %
  Pull-off time err - pull-off index timing error / BEM pull-off time x 100 %
  Hysteresis err    - trapz-based loop-area error x 100 %

Output: prints LaTeX table rows, saves the Figure 7 error distribution plot,
and writes AIC/KS diagnostics for the fitted distribution candidates.
"""

import os
import random
import argparse
import sys
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model

from paper_figure_style import STYLE, apply_paper_style, figure_size, save_panel, save_paper_figure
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
# Paths
# ---------------------------------------------------------------------------
MODEL_PATH = REFERENCE_MODEL_PATH
SCALER_SEQ = REFERENCE_SCALER_SEQ
SCALER_TAB = REFERENCE_SCALER_TAB
SCALER_Y   = REFERENCE_SCALER_Y

DATA_FILES = {
    "time":  "data/processed/seq2seq/slice_1.csv",
    "disp":  "data/processed/seq2seq/slice_2.csv",
    "force": "data/processed/seq2seq/slice_3.csv",
    "tabor": "data/processed/seq2seq/slice_4.csv",
}

# Original sample 11701 has a near-zero BEM loop area, making the relative
# hysteresis error ill-conditioned for summary statistics.
NP_SEG1, NP_SEG2, NP_SEG3 = 50, 20, 50
EXCLUDED_EVAL_ORIGINAL_INDICES = np.array([11701], dtype=int)
EPS_FORCE = 1e-9
EPS_TIME = 1e-12
MSE_TABLE_SCALE = 1e3
EXPECTED_TEST_SAMPLES = 1244
EXPECTED_QUARTILE_SAMPLES = 311
EXPECTED_FULL_MSE = 5.128e-4

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
        vi_e    = np.zeros(T, np.float32)
        vi_e[0] = vi[0]
        for t in range(1, T):
            vi_e[t] = alpha * vi[t] + (1 - alpha) * vi_e[t - 1]
        vema[i] = vi_e
        dv = np.diff(vi_e)
        ai = np.zeros(T, np.float32)
        if T > 1:
            ai[1:] = dv / dt
            ai[0]  = ai[1]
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


def hysteresis_area(disp, force, idx_load_end=None, idx_unload_start=None):
    """Positive closed-loop area in the force-indentation plane."""
    return abs(float(np.trapezoid(force, disp)))


def force_mse_sample(y_true_sym, y_pred_sym):
    """Per-sample MSE on the unstandardized symmetric-log force scale."""
    return float(np.mean((y_true_sym - y_pred_sym) ** 2))


def pull_off_indices(force_true, force_pred, idx_unload_start):
    """Indices of maximum tensile force in the unloading segment."""
    i_true = idx_unload_start + int(np.argmax(force_true[idx_unload_start:]))
    i_pred = idx_unload_start + int(np.argmax(force_pred[idx_unload_start:]))
    return i_true, i_pred


def pull_off_force_error(force_true, force_pred, i_true, i_pred):
    """Relative pull-off force error in percent."""
    return 100.0 * abs(force_pred[i_pred] - force_true[i_true]) / max(abs(force_true[i_true]), EPS_FORCE)


def pull_off_time_error(time, i_true, i_pred):
    """Pull-off timing error as percent of the BEM pull-off time."""
    return 100.0 * abs(time[i_pred] - time[i_true]) / max(abs(time[i_true]), EPS_TIME)


def hysteresis_relative_error(disp, force_true, force_pred):
    """Relative closed-loop area error in percent."""
    area_true = hysteresis_area(disp, force_true)
    area_pred = hysteresis_area(disp, force_pred)
    return 100.0 * abs(area_pred - area_true) / (abs(area_true) + EPS_FORCE)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute Table 2 quartile metrics and error-distribution figures."
    )
    parser.add_argument(
        "--export-sample-metrics",
        metavar="TSV",
        help="Export the original Figure 7 population, errors and unloading speeds with provenance; compatible with --audit-only.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Print metric checks and LaTeX rows without writing figures or diagnostics.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic formula checks and exit without loading the model or data.",
    )
    parser.add_argument(
        "--axis-variants-only",
        action="store_true",
        help="Write only the requested Figure 7 log-axis variants, preserving standard outputs.",
    )
    parser.add_argument(
        "--log-bin-variants-only",
        action="store_true",
        help="Write new Figure 7a/7b variants with logarithmic x axes and logarithmic bin edges.",
    )
    parser.add_argument(
        "--relative-frequency-variants-only",
        action="store_true",
        help="Write log-bin Figure 7a/7b variants as relative frequencies without fitted PDFs.",
    )
    parser.add_argument(
        "--figure-7d-nmae-only",
        action="store_true",
        help="Write only the Figure 7d force-NMAE variant with log x starting at 1e-2.",
    )
    parser.add_argument(
        "--main-figure-7-variants-only",
        action="store_true",
        help="Regenerate only the four Figure 7 variants selected by main_v2.tex.",
    )
    return parser.parse_args()


def run_self_tests():
    """Small deterministic checks for the Table 2 metric formulas."""
    y_true = np.array([0.0, 1.0, 2.0])
    y_pred = np.array([0.0, 2.0, 4.0])
    assert np.isclose(force_mse_sample(y_true, y_pred), 5.0 / 3.0)

    time = np.array([0.0, 1.0, 2.0, 3.0])
    force_true = np.array([-1.0, 0.0, 2.0, 1.0])
    force_pred = np.array([-1.0, 0.0, 1.0, 3.0])
    i_true, i_pred = pull_off_indices(force_true, force_pred, idx_unload_start=1)
    assert (i_true, i_pred) == (2, 3)
    assert np.isclose(pull_off_force_error(force_true, force_pred, i_true, i_pred), 50.0)
    assert np.isclose(pull_off_time_error(time, i_true, i_pred), 50.0)

    disp = np.array([0.0, 1.0, 1.0, 0.0])
    loop_true = np.array([0.0, 0.0, 1.0, 1.0])
    loop_pred = np.array([0.0, 0.0, 2.0, 2.0])
    assert np.isclose(hysteresis_area(disp, loop_true), 1.0)
    assert np.isclose(hysteresis_relative_error(disp, loop_true, loop_pred), 100.0)

    print("Synthetic metric self-tests passed.")


def positive_error_sample(values):
    """Return finite, strictly positive errors for positive-support fits."""
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    sample = sample[sample > 0.0]
    if sample.size < 3:
        raise ValueError("At least three positive finite errors are required.")
    return sample


def distribution_fit_metrics(values, distribution_specs):
    """Fit candidate distributions and return AIC/KS diagnostics."""
    sample = positive_error_sample(values)
    fits = []
    for name, dist, n_params in distribution_specs:
        params = dist.fit(sample, floc=0.0)
        log_likelihood = float(np.sum(dist.logpdf(sample, *params)))
        aic = 2 * n_params - 2 * log_likelihood
        ks_stat, ks_pvalue = stats.kstest(sample, dist.cdf, args=params)
        fits.append({
            "name": name,
            "dist": dist,
            "params": params,
            "n": int(sample.size),
            "log_likelihood": log_likelihood,
            "aic": float(aic),
            "ks_stat": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
        })
    fits.sort(key=lambda item: item["aic"])
    return fits


def lognormal_parameter_text(params):
    sigma, loc, scale = params
    mu = float(np.log(scale))
    return f"Lognormal PDF ($\\mu$={mu:.2f}, $\\sigma$={sigma:.2f})"


def weibull_parameter_text(params):
    shape, loc, scale = params
    return f"Weibull PDF ($k$={shape:.2f}, $\\lambda$={scale:.2f})"


def write_fit_diagnostics(out_path, panel_fits):
    lines = [
        "panel,distribution,n,parameters,log_likelihood,aic,ks_statistic,ks_pvalue,best_by_aic,best_by_ks",
    ]
    for panel_name, fits in panel_fits:
        best_aic_name = min(fits, key=lambda item: item["aic"])["name"]
        best_ks_name = min(fits, key=lambda item: item["ks_stat"])["name"]
        for fit in fits:
            params = ";".join(f"{param:.10g}" for param in fit["params"])
            lines.append(
                f"{panel_name},{fit['name']},{fit['n']},{params},"
                f"{fit['log_likelihood']:.10g},{fit['aic']:.10g},"
                f"{fit['ks_stat']:.10g},{fit['ks_pvalue']:.10g},"
                f"{fit['name'] == best_aic_name},{fit['name'] == best_ks_name}"
            )
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


ARGS = parse_args()
if ARGS.self_test:
    run_self_tests()
    sys.exit(0)


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
print("Loading data...")
time_raw  = np.loadtxt(DATA_FILES["time"],  delimiter=",", skiprows=1)
disp_raw  = np.loadtxt(DATA_FILES["disp"],  delimiter=",", skiprows=1)
force_raw = np.loadtxt(DATA_FILES["force"], delimiter=",", skiprows=1)
tabor_raw = np.loadtxt(DATA_FILES["tabor"], delimiter=",", skiprows=1)
csv_row_ids = np.arange(1, time_raw.shape[0] + 1)  # Preserve the legacy skiprows=1 population.

bad = sorted(set(
    list(np.where((time_raw  > 300).any(1))[0]) +
    list(np.where((disp_raw  > 200).any(1))[0])
))
if bad:
    csv_row_ids = np.delete(csv_row_ids, bad)
    time_raw  = np.delete(time_raw,  bad, axis=0)
    disp_raw  = np.delete(disp_raw,  bad, axis=0)
    force_raw = np.delete(force_raw, bad, axis=0)
    tabor_raw = np.delete(tabor_raw, bad, axis=0)
print(f"N = {time_raw.shape[0]}")

# ---------------------------------------------------------------------------
# Step 2: Features (Config D — 4 channels)
# ---------------------------------------------------------------------------
print("Building features...")
time_scl  = sym_log(sym_log(time_raw))
disp_scl  = sym_log(disp_raw)
force_scl = sym_log(force_raw)
tabor_scl = sym_log(tabor_raw)

v_raw, _, _ = causal_va(time_raw, disp_raw, alpha=0.3)
edge_feat   = edge_from_v(v_raw, k=1.0)

X_seq   = np.stack([time_scl, disp_scl, v_raw, edge_feat], axis=-1).astype(np.float32)
X_tabor = tabor_scl.mean(axis=1, keepdims=True).astype(np.float32)
Y_sym   = force_scl[..., None].astype(np.float32)

idx_all = np.arange(time_raw.shape[0])
tr, te  = train_test_split(idx_all, test_size=0.2, random_state=42)
te, va  = train_test_split(te,      test_size=0.5, random_state=42)
if EXCLUDED_EVAL_ORIGINAL_INDICES.size:
    te = te[~np.isin(te, EXCLUDED_EVAL_ORIGINAL_INDICES)]

Xte     = X_seq[te]
Xtab_te = X_tabor[te]
Yte     = Y_sym[te]          # sym_log-scaled, shape (N_te, T, 1)

time_te  = time_raw[te]
disp_te  = disp_raw[te]
force_te = force_raw[te]     # physical (raw) force
tabor_te = tabor_raw[te].mean(axis=1)
dwell_te = np.maximum(0.0, time_te[:, NP_SEG1 + NP_SEG2 - 1] - time_te[:, NP_SEG1 - 1])
print(f"Test set: {len(te)}")

# ---------------------------------------------------------------------------
# Step 3: Load model and predict
# ---------------------------------------------------------------------------
print("Loading model and predicting...")
model  = load_model(MODEL_PATH, compile=False)
s_seq  = joblib.load(SCALER_SEQ)
s_tab  = joblib.load(SCALER_TAB)
s_y    = joblib.load(SCALER_Y)

F         = Xte.shape[2]
Xte_s     = s_seq.transform(Xte.reshape(-1, F)).reshape(Xte.shape).astype(np.float32)
Xtab_s    = s_tab.transform(Xtab_te).astype(np.float32)
Ypred_s   = model.predict([Xte_s, Xtab_s], verbose=0)

# Both Y in sym_log space (after scaler inverse_transform, they are back in sym_log scale)
Ypred_sym = s_y.inverse_transform(
    Ypred_s.reshape(-1, 1)).reshape(Ypred_s.shape)          # (N_te, T, 1) sym_log

# Physical (inverse sym_log) force
force_pred_phys = inverse_sym_log(Ypred_sym.squeeze(-1))    # (N_te, T)
force_true_phys = force_te                                   # (N_te, T)

# Ground truth is already on the unstandardized sym_log force scale.
Ytrue_sym = Yte                                               # (N_te, T, 1) sym_log

# ---------------------------------------------------------------------------
# Step 4: Per-sample metrics
# ---------------------------------------------------------------------------
print("Computing per-sample metrics...")

N_te, T = force_true_phys.shape
idx_us = T - NP_SEG3

mse_per     = np.zeros(N_te)
mae_per     = np.zeros(N_te)
force_nmae_per = np.zeros(N_te)
pulloff_err = np.zeros(N_te)
pulltime_err= np.zeros(N_te)
hyst_err    = np.zeros(N_te)

for i in range(N_te):
    # ---- MSE on sym_log scale ----
    y_t = Ytrue_sym[i].squeeze()   # (T,)
    y_p = Ypred_sym[i].squeeze()   # (T,)
    mse_per[i] = force_mse_sample(y_t, y_p)
    mae_per[i] = float(np.mean(np.abs(y_t - y_p)))

    # ---- Pull-off force error (max positive tensile force in unloading segment) ----
    f_t = force_true_phys[i]
    f_p = force_pred_phys[i]
    force_nmae_per[i] = (
        100.0
        * np.sum(np.abs(f_p - f_t))
        / max(float(np.sum(np.abs(f_t))), EPS_FORCE)
    )
    i_true, i_pred = pull_off_indices(f_t, f_p, idx_us)
    pulloff_err[i] = pull_off_force_error(f_t, f_p, i_true, i_pred)

    # ---- Pull-off time error ----
    pulltime_err[i] = pull_off_time_error(time_te[i], i_true, i_pred)

    # ---- Hysteresis area error ----
    hyst_err[i] = hysteresis_relative_error(disp_te[i], f_t, f_p)

# ---------------------------------------------------------------------------
# Step 5: Equal-count quartile binning
# ---------------------------------------------------------------------------
print("Binning by equal-count quartiles...")

N_q      = N_te // 4
q_bounds = [0, N_q, 2*N_q, 3*N_q, N_te]
q_labels = ["Q1", "Q2", "Q3", "Q4"]

def equal_count_quartiles(values, name):
    """Assign four deterministic equal-count quartiles by stable sorting."""
    order = np.argsort(values, kind="mergesort")
    q_assign = np.empty(len(values), dtype=int)
    q_indices = []
    counts = []
    for qi in range(4):
        idx_q = order[q_bounds[qi]:q_bounds[qi + 1]]
        q_assign[idx_q] = qi
        q_indices.append(idx_q)
        counts.append(int(idx_q.size))

    print(f"{name} quartile counts: {counts}")
    for qi, idx_q in enumerate(q_indices):
        vals_q = np.asarray(values)[idx_q]
        print(
            f"  {name} Q{qi + 1}: "
            f"range=[{np.min(vals_q):.6g}, {np.max(vals_q):.6g}], "
            f"median={np.median(vals_q):.6g}"
        )
    return q_assign, q_indices

mse_assign, mse_quartiles = equal_count_quartiles(mse_per, "MSE")
tabor_assign, _ = equal_count_quartiles(tabor_te, "Tabor")
dwell_assign, _ = equal_count_quartiles(dwell_te, "Dwell")

full_mse = float(np.mean(mse_per))
quartile_counts = [int(idx_q.size) for idx_q in mse_quartiles]
print(
    f"Full test-set mean MSE: {full_mse:.8g} "
    f"(table scale: {full_mse * MSE_TABLE_SCALE:.4f})"
)
if N_te != EXPECTED_TEST_SAMPLES:
    raise ValueError(f"Expected {EXPECTED_TEST_SAMPLES} test samples, got {N_te}.")
if quartile_counts != [EXPECTED_QUARTILE_SAMPLES] * 4:
    raise ValueError(f"Expected four quartiles of {EXPECTED_QUARTILE_SAMPLES}, got {quartile_counts}.")
if not np.isclose(full_mse, EXPECTED_FULL_MSE, rtol=0.03, atol=1e-7):
    raise ValueError(f"Full-test MSE {full_mse:.8g} differs from expected {EXPECTED_FULL_MSE:.8g}.")

rows = []
for qi in range(4):
    idx_q = mse_quartiles[qi]
    m_mse   = np.mean(mse_per[idx_q])
    s_mse   = np.std(mse_per[idx_q])
    m_po    = np.mean(pulloff_err[idx_q])
    s_po    = np.std(pulloff_err[idx_q])
    m_hyst  = np.mean(hyst_err[idx_q])
    s_hyst  = np.std(hyst_err[idx_q])
    m_tpo   = np.mean(pulltime_err[idx_q])
    s_tpo   = np.std(pulltime_err[idx_q])
    rows.append((q_labels[qi], m_mse, s_mse, m_po, s_po,
                 m_hyst, s_hyst, m_tpo, s_tpo,
                 int(idx_q[0]), int(idx_q[-1])))
    print(f"  {q_labels[qi]}: "
          f"MSE(x1e-3)={m_mse * MSE_TABLE_SCALE:.4f}+/-{s_mse * MSE_TABLE_SCALE:.4f}  "
          f"PullOff={m_po:.1f}+/-{s_po:.1f}%  "
          f"Hyst={m_hyst:.1f}+/-{s_hyst:.1f}%  "
          f"t_po={m_tpo:.1f}+/-{s_tpo:.1f}%")

# ---------------------------------------------------------------------------
# Step 6: Print LaTeX rows
# ---------------------------------------------------------------------------
print("\n\n=== LaTeX table rows (paste into main.tex) ===\n")
for (label, m_mse, s_mse, m_po, s_po,
     m_hyst, s_hyst, m_tpo, s_tpo, _, __) in rows:
    print(f"        {label} "
          f"& ${m_mse * MSE_TABLE_SCALE:.4f}\\pm{s_mse * MSE_TABLE_SCALE:.4f}$ "
          f"& ${m_po:.1f}\\pm{s_po:.1f}$ "
          f"& ${m_hyst:.1f}\\pm{s_hyst:.1f}$ "
          f"& ${m_tpo:.1f}\\pm{s_tpo:.1f}$ \\\\")

if ARGS.export_sample_metrics:
    import hashlib
    import json
    from pathlib import Path
    import pandas as pd
    import sklearn

    output = Path(ARGS.export_sample_metrics).resolve()
    root = Path(__file__).resolve().parents[2]
    duration = time_te[:, -1] - time_te[:, idx_us]
    if np.any(duration <= 0):
        raise ValueError("Nonpositive unloading duration in Figure 7 population")
    speed = np.abs((disp_te[:, -1] - disp_te[:, idx_us]) / duration)
    if np.any(np.diff(time_te[:, idx_us:], axis=1) <= 0):
        raise ValueError("Nonmonotonic unloading time")
    linear_unloading = disp_te[:, idx_us, None] - speed[:, None] * (time_te[:, idx_us:] - time_te[:, idx_us, None])
    ramp_scale = np.maximum(np.abs(disp_te[:, -1] - disp_te[:, idx_us]), 1e-12)
    ramp_residual = np.max(np.abs(disp_te[:, idx_us:] - linear_unloading), axis=1) / ramp_scale
    if np.max(ramp_residual) > 1e-6:
        raise ValueError("Unloading histories are not constant-rate ramps")
    frame = pd.DataFrame({
        "filtered_sample_index": te,
        "csv_row_zero_based": csv_row_ids[te],
        "unloading_speed_dimensionless": speed,
        "pull_off_error_percent": pulloff_err,
        "hysteresis_error_percent": hyst_err,
        "force_mse_symlog": mse_per,
    })
    if not np.isfinite(frame.to_numpy()).all() or np.any(speed <= 0):
        raise ValueError("Invalid values in the exported Figure 7 metrics")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, sep="\t", index=False, float_format="%.17g")

    def record(path):
        path = Path(path).resolve()
        return {"path": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    model_record = record(MODEL_PATH)
    manifest = {
        "source_id": "model0_concat@sha256:" + model_record["sha256"],
        "historical_training_run_id": None,
        "purpose": "Exact original Figure 7 evaluation, exported without training",
        "local_inputs_authorization": "User approved regeneration from existing local CSVs and saved reference model for Figure H.12.",
        "script": record(__file__),
        "inputs": [record(p) for p in [*DATA_FILES.values(), MODEL_PATH, SCALER_SEQ, SCALER_TAB, SCALER_Y]],
        "csv_skiprows": 1,
        "csv_population_note": "Legacy Figure 7 uses skiprows=1; retained deliberately for identical population, even though the archived audit identifies the first row as numeric.",
        "removed_indices_after_skiprows": [int(i) for i in bad],
        "excluded_evaluation_filtered_indices": EXCLUDED_EVAL_ORIGINAL_INDICES.tolist(),
        "exclusion_reason": "Original Figure 7 excludes index 11701 because its BEM loop area is near zero.",
        "split_seed": 42,
        "evaluation_seed": SEED,
        "population": len(frame),
        "sequence_steps": T,
        "unloading_start_index": idx_us,
        "unloading_speed_definition": "abs((displacement[-1]-displacement[70])/(time[-1]-time[70]))",
        "units": {"unloading_speed_dimensionless": "dimensionless indentation per dimensionless time", "pull_off_error_percent": "%", "hysteresis_error_percent": "%"},
        "full_test_mse_symlog": full_mse,
        "maximum_relative_unloading_ramp_residual": float(np.max(ramp_residual)),
        "software": {"numpy": np.__version__, "tensorflow": tf.__version__, "sklearn": sklearn.__version__, "pandas": pd.__version__},
        "output": record(output),
    }
    output.with_suffix(".evaluation.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Exported Figure 7 metrics and provenance: {output}")

if ARGS.audit_only:
    print("\nAudit-only requested; skipping figure and diagnostics writes.")
    sys.exit(0)

# ---------------------------------------------------------------------------
# Step 7: Error distribution figure (stacked histograms + fitted PDFs)
# ---------------------------------------------------------------------------
print("\nGenerating error distribution figure...")

Q_COLORS = ['#3274A1', '#2CA02C', '#FF7F0E', '#D62728']  # blue, green, orange, red
Q_SHORT  = ['Q1', 'Q2', 'Q3', 'Q4']
AXIS_LABEL_FONTSIZE = STYLE["axis_label"]
TICK_LABEL_FONTSIZE = STYLE["tick"]
LEGEND_FONTSIZE = STYLE["legend"]
LEGEND_TITLE_FONTSIZE = STYLE["legend"]
PANEL_LABEL_FONTSIZE = STYLE["panel_label"]

apply_paper_style(plt)

candidate_distributions = [
    ("lognormal", stats.lognorm, 2),
    ("weibull", stats.weibull_min, 2),
    ("gamma", stats.gamma, 2),
    ("exponential", stats.expon, 1),
]

panels = [
    {
        "name": "pull_off_by_mse",
        "values": pulloff_err,
        "xlabel": "Pull-off force error (%)",
        "panel_label": "(a)",
        "quartiles": mse_assign,
        "legend_title": "MSE quartile",
        "selected": "lognormal",
    },
    {
        "name": "hysteresis_by_mse",
        "values": hyst_err,
        "xlabel": "Hysteresis error (%)",
        "panel_label": "(b)",
        "quartiles": mse_assign,
        "legend_title": "MSE quartile",
        "selected": "lognormal",
    },
    {
        "name": "pull_off_by_tabor",
        "values": pulloff_err,
        "xlabel": "Pull-off force error (%)",
        "panel_label": "(c)",
        "quartiles": tabor_assign,
        "legend_title": r"$\mu$ quartile",
        "selected": "lognormal",
    },
    {
        "name": "hysteresis_by_tabor",
        "values": hyst_err,
        "xlabel": "Hysteresis error (%)",
        "panel_label": "(d)",
        "quartiles": tabor_assign,
        "legend_title": r"$\mu$ quartile",
        "selected": "lognormal",
    },
    {
        "name": "pull_off_by_dwell",
        "values": pulloff_err,
        "xlabel": "Pull-off force error (%)",
        "panel_label": "(e)",
        "quartiles": dwell_assign,
        "legend_title": r"$\widehat{t}_D$ quartile",
        "selected": "lognormal",
    },
    {
        "name": "hysteresis_by_dwell",
        "values": hyst_err,
        "xlabel": "Hysteresis error (%)",
        "panel_label": "(f)",
        "quartiles": dwell_assign,
        "legend_title": r"$\widehat{t}_D$ quartile",
        "selected": "lognormal",
    },
]

def plot_error_panel(
    ax,
    panel,
    panel_fit_results=None,
    show_legend=True,
    log_bins=False,
    relative_frequency=False,
    show_pdf=True,
    panel_label_x=0.98,
    panel_label_ha="right",
    legend_anchor_x_override=None,
):
    err_vals = panel["values"]
    xlabel = panel["xlabel"]
    q_assign = panel["quartiles"]

    # Use the full error arrays for histogram; only the displayed x-range ends at p95.
    x_p95 = float(np.percentile(err_vals, 95))
    x_full = float(np.max(err_vals))
    if x_p95 <= 0.0:
        x_p95 = max(x_full, 1e-6)
    if x_full <= 0.0:
        x_full = x_p95

    visible_bins = 30
    if log_bins:
        positive = err_vals[np.isfinite(err_vals) & (err_vals > 0.0)]
        if positive.size == 0:
            raise ValueError("Logarithmic bins require at least one positive error value.")
        x_min = float(np.min(positive))
        log_min = np.log10(x_min)
        log_p95 = np.log10(x_p95)
        log_step = (log_p95 - log_min) / visible_bins
        if log_step <= 0.0:
            raise ValueError("Logarithmic bins require a positive plotting range.")
        n_bins_total = max(
            visible_bins,
            int(np.ceil((np.log10(x_full) - log_min) / log_step)),
        )
        bin_edges = np.power(10.0, log_min + log_step * np.arange(n_bins_total + 1))
        bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        bin_widths = np.diff(bin_edges)
    else:
        x_min = 0.0
        bin_width = x_p95 / visible_bins
        n_bins_total = max(visible_bins, int(np.ceil(x_full / bin_width)))
        bin_edges = np.arange(n_bins_total + 1, dtype=float) * bin_width
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_widths = np.full(n_bins_total, bin_width)

    # Stacked bin counts per quartile using the full, unclipped data.
    counts = np.zeros((4, n_bins_total), dtype=float)
    for qi in range(4):
        mask = q_assign == qi
        counts[qi], _ = np.histogram(err_vals[mask], bins=bin_edges)

    visible_slice = slice(0, visible_bins)
    visible_centers = bin_centers[visible_slice]
    visible_widths = bin_widths[visible_slice]
    if relative_frequency:
        visible_heights = counts[:, visible_slice] / float(N_te)
    else:
        visible_heights = counts[:, visible_slice] / (float(N_te) * visible_widths)

    # Draw stacked bars from Q4 (bottom) to Q1 (top) so Q1=best is on top.
    bottoms = np.zeros(visible_bins)
    for qi in range(4):
        ax.bar(visible_centers, visible_heights[qi], width=visible_widths * 0.9,
               bottom=bottoms, color=Q_COLORS[qi], label=Q_SHORT[qi],
               alpha=0.85, linewidth=0)
        bottoms += visible_heights[qi]

    fits = []
    y_pdf = None
    if show_pdf:
        fits = distribution_fit_metrics(err_vals, candidate_distributions)
        if panel_fit_results is not None:
            panel_fit_results.append((panel["name"], fits))
        selected_fit = next(item for item in fits if item["name"] == panel["selected"])
        best_by_aic = min(fits, key=lambda item: item["aic"])
        best_by_ks = min(fits, key=lambda item: item["ks_stat"])

        fit_sample = positive_error_sample(err_vals)
        x_min_pdf = max(x_p95 * 1e-4, float(np.min(fit_sample)))
        if log_bins:
            x_pdf = np.geomspace(max(x_min, x_min_pdf), x_p95, 600)
        else:
            x_pdf = np.linspace(x_min_pdf, x_p95, 600)
        y_pdf = selected_fit["dist"].pdf(x_pdf, *selected_fit["params"])
        ax.plot(x_pdf, y_pdf, color="black", linewidth=2.0,
                label="Lognormal PDF")

    median = float(np.median(err_vals))
    percentile_90 = float(np.percentile(err_vals, 90))
    ax.axvline(median, color="#008B8B", linestyle="-.",
               linewidth=1.5, zorder=12, label="Median")
    ax.axvline(percentile_90, color="#7B3294", linestyle="--",
               linewidth=1.5, zorder=11, label="90th percentile")

    pdf_max = float(np.nanmax(y_pdf)) if y_pdf is not None else 0.0
    y_reference = max(float(np.max(bottoms)), pdf_max)
    ax.set_ylim(0.0, y_reference * 1.14)
    print(f"\n{panel['panel_label']} {panel['name']}")
    if show_pdf:
        for fit in fits:
            print(f"  {fit['name']:<11} AIC={fit['aic']:.2f}  "
                  f"KS={fit['ks_stat']:.4f}  p={fit['ks_pvalue']:.4g}")
        print(f"  Selected PDF: {selected_fit['name']}  "
              f"(best AIC: {best_by_aic['name']}; best KS: {best_by_ks['name']})")
    print(f"  Median: {median:.3f}%")
    print(f"  90th percentile: {percentile_90:.3f}%")

    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    ylabel = "Relative frequency" if relative_frequency else "Probability density"
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONTSIZE)
    if log_bins:
        ax.set_xscale("log")
        ax.set_xlim(x_min, x_p95)
    else:
        ax.set_xlim(0, x_p95)
    ax.text(
        panel_label_x,
        0.96,
        panel["panel_label"],
        transform=ax.transAxes,
        ha=panel_label_ha,
        va="top",
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight="normal",
    )
    legend_anchor_x = 0.40 if "hysteresis" in panel["name"] else 0.52
    if legend_anchor_x_override is not None:
        legend_anchor_x = legend_anchor_x_override
    legend_anchor_y = 0.99
    legend_transform = ax.transAxes
    if panel["name"] == "pull_off_by_mse" and not log_bins:
        legend_anchor_x = 0.5 * (median + percentile_90)
        legend_transform = ax.get_xaxis_transform()
    legend = None
    if show_legend:
        legend = ax.legend(
            loc='upper center',
            bbox_to_anchor=(legend_anchor_x, legend_anchor_y),
            bbox_transform=legend_transform,
            framealpha=0.9,
            facecolor='white',
            fontsize=LEGEND_FONTSIZE,
            title=panel["legend_title"],
            title_fontsize=LEGEND_TITLE_FONTSIZE,
        )
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    return legend


def save_error_figure(panels_to_plot, output_path, figsize, panel_fit_results=None):
    n_panels = len(panels_to_plot)
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, panel in zip(axes_flat, panels_to_plot):
        plot_error_panel(ax, panel, panel_fit_results=panel_fit_results)
    for ax in axes_flat[n_panels:]:
        ax.axis("off")

    fig.tight_layout()
    save_paper_figure(fig, output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_scatter_panel(ax, x_values, y_values, xlabel, ylabel, panel_label,
                       show_legend=False, legend_loc="upper right",
                       y_ticks=None, show_y_summary=False,
                       panel_label_x=0.98, panel_label_ha="right",
                       show_grid=True):
    for qi in range(4):
        mask = mse_assign == qi
        ax.scatter(
            x_values[mask],
            y_values[mask],
            s=14,
            color=Q_COLORS[qi],
            label=Q_SHORT[qi],
            alpha=0.55,
            linewidths=0,
            rasterized=True,
        )

    ax.set_xlabel(xlabel, fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=AXIS_LABEL_FONTSIZE)
    x_p95 = float(np.percentile(x_values, 95))
    y_p95 = float(np.percentile(y_values, 95))
    ax.set_xlim(left=0.0, right=x_p95 * 1.05)
    ax.set_ylim(bottom=0.0, top=y_p95 * 1.05)
    if y_ticks is not None:
        ax.set_ylim(bottom=0.0, top=max(y_ticks))
        ax.set_yticks(y_ticks)
    if show_y_summary:
        y_mean = float(np.mean(y_values))
        y_std = float(np.std(y_values))
        y_min, y_max = ax.get_ylim()
        band_bottom = max(y_min, y_mean - y_std)
        band_top = min(y_max, y_mean + y_std)
        if band_top > band_bottom:
            ax.axhspan(
                band_bottom,
                band_top,
                color="0.35",
                alpha=0.10,
                linewidth=0,
                zorder=0,
            )
        ax.axhline(y_mean, color="0.25", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(
        panel_label_x,
        0.96,
        panel_label,
        transform=ax.transAxes,
        ha=panel_label_ha,
        va="top",
        fontsize=PANEL_LABEL_FONTSIZE,
        fontweight="normal",
    )
    ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
    if show_grid:
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
    if show_legend:
        ax.legend(
            loc=legend_loc,
            framealpha=0.9,
            facecolor="white",
            fontsize=LEGEND_FONTSIZE,
        )


def save_four_panel_figure(output_path):
    fig, axes = plt.subplots(2, 2, figsize=figure_size("0.5x1.0"))
    axes_flat = axes.ravel()

    plot_error_panel(axes_flat[0], panels[0])
    plot_error_panel(axes_flat[1], panels[1], show_legend=False)
    plot_scatter_panel(
        axes_flat[2],
        pulloff_err,
        hyst_err,
        "Pull-off force error (%)",
        "Hysteresis error (%)",
        "(c)",
        show_legend=False,
    )
    plot_scatter_panel(
        axes_flat[3],
        pulloff_err,
        mae_per * 1.0e3,
        "Pull-off force error (%)",
        r"Force MAE ($\times10^{-3}$)",
        "(d)",
        show_legend=True,
        legend_loc="lower right",
        show_y_summary=True,
    )

    fig.tight_layout()
    save_paper_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

    single_panel_specs = [
        (
            "figure_7a",
            lambda ax: plot_error_panel(ax, panels[0]),
        ),
        (
            "figure_7b",
            lambda ax: plot_error_panel(ax, panels[1], show_legend=False),
        ),
        (
            "figure_7c",
            lambda ax: plot_scatter_panel(
                ax,
                pulloff_err,
                hyst_err,
                "Pull-off force error (%)",
                "Hysteresis error (%)",
                "(c)",
                show_legend=False,
            ),
        ),
        (
            "figure_7d",
            lambda ax: plot_scatter_panel(
                ax,
                pulloff_err,
                mae_per * 1.0e3,
                "Pull-off force error (%)",
                r"Force MAE ($\times10^{-3}$)",
                "(d)",
                show_legend=True,
                legend_loc="lower right",
                show_y_summary=True,
            ),
        ),
    ]

    for panel_key, plotter in single_panel_specs:
        fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size(panel_key))
        plotter(ax_single)
        fig_single.tight_layout()
        save_panel(
            fig_single,
            os.path.join("figures", "generated", f"{panel_key}.png"),
            panel_key,
            bbox_inches="tight",
        )
        plt.close(fig_single)
        print(f"Saved: figures/generated/{panel_key}.png")


def positive_log_limits(values, upper_percentile=95, upper_padding=1.05):
    """Return finite positive limits suitable for a logarithmic axis."""
    values = np.asarray(values, dtype=float)
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        raise ValueError("A logarithmic axis requires at least one positive value.")
    lower = float(np.min(positive)) * 0.8
    upper = float(np.percentile(positive, upper_percentile)) * upper_padding
    return lower, max(upper, lower * 10.0)


def save_axis_scale_variants():
    """Save Figure 7 variants without touching the standard panel files."""
    variant_specs = [
        (
            "figure_7a_x_log",
            lambda ax: plot_error_panel(ax, panels[0]),
            pulloff_err,
            None,
        ),
        (
            "figure_7b_x_log",
            lambda ax: plot_error_panel(ax, panels[1], show_legend=False),
            hyst_err,
            None,
        ),
        (
            "figure_7c_xy_log",
            lambda ax: plot_scatter_panel(
                ax,
                pulloff_err,
                hyst_err,
                "Pull-off force error (%)",
                "Hysteresis error (%)",
                "(c)",
                show_legend=False,
            ),
            pulloff_err,
            hyst_err,
        ),
        (
            "figure_7d_x_log",
            lambda ax: plot_scatter_panel(
                ax,
                pulloff_err,
                mae_per * 1.0e3,
                "Pull-off force error (%)",
                r"Force MAE ($\times10^{-3}$)",
                "(d)",
                show_legend=True,
                legend_loc="lower right",
                show_y_summary=True,
            ),
            pulloff_err,
            None,
        ),
    ]

    for output_stem, plotter, x_values, y_values in variant_specs:
        panel_key = output_stem[:9]
        fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size(panel_key))
        plotter(ax_single)
        ax_single.set_xscale("log")
        ax_single.set_xlim(*positive_log_limits(x_values))
        if y_values is not None:
            ax_single.set_yscale("log")
            ax_single.set_ylim(*positive_log_limits(y_values))
        fig_single.tight_layout()
        output_path = os.path.join("figures", "generated", f"{output_stem}.png")
        save_panel(fig_single, output_path, panel_key, bbox_inches="tight")
        plt.close(fig_single)
        print(f"Saved: {output_path}")


def save_log_bin_variants():
    """Save new Figure 7a/7b variants with log-spaced histogram bins."""
    variant_specs = [
        ("figure_7a_x_log_logbins", panels[0], True),
        ("figure_7b_x_log_logbins", panels[1], False),
    ]
    for output_stem, panel, show_legend in variant_specs:
        panel_key = output_stem[:9]
        fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size(panel_key))
        plot_error_panel(
            ax_single,
            panel,
            show_legend=show_legend,
            log_bins=True,
        )
        fig_single.tight_layout()
        output_path = os.path.join("figures", "generated", f"{output_stem}.png")
        save_panel(fig_single, output_path, panel_key, bbox_inches="tight")
        plt.close(fig_single)
        print(f"Saved: {output_path}")


def save_relative_frequency_variants():
    """Save log-bin Figure 7a/7b variants as probability mass per bin."""
    variant_specs = [
        ("figure_7a_x_log_logbins_relative_frequency", panels[0], True, 0.44),
        ("figure_7b_x_log_logbins_relative_frequency", panels[1], False, None),
    ]
    for output_stem, panel, show_legend, legend_anchor_x in variant_specs:
        panel_key = output_stem[:9]
        fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size(panel_key))
        plot_error_panel(
            ax_single,
            panel,
            show_legend=show_legend,
            log_bins=True,
            relative_frequency=True,
            show_pdf=False,
            panel_label_x=0.02,
            panel_label_ha="left",
            legend_anchor_x_override=legend_anchor_x,
        )
        fig_single.tight_layout()
        output_path = os.path.join("figures", "generated", f"{output_stem}.png")
        save_panel(fig_single, output_path, panel_key, bbox_inches="tight")
        plt.close(fig_single)
        print(f"Saved: {output_path}")


def save_figure_7d_nmae_variant():
    """Save Figure 7d with raw-force NMAE and a log-x lower limit of 1e-2."""
    output_stem = "figure_7d_x_log_y_nmae_xmin_1e-2"
    fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size("figure_7d"))
    plot_scatter_panel(
        ax_single,
        pulloff_err,
        force_nmae_per,
        "Pull-off force error (%)",
        "Force NMAE (%)",
        "(d)",
        show_legend=False,
        show_y_summary=True,
        panel_label_x=0.02,
        panel_label_ha="left",
        show_grid=False,
    )
    ax_single.set_xscale("log")
    ax_single.set_xlim(1.0e-2, float(np.percentile(pulloff_err, 95)) * 1.05)
    fig_single.tight_layout()
    output_path = os.path.join("figures", "generated", f"{output_stem}.png")
    save_panel(fig_single, output_path, "figure_7d", bbox_inches="tight")
    plt.close(fig_single)
    print(
        "Force NMAE summary: "
        f"median={np.median(force_nmae_per):.3f}%, "
        f"mean={np.mean(force_nmae_per):.3f}%, "
        f"p95={np.percentile(force_nmae_per, 95):.3f}%"
    )
    print(f"Saved: {output_path}")


def save_figure_7c_xy_log_variant():
    """Save the selected Figure 7c log-log panel with its lower-left legend."""
    output_stem = "figure_7c_xy_log"
    fig_single, ax_single = plt.subplots(1, 1, figsize=figure_size("figure_7c"))
    plot_scatter_panel(
        ax_single,
        pulloff_err,
        hyst_err,
        "Pull-off force error (%)",
        "Hysteresis error (%)",
        "(c)",
        show_legend=True,
        legend_loc="lower left",
        panel_label_x=0.02,
        panel_label_ha="left",
        show_grid=False,
    )
    ax_single.set_xscale("log")
    ax_single.set_yscale("log")
    x_upper = float(np.percentile(pulloff_err, 95)) * 1.05
    ax_single.set_xlim(1.0e-1, x_upper)
    ax_single.set_ylim(1.0e-1, x_upper)
    shared_ticks = ax_single.get_xticks()
    shared_ticks = shared_ticks[
        (shared_ticks >= 1.0e-1) & (shared_ticks <= x_upper)
    ]
    ax_single.set_yticks(shared_ticks)
    ax_single.set_ylim(1.0e-1, x_upper)
    fig_single.tight_layout()
    output_path = os.path.join("figures", "generated", f"{output_stem}.png")
    save_panel(fig_single, output_path, "figure_7c", bbox_inches="tight")
    plt.close(fig_single)
    print(f"Saved: {output_path}")


panel_fit_results = []
if ARGS.axis_variants_only:
    save_axis_scale_variants()
    sys.exit(0)
if ARGS.log_bin_variants_only:
    save_log_bin_variants()
    sys.exit(0)
if ARGS.relative_frequency_variants_only:
    save_relative_frequency_variants()
    sys.exit(0)
if ARGS.figure_7d_nmae_only:
    save_figure_7d_nmae_variant()
    sys.exit(0)
if ARGS.main_figure_7_variants_only:
    save_relative_frequency_variants()
    save_figure_7c_xy_log_variant()
    save_figure_7d_nmae_variant()
    sys.exit(0)

out_path_2panel = os.path.join('figures', 'generated', 'error_distribution_2panel.png')
save_error_figure(panels[:2], out_path_2panel, figsize=figure_size("0.5x0.5"))

out_path_4panel = os.path.join('figures', 'generated', 'error_distribution_4panel.png')
save_four_panel_figure(out_path_4panel)

out_path = os.path.join('figures', 'generated', 'error_distribution.png')
save_error_figure(panels, out_path, figsize=figure_size("0.5x1.0"), panel_fit_results=panel_fit_results)

diagnostics_path = os.path.join('figures', 'generated', 'error_distribution_fit_metrics.csv')
write_fit_diagnostics(diagnostics_path, panel_fit_results)
print(f"Saved: {diagnostics_path}")
