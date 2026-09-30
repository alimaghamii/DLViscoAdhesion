"""Independent Table 2 checker.

This script rebuilds the Table 2 quartile statistics from the stored data,
saved model, and saved scalers. It intentionally does not import any project
helper modules or the existing plotting/table-generation scripts.

Outputs:
  - results/metrics/table2_check.csv
  - results/metrics/table2_check_comparison.csv
  - results/metrics/table2_check_rows.tex
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed" / "seq2seq"
MAIN_MODEL_DIR = ROOT / "results" / "models" / "main_model"
MODEL_PATH = MAIN_MODEL_DIR / "LSTM_unsteady_model0_tabor_concat.h5"
SCALER_XSEQ = MAIN_MODEL_DIR / "scaler_Xseq.pkl"
SCALER_XTAB = MAIN_MODEL_DIR / "scaler_Xtab.pkl"
SCALER_Y = MAIN_MODEL_DIR / "scaler_y.pkl"
MAIN_TEX = ROOT / "main_v2.tex"
OUT_DIR = ROOT / "results" / "metrics"

NP_SEG1 = 50
NP_SEG2 = 20
NP_SEG3 = 50
EXCLUDED_ORIGINAL_INDICES = np.array([11701], dtype=int)
EPS_FORCE = 1.0e-9
EPS_TIME = 1.0e-12


def sym_log(values: np.ndarray) -> np.ndarray:
    """Symmetric base-10 log transform used for signed force-like data."""
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def inverse_sym_log(values: np.ndarray) -> np.ndarray:
    """Inverse of sym_log."""
    return np.sign(values) * (np.power(10.0, np.abs(values)) - 1.0)


def causal_velocity(time_raw: np.ndarray, disp_raw: np.ndarray) -> np.ndarray:
    """Causal finite-difference velocity, with the first value copied forward."""
    velocity = np.zeros_like(disp_raw, dtype=np.float32)
    for i in range(disp_raw.shape[0]):
        dt = np.diff(time_raw[i])
        dt = np.where(dt == 0.0, 1.0e-9, dt)
        dx = np.diff(disp_raw[i])
        vi = np.zeros(disp_raw.shape[1], dtype=np.float32)
        vi[1:] = dx / dt
        vi[0] = vi[1]
        velocity[i] = vi
    return velocity


def edge_from_velocity(velocity: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Mark protocol transition points from unusually large velocity jumps."""
    edge = np.zeros_like(velocity, dtype=np.float32)
    for i in range(velocity.shape[0]):
        dv = np.diff(velocity[i])
        sigma = float(np.std(dv))
        if sigma == 0.0:
            continue
        edge[i, 1:] = (np.abs(dv) > k * sigma).astype(np.float32)
        edge[i, 0] = edge[i, 1]
    return edge


def load_csv_matrix(name: str) -> np.ndarray:
    """Load one numeric slice.

    The existing processed CSVs have no header row, but the saved model/scaler
    artifacts used for the manuscript were generated with the first line
    skipped. Keeping that convention makes this an audit of the published
    Table 2 values rather than a new model-evaluation protocol.
    """
    return np.loadtxt(DATA_DIR / name, delimiter=",", skiprows=1)


def load_and_filter_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    time_raw = load_csv_matrix("slice_1.csv")
    disp_raw = load_csv_matrix("slice_2.csv")
    force_raw = load_csv_matrix("slice_3.csv")
    tabor_raw = load_csv_matrix("slice_4.csv")

    bad = sorted(
        set(np.where((time_raw > 300.0).any(axis=1))[0])
        | set(np.where((disp_raw > 200.0).any(axis=1))[0])
    )
    if bad:
        keep = np.ones(time_raw.shape[0], dtype=bool)
        keep[bad] = False
        time_raw = time_raw[keep]
        disp_raw = disp_raw[keep]
        force_raw = force_raw[keep]
        tabor_raw = tabor_raw[keep]

    return time_raw, disp_raw, force_raw, tabor_raw


def build_features(
    time_raw: np.ndarray, disp_raw: np.ndarray, force_raw: np.ndarray, tabor_raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_feature = sym_log(sym_log(time_raw))
    disp_feature = sym_log(disp_raw)
    velocity_feature = causal_velocity(time_raw, disp_raw)
    edge_feature = edge_from_velocity(velocity_feature)
    tabor_feature = sym_log(tabor_raw).mean(axis=1, keepdims=True)
    target_sym = sym_log(force_raw)[..., None]

    x_seq = np.stack(
        [time_feature, disp_feature, velocity_feature, edge_feature], axis=-1
    ).astype(np.float32)
    return x_seq, tabor_feature.astype(np.float32), target_sym.astype(np.float32)


def test_indices(n_samples: int) -> np.ndarray:
    all_indices = np.arange(n_samples)
    _train, temp = train_test_split(all_indices, test_size=0.2, random_state=42)
    test, _val = train_test_split(temp, test_size=0.5, random_state=42)
    return test[~np.isin(test, EXCLUDED_ORIGINAL_INDICES)]


def hysteresis_area(disp: np.ndarray, force: np.ndarray) -> float:
    return abs(float(np.trapz(force, disp)))


def per_sample_metrics(
    time: np.ndarray,
    disp: np.ndarray,
    force_true: np.ndarray,
    y_true_sym: np.ndarray,
    y_pred_sym: np.ndarray,
) -> pd.DataFrame:
    force_pred = inverse_sym_log(y_pred_sym)
    idx_unload_start = force_true.shape[1] - NP_SEG3

    rows = []
    for i in range(force_true.shape[0]):
        true_sym = y_true_sym[i]
        pred_sym = y_pred_sym[i]
        true_force = force_true[i]
        pred_force = force_pred[i]

        true_idx = idx_unload_start + int(np.argmax(true_force[idx_unload_start:]))
        pred_idx = idx_unload_start + int(np.argmax(pred_force[idx_unload_start:]))

        true_area = hysteresis_area(disp[i], true_force)
        pred_area = hysteresis_area(disp[i], pred_force)

        rows.append(
            {
                "force_mse": float(np.mean((true_sym - pred_sym) ** 2)),
                "pull_off_error_percent": 100.0
                * abs(pred_force[pred_idx] - true_force[true_idx])
                / max(abs(true_force[true_idx]), EPS_FORCE),
                "hysteresis_error_percent": 100.0
                * abs(pred_area - true_area)
                / (abs(true_area) + EPS_FORCE),
                "pull_off_time_error_percent": 100.0
                * abs(time[i, pred_idx] - time[i, true_idx])
                / max(time[i, -1], EPS_TIME),
                "pull_off_time_error_vs_bem_percent": 100.0
                * abs(time[i, pred_idx] - time[i, true_idx])
                / max(abs(time[i, true_idx]), EPS_TIME),
            }
        )

    return pd.DataFrame(rows)


def quartile_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    ordered = metrics.sort_values("force_mse", kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    qsize = n // 4
    labels = ["Q1", "Q2", "Q3", "Q4"]
    summaries = []
    for q, label in enumerate(labels):
        block = ordered.iloc[q * qsize : (q + 1) * qsize]
        summaries.append(
            {
                "quartile": label,
                "n": len(block),
                "force_mse_x1e3_mean": block["force_mse"].mean() * 1.0e3,
                "force_mse_x1e3_std": block["force_mse"].std(ddof=0) * 1.0e3,
                "pull_off_error_percent_mean": block["pull_off_error_percent"].mean(),
                "pull_off_error_percent_std": block["pull_off_error_percent"].std(ddof=0),
                "hysteresis_error_percent_mean": block["hysteresis_error_percent"].mean(),
                "hysteresis_error_percent_std": block["hysteresis_error_percent"].std(ddof=0),
                "pull_off_time_error_percent_mean": block[
                    "pull_off_time_error_percent"
                ].mean(),
                "pull_off_time_error_percent_std": block[
                    "pull_off_time_error_percent"
                ].std(ddof=0),
                "pull_off_time_error_vs_bem_percent_mean": block[
                    "pull_off_time_error_vs_bem_percent"
                ].mean(),
                "pull_off_time_error_vs_bem_percent_std": block[
                    "pull_off_time_error_vs_bem_percent"
                ].std(ddof=0),
            }
        )
    return pd.DataFrame(summaries)


def parse_main_table() -> pd.DataFrame:
    text = MAIN_TEX.read_text(encoding="utf-8")
    pattern = re.compile(
        r"(Q[1-4])\s*&\s*\\?\$?([0-9.]+)\\pm([0-9.]+)\\?\$?\s*&\s*"
        r"\\?\$?([0-9.]+)\\pm([0-9.]+)\\?\$?\s*&\s*"
        r"\\?\$?([0-9.]+)\\pm([0-9.]+)\\?\$?\s*&\s*"
        r"\\?\$?([0-9.]+)\\pm([0-9.]+)\\?\$?"
    )
    rows = []
    for match in pattern.finditer(text):
        vals = [float(v) for v in match.groups()[1:]]
        rows.append(
            {
                "quartile": match.group(1),
                "main_force_mse_x1e3_mean": vals[0],
                "main_force_mse_x1e3_std": vals[1],
                "main_pull_off_error_percent_mean": vals[2],
                "main_pull_off_error_percent_std": vals[3],
                "main_hysteresis_error_percent_mean": vals[4],
                "main_hysteresis_error_percent_std": vals[5],
                "main_pull_off_time_error_percent_mean": vals[6],
                "main_pull_off_time_error_percent_std": vals[7],
            }
        )
    return pd.DataFrame(rows)


def write_latex_rows(summary: pd.DataFrame, path: Path) -> None:
    lines = []
    for row in summary.itertuples(index=False):
        lines.append(
            (
                f"{row.quartile} & "
                f"${row.force_mse_x1e3_mean:.4f}\\pm{row.force_mse_x1e3_std:.4f}$ & "
                f"${row.pull_off_error_percent_mean:.1f}\\pm{row.pull_off_error_percent_std:.1f}$ & "
                f"${row.hysteresis_error_percent_mean:.1f}\\pm{row.hysteresis_error_percent_std:.1f}$ & "
                f"${row.pull_off_time_error_percent_mean:.1f}\\pm{row.pull_off_time_error_percent_std:.1f}$ & "
                f"${row.pull_off_time_error_vs_bem_percent_mean:.1f}\\pm{row.pull_off_time_error_vs_bem_percent_std:.1f}$ \\\\"
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(1337)
    tf.random.set_seed(1337)

    time_raw, disp_raw, force_raw, tabor_raw = load_and_filter_data()
    x_seq, x_tabor, y_sym = build_features(time_raw, disp_raw, force_raw, tabor_raw)
    test = test_indices(x_seq.shape[0])

    scaler_xseq = joblib.load(SCALER_XSEQ)
    scaler_xtab = joblib.load(SCALER_XTAB)
    scaler_y = joblib.load(SCALER_Y)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    x_test = scaler_xseq.transform(x_seq[test].reshape(-1, x_seq.shape[-1])).reshape(
        x_seq[test].shape
    )
    xtab_test = scaler_xtab.transform(x_tabor[test])
    y_pred_scaled = model.predict([x_test, xtab_test], verbose=0, batch_size=128)
    y_pred_sym = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(
        y_pred_scaled.shape
    )

    metrics = per_sample_metrics(
        time_raw[test],
        disp_raw[test],
        force_raw[test],
        y_sym[test].squeeze(-1),
        y_pred_sym.squeeze(-1),
    )
    summary = quartile_summary(metrics)
    summary.to_csv(OUT_DIR / "table2_check.csv", index=False)
    write_latex_rows(summary, OUT_DIR / "table2_check_rows.tex")

    main_table = parse_main_table()
    comparison = summary.merge(main_table, on="quartile", how="left")
    for col in [
        "force_mse_x1e3_mean",
        "force_mse_x1e3_std",
        "pull_off_error_percent_mean",
        "pull_off_error_percent_std",
        "hysteresis_error_percent_mean",
        "hysteresis_error_percent_std",
        "pull_off_time_error_percent_mean",
        "pull_off_time_error_percent_std",
    ]:
        comparison[f"delta_{col}"] = comparison[col] - comparison[f"main_{col}"]
    comparison.to_csv(OUT_DIR / "table2_check_comparison.csv", index=False)

    print(f"Evaluated samples: {len(test)}")
    print(summary.to_string(index=False))
    print("\nDifference from main_v2.tex:")
    delta_cols = ["quartile"] + [c for c in comparison.columns if c.startswith("delta_")]
    print(comparison[delta_cols].to_string(index=False))
    print(f"\nWrote: {OUT_DIR / 'table2_check.csv'}")
    print(f"Wrote: {OUT_DIR / 'table2_check_comparison.csv'}")
    print(f"Wrote: {OUT_DIR / 'table2_check_rows.tex'}")


if __name__ == "__main__":
    main()
