"""Recompute appendix-table metrics from saved predictions, without training.

The four reported quantities use the same FMS definitions as manuscript
Table 2: symlog-force MSE, relative pull-off-force error, relative hysteresis
error, and pull-off-time error relative to the BEM pull-off time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEGMENTS = {90: (37, 16, 37), 120: (50, 20, 50), 150: (62, 26, 62)}
FORCE_EPS = 1.0e-9
TIME_EPS = 1.0e-12
AREA_EPS = 1.0e-8


def symlog(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def table2_metrics(fms: np.ndarray, predicted_force: np.ndarray) -> pd.DataFrame:
    """Return per-trajectory values using the definitions of Table 2."""
    fms = np.asarray(fms)
    predicted_force = np.asarray(predicted_force)
    if fms.ndim != 3 or fms.shape[2] != 4:
        raise ValueError(f"Expected FMS array (samples, steps, 4), got {fms.shape}")
    if predicted_force.shape != fms.shape[:2]:
        raise ValueError("Saved predictions and FMS targets are not aligned")
    if not np.isfinite(predicted_force).all():
        raise ValueError("Saved predictions contain non-finite values")

    n = fms.shape[1]
    unload_start = n - SEGMENTS[n][2]
    rows = []
    for sample, prediction in zip(fms, predicted_force):
        time, displacement, truth, observed = sample.T
        observed = observed.astype(bool)
        unload = observed & (np.arange(n) >= unload_start)
        if observed.sum() < 2 or unload.sum() < 2:
            raise ValueError("Insufficient observed FMS support")

        true_index = np.flatnonzero(unload)[np.argmax(truth[unload])]
        pred_index = np.flatnonzero(unload)[np.argmax(prediction[unload])]
        true_peak = truth[true_index]
        pred_peak = prediction[pred_index]
        force_error = (
            100.0 * abs(pred_peak - true_peak) / abs(true_peak)
            if abs(true_peak) > FORCE_EPS
            else np.nan
        )
        time_error = (
            100.0 * abs(time[pred_index] - time[true_index]) / abs(time[true_index])
            if abs(time[true_index]) > TIME_EPS
            else np.nan
        )

        complete = bool(observed.all())
        true_area = abs(float(np.trapezoid(truth, displacement))) if complete else np.nan
        pred_area = abs(float(np.trapezoid(prediction, displacement))) if complete else np.nan
        hysteresis_error = (
            100.0 * abs(pred_area - true_area) / true_area
            if complete and true_area > AREA_EPS
            else np.nan
        )
        rows.append(
            {
                "force_mse": float(
                    np.mean((symlog(prediction[observed]) - symlog(truth[observed])) ** 2)
                ),
                "pull_off_error_percent": float(force_error),
                "hysteresis_error_percent": float(hysteresis_error),
                "pull_off_time_error_percent": float(time_error),
            }
        )
    return pd.DataFrame(rows)


def load_run(source: Path, fms_all: np.ndarray, run_id: str) -> pd.DataFrame:
    path = source / "jobs" / run_id / "test_predictions.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as saved:
        indices = saved["indices"]
        prediction = saved["w"]
    return table2_metrics(fms_all[indices], prediction)


def trajectory_summary(frame: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {"cases": float(len(frame))}
    for column in frame.columns:
        values = frame[column].dropna().to_numpy()
        out[f"{column}_mean"] = float(np.mean(values))
        out[f"{column}_std"] = float(np.std(values, ddof=0))
        out[f"{column}_count"] = float(len(values))
    return out


def run_id(model: str, *, seed: int = 1337, split: str = "random", ablation: str = "full") -> str:
    return f"{model}_N120_{split}_{ablation}_s{seed}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()

    with np.load(source / "data" / "fms.npz") as saved:
        fms120 = saved["fms120"]

    needed = {
        "M1-s1337": run_id("M1-concat", seed=1337),
        "M1-s1339": run_id("M1-concat", seed=1339),
        "M1-s1341": run_id("M1-concat", seed=1341),
        "M4-s1337": run_id("M4-concat", seed=1337),
        "M4-s1339": run_id("M4-concat", seed=1339),
        "M4-s1341": run_id("M4-concat", seed=1341),
        "XGBoost": run_id("XGBoost"),
        "No edge": run_id("M1-concat", ablation="no_edge"),
        "B2": run_id("M1-concat", split="B2"),
        "B1": run_id("M1-concat", split="B1"),
    }
    frames = {label: load_run(source, fms120, identifier) for label, identifier in needed.items()}

    rows = []
    for label, frame in frames.items():
        rows.append({"group": "trajectory", "entry": label, **trajectory_summary(frame)})

    metric_columns = list(next(iter(frames.values())).columns)
    for model in ("M1", "M4"):
        seed_means = pd.DataFrame(
            [frames[f"{model}-s{seed}"].mean(numeric_only=True) for seed in (1337, 1339, 1341)]
        )
        row: dict[str, float | str] = {"group": "seed", "entry": model}
        for column in metric_columns:
            row[f"{column}_mean"] = float(seed_means[column].mean())
            row[f"{column}_std"] = float(seed_means[column].std(ddof=1))
            row[f"{column}_count"] = 3.0
        rows.append(row)

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(output.to_string(index=False))
    print(f"\nWrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
