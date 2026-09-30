"""Evaluate the saved legacy reference model on both named 10% subsets.

This reproduces the Pareto script's CSV reading, filters, features, and fitted
scalers without running the full 18-model plot script or writing model files.
It cannot prove which branch produced a historical published score.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/seq2seq"
MODEL = ROOT / "results/models/main_model"
STUDY = ROOT / "rdm/studies/main_v3_R1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def symlog(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log10(1 + np.abs(values))


def main() -> None:
    time, displacement, force, tabor = [
        np.loadtxt(DATA / f"slice_{i}.csv", delimiter=",", skiprows=1)
        for i in range(1, 5)
    ]
    remove = np.any(time > 300, axis=1) | np.any(displacement > 200, axis=1)
    time, displacement, force, tabor = [array[~remove] for array in (time, displacement, force, tabor)]
    if len(time) != 12446:
        raise ValueError(f"Unexpected filtered legacy population: {len(time)}")
    n, steps = time.shape
    if steps != 120:
        raise ValueError("Expected 120 FMS steps")
    dt = np.diff(time, axis=1)
    dt = np.where(dt == 0, 1e-9, dt)
    v = np.zeros_like(displacement, dtype=np.float32)
    v[:, 1:] = np.diff(displacement, axis=1) / dt
    v[:, 0] = v[:, 1]
    dv = np.diff(v, axis=1)
    threshold = np.std(dv, axis=1, keepdims=True)
    edge = np.zeros_like(v, dtype=np.float32)
    edge[:, 1:] = (np.abs(dv) > threshold) & (threshold > 0)
    edge[:, 0] = edge[:, 1]
    sequence = np.stack((symlog(symlog(time)), symlog(displacement), v, edge), axis=-1)
    tab = symlog(tabor).mean(axis=1, keepdims=True)
    target = symlog(force)
    all_ids = np.arange(n)
    train, remaining = train_test_split(all_ids, test_size=.2, random_state=42)
    first, second = train_test_split(remaining, test_size=.5, random_state=42)
    audit = json.loads((ROOT / "results/revision/R1/legacy_audit.json").read_text(encoding="utf-8"))
    # The archival audit uses original CSV row numbers, which are not contiguous
    # after the first numeric row is skipped and three outliers are removed.
    original_rows = np.arange(1, len(remove) + 1)[~remove]
    if set(original_rows[first]) != set(audit["training_script"]["test"]):
        raise ValueError("First legacy subset differs from the archived training test definition")
    if set(original_rows[second]) != set(audit["pareto_script"]["test"]):
        raise ValueError("Second legacy subset differs from the archived Pareto test definition")
    scalers = [joblib.load(MODEL / name) for name in ("scaler_Xseq.pkl", "scaler_Xtab.pkl", "scaler_y.pkl")]
    model = load_model(MODEL / "LSTM_unsteady_model0_tabor_concat.h5", compile=False)
    out = {}
    for name, indices in (("training_script_test_first", first), ("pareto_script_test_second", second)):
        seq = scalers[0].transform(sequence[indices].reshape(-1, 4)).reshape(len(indices), steps, 4)
        tab_scaled = scalers[1].transform(tab[indices])
        prediction_scaled = model.predict([seq, tab_scaled], batch_size=64, verbose=0)
        prediction = scalers[2].inverse_transform(prediction_scaled.reshape(-1, 1)).reshape(len(indices), steps)
        per_case = np.mean((prediction - target[indices]) ** 2, axis=1)
        per_case_mae = np.mean(np.abs(prediction - target[indices]), axis=1)
        out[name] = {
            "cases": len(indices),
            "signed_log_mse_over_all_points": float(np.mean(per_case)),
            "signed_log_mse_population_std_over_trajectories": float(np.std(per_case, ddof=0)),
            "signed_log_mae_over_all_points": float(np.mean(per_case_mae)),
        }
    report = {
        "scope": "Saved legacy H5 reference bundle on two historical 10% CSV subsets; no retraining",
        "numeric_csv_rows_after_skip_and_filter": n,
        "training_rows": len(train),
        "label_relation": "training_script.validation equals pareto_script.test; training_script.test equals pareto_script.validation",
        "branches": out,
        "paper_reference_values": {"signed_log_mse": 0.0005, "signed_log_mae": 0.0092},
        "branch_matching_paper_display_rounding": [
            name for name, values in out.items()
            if f"{values['signed_log_mse_over_all_points']:.1e}" == "5.0e-04"
            and f"{values['signed_log_mae_over_all_points']:.1e}" == "9.2e-03"
        ],
        "model_sha256": sha(MODEL / "LSTM_unsteady_model0_tabor_concat.h5"),
        "status": "branch_scores_recomputed_but_historical_publication_provenance_unresolved",
    }
    (STUDY / "legacy-split-evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
