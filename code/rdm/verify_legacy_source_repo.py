"""Cross-check the older reference bundle against a local Seq2Seq4Adhesion checkout.

Usage: v/Scripts/python.exe -B code/rdm/verify_legacy_source_repo.py --source PATH
Reads both repositories and writes a portable audit record under rdm/studies.
This verifies artifact identity and the validation-history score relation;
it does not infer an unrecorded training command or retrain the model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import joblib


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "rdm/studies/main_v3_R1"
MODEL = "LSTM_unsteady_model0_tabor_concat.h5"
SCALERS = ("scaler_Xseq.pkl", "scaler_Xtab.pkl", "scaler_y.pkl")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Local Seq2Seq4Adhesion checkout")
    args = parser.parse_args()
    source = args.source.resolve()
    matches = {}
    for source_rel, local_rel in [
        (f"SavedModels/{MODEL}", f"results/models/main_model/{MODEL}"),
        *((name, f"results/models/main_model/{name}") for name in SCALERS),
        *((f"MATLAB/Seq2Seq/slice_{i}.csv", f"data/processed/seq2seq/slice_{i}.csv") for i in range(1, 5)),
    ]:
        first = sha(source / source_rel)
        second = sha(ROOT / local_rel)
        if first != second:
            raise ValueError(f"Source artifact differs from DL4Adhesion copy: {source_rel}")
        matches[source_rel] = first

    with h5py.File(source / "SavedModels" / MODEL) as archive:
        model = json.loads(archive.attrs["model_config"])
    inputs = {
        layer["config"]["name"]: layer["config"]["batch_shape"]
        for layer in model["config"]["layers"]
        if layer["class_name"] == "InputLayer"
    }
    if inputs.get("seq_in") != [None, 120, 4] or inputs.get("tabor_in") != [None, 1]:
        raise ValueError("Saved model does not have the expected four-channel input")
    if int(joblib.load(source / "scaler_Xseq.pkl").n_features_in_) != 4:
        raise ValueError("Saved sequence scaler does not fit the four-channel input")
    target_variance = float(joblib.load(source / "scaler_y.pkl").var_[0])

    with (source / "Figures/model_evaluation_results_Tier1D.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 18:
        raise ValueError("Expected 18 archived architecture/conditioning results")
    best = min(rows, key=lambda item: float(item["mse"]))
    if (best["model_number"], best["fusion"]) != ("0", "concat"):
        raise ValueError("Reference model is not the archived grid's minimum-MSE row")
    evaluation = json.loads((STUDY / "legacy-split-evaluation.json").read_text(encoding="utf-8"))
    first = evaluation["branches"]["training_script_test_first"]
    second = evaluation["branches"]["pareto_script_test_second"]
    if abs(float(best["mse"]) - second["signed_log_mse_over_all_points"]) > 1e-8:
        raise ValueError("Archived result row does not match reevaluation of second subset")
    if abs(float(best["mae"]) - second["signed_log_mae_over_all_points"]) > 1e-8:
        raise ValueError("Archived result row's MAE differs from second subset")

    history = json.loads((source / "Figures/training_history_model0_concat.json").read_text(encoding="utf-8"))
    min_val_scaled = min(history["val_loss"])
    second_scaled = second["signed_log_mse_over_all_points"] / target_variance
    first_scaled = first["signed_log_mse_over_all_points"] / target_variance
    if abs(min_val_scaled - second_scaled) > 1e-8:
        raise ValueError("Minimum archived validation loss does not match second subset")
    report = {
        "status": "pass",
        "source_repository": "Seq2Seq4Adhesion (local checkout; absolute path omitted)",
        "matching_artifact_sha256": matches,
        "source_record_sha256": {
            name: sha(source / name)
            for name in (
                "main_comparison_Tier1_D.py",
                "pareto.py",
                "Figures/model_evaluation_results_Tier1D.csv",
                "Figures/training_history_model0_concat.json",
            )
        },
        "model_inputs": inputs,
        "archived_result_rows": len(rows),
        "minimum_mse_model": {key: best[key] for key in ("model_number", "fusion", "mse", "mae")},
        "target_scaler_variance": target_variance,
        "history_epochs": len(history["val_loss"]),
        "minimum_validation_loss_scaled": min_val_scaled,
        "second_subset_mse_scaled": second_scaled,
        "first_subset_mse_scaled": first_scaled,
        "minimum_validation_loss_matches_second_subset": True,
        "limitation": "The exact command/environment that wrote the checkpoint is not archived; the checkpoint, scaler, history, and result row are mutually consistent with second-subset validation.",
    }
    output = STUDY / "legacy-source-provenance.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("matching_artifact_sha256", "source_record_sha256")}, indent=2))


if __name__ == "__main__":
    main()
