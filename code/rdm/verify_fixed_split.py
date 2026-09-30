"""Verify selected XGBoost/M1 evidence on the frozen R1 random test split.

This checks saved predictions and test rows. It does not retrain either model
or resolve the legacy CSV training/validation/test naming ambiguity.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "rdm/studies/main_v3_R1"
XGB = STUDY / "evidence/xgboost_grid16"
M1 = ROOT / "results/revision/R1_continue600/jobs/M1-concat_N120_random_full_s1337"
DATA = ROOT / "results/revision/R1/data"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def symlog(array: np.ndarray) -> np.ndarray:
    return np.sign(array) * np.log10(1 + np.abs(array))


def run_metrics(folder: Path, records: list[dict], test_ids: set[str], fms: np.ndarray) -> dict:
    with np.load(folder / "test_predictions.npz", allow_pickle=False) as archive:
        indices = archive["indices"].astype(int)
        prediction = archive["w"]
    with (folder / "test_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [records[i]["source_id"] for i in indices]
    if len(ids) != 1245 or len(set(ids)) != len(ids) or set(ids) != test_ids:
        raise ValueError("Saved predictions do not use exactly the frozen R1 test source IDs")
    if [row["source_id"] for row in rows] != ids:
        raise ValueError("Test metrics rows are not aligned to saved predictions")
    if prediction.shape != (len(indices), 120):
        raise ValueError("Unexpected prediction shape")
    reference = fms[indices]
    mask = reference[:, :, 3].astype(bool)
    error = (symlog(prediction) - symlog(reference[:, :, 2])) ** 2
    mse = np.sum(error * mask, axis=1) / np.sum(mask, axis=1)
    archived = np.asarray([float(row["fms_symlog_mse"]) for row in rows])
    if not np.allclose(mse, archived, rtol=1e-6, atol=1e-9):
        raise ValueError("Recomputed FMS signed-log MSE disagrees with per-case CSV")
    summary = {}
    for name in ("fms_symlog_mse", "po_pct", "hysteresis_pct", "po_time_pct"):
        values = [float(row[name]) for row in rows if row[name] and row[name].lower() != "nan"]
        summary[name] = {"count": len(values), "mean": statistics.mean(values), "population_std": statistics.pstdev(values)}
    return {
        "test_source_ids_match_frozen_split": True,
        "prediction_rows_match_metric_rows": True,
        "per_case_fms_mse_recomputed": True,
        "fms_mse_max_abs_difference": float(np.max(np.abs(mse - archived))),
        "summary": summary,
        "evidence_sha256": {
            "test_predictions.npz": sha(folder / "test_predictions.npz"),
            "test_metrics.csv": sha(folder / "test_metrics.csv"),
        },
    }


def main() -> None:
    manifest = read(DATA / "dataset.json")
    split = read(DATA / "split_manifest.json")
    selection = read(XGB / "selection.json")
    grid = read(XGB / "grid_results.json")
    complete = read(XGB / "COMPLETE.json")
    config = read(XGB / "selected_config.json")
    if not (manifest["dataset_id"] == split["dataset_id"] == complete["dataset_id"]):
        raise ValueError("Dataset identity differs across archived records")
    if len(grid) != selection["grid_size"] or len(grid) != complete["grid_size"] or len(grid) != 16:
        raise ValueError("The archived XGBoost search is not a complete 16-configuration grid")
    if sorted(row["index"] for row in grid) != list(range(16)):
        raise ValueError("XGBoost grid configuration indices are incomplete or repeated")
    winner = min(grid, key=lambda row: row["validation_mse"])
    if winner["index"] != selection["selected_index"] or selection["selected_index"] != 9:
        raise ValueError("Selected XGBoost configuration differs from minimum validation MSE")
    if config["config"] != selection["selected_config"] or config["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("Selected XGBoost config or source dataset identity differs")
    with np.load(DATA / "fms.npz", allow_pickle=False) as archive:
        fms = archive["fms120"]
    test_ids = set(split["sets"]["random"]["test"])
    xgb = run_metrics(XGB, manifest["records"], test_ids, fms)
    m1 = run_metrics(M1, manifest["records"], test_ids, fms)
    m1_complete = read(M1 / "complete.json")
    for name, expected_hash in m1_complete["hashes"].items():
        if sha(M1 / name) != expected_hash:
            raise ValueError(f"Continued M1 artifact differs from its completion manifest: {name}")
    expected = {
        "fms_symlog_mse": (4.676, 13.918, 1000, 3),
        "po_pct": (13.96, 22.09, 1, 2),
        "hysteresis_pct": (3.13, 7.85, 1, 2),
        "po_time_pct": (2.84, 4.30, 1, 2),
    }
    for name, (mean, std, scale, places) in expected.items():
        actual = xgb["summary"][name]
        if round(actual["mean"] * scale, places) != mean or round(actual["population_std"] * scale, places) != std:
            raise ValueError(f"XGBoost {name} does not round to the manuscript table")
    if round(m1["summary"]["fms_symlog_mse"]["mean"] * 1000, 3) != 0.540:
        raise ValueError("M1 matched-run force MSE does not round to the manuscript text")
    if round(m1["summary"]["fms_symlog_mse"]["population_std"] * 1000, 3) != 1.022:
        raise ValueError("M1 matched-run force MSE standard deviation differs from manuscript text")
    report = {
        "scope": "Saved XGBoost grid16 and continued M1, R1 random split; no retraining",
        "dataset_id": manifest["dataset_id"],
        "eligible_records": len(manifest["records"]),
        "random_split_counts": {part: len(ids) for part, ids in split["sets"]["random"].items()},
        "xgboost_grid_size": len(grid),
        "xgboost_selected_index": selection["selected_index"],
        "xgboost_selected_config": selection["selected_config"],
        "xgboost_validation_mse": selection["validation_mse"],
        "xgboost": xgb,
        "m1_continued": m1,
        "paper_xgboost_table_rounding_matches": True,
        "paper_m1_force_mse_rounding_matches": True,
        "m1_completion_manifest_hashes_match": True,
        "limits": [
            "Other manuscript figures and legacy model metrics have not been independently reproduced.",
            "The original MAT-to-legacy-CSV row crosswalk and historical validation/test label issue remain unresolved.",
            "The selected XGBoost weights are copied to a local Git-ignored model folder; their release and the fitted scaler bundle remain pending.",
        ],
    }
    output = STUDY / "fixed-split-verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("xgboost", "m1_continued")}, indent=2))
    print("XGBoost FMS MSE:", xgb["summary"]["fms_symlog_mse"])
    print("M1 FMS MSE:", m1["summary"]["fms_symlog_mse"])


if __name__ == "__main__":
    main()
