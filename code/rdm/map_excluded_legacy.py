"""Check whether excluded native source MAT files occur in legacy CSV rows.

Matches phase-resampled time and prescribed indentation, using source hashes
as stable IDs. Corrupt or unresolved source files are reported, not guessed.
No MATLAB code or raw MAT file is copied into the study report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "rdm/studies/main_v3_R1"
ATOL = 1e-7


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def phase_resample(vector: np.ndarray, intervals: list[int]) -> np.ndarray:
    a, b, c = intervals
    bounds = [(0, a, 50), (a, a + b - 1, 20), (a + b - 1, a + b + c - 2, 50)]
    parts = []
    for start, stop, count in bounds:
        indices = np.arange(start, stop)
        grid = np.linspace(start, stop - 1, count)
        parts.append(CubicSpline(indices, vector[start:stop])(grid))
    return np.concatenate(parts)


def main() -> None:
    csvdir = ROOT / "data/processed/seq2seq"
    time = np.loadtxt(csvdir / "slice_1.csv", delimiter=",")
    indentation = np.loadtxt(csvdir / "slice_2.csv", delimiter=",")
    mu = np.loadtxt(csvdir / "slice_4.csv", delimiter=",", usecols=(0,))
    excluded = json.loads((ROOT / "results/revision/R1/data/excluded.json").read_text(encoding="utf-8"))
    report = []
    for item in excluded:
        path = Path(item["source"])
        raw_hash = sha(path)
        record = {"source_id": raw_hash[:24], "raw_sha256": raw_hash, "reason": item["reason"]}
        data = loadmat(path, simplify_cells=True, variable_names=["inputs", "viscoresults"])
        inp = data["inputs"]
        prot = inp["prot"]
        record["mu"] = float(inp["mu"])
        record["reported_peak_indentation"] = float(prot["alphaload"])
        intervals = [int(np.floor(inp[f"intervals{i}"])) for i in (1, 2, 3)]
        native_time = np.asarray(inp["param"]["time"], dtype=float).reshape(-1)
        if len(native_time) != sum(intervals) - 2 or not np.isfinite(native_time).all() or np.any(np.diff(native_time) <= 0):
            record["match_status"] = "native_grid_invalid_no_curve_match"
            report.append(record)
            continue
        a, b, _ = intervals
        knots_t = native_time[[0, a - 1, a + b - 2, -1]]
        knots_x = [prot["alpha0"], prot["alphaload"], prot["alphaload"], prot["alphaunload"]]
        prescribed = np.interp(native_time, knots_t, knots_x)
        sampled_time = phase_resample(native_time, intervals)
        sampled_x = phase_resample(prescribed, intervals)
        candidates = np.flatnonzero(np.abs(mu - float(inp["mu"])) <= ATOL)
        candidates = candidates[np.abs(time[candidates, -1] - sampled_time[-1]) <= ATOL]
        matches = [
            int(index) for index in candidates
            if np.allclose(time[index], sampled_time, rtol=0, atol=ATOL)
            and np.allclose(indentation[index], sampled_x, rtol=0, atol=ATOL)
        ]
        record["matching_legacy_rows_zero_based"] = matches
        record["match_status"] = "unique_curve_match" if len(matches) == 1 else "no_curve_match" if not matches else "ambiguous_curve_match"
        report.append(record)
    result = {
        "scope": "Excluded native MAT source identities compared with legacy CSV trajectories",
        "matching_tolerance_abs": ATOL,
        "excluded_sources": len(report),
        "unique_curve_matches": sum(item["match_status"] == "unique_curve_match" for item in report),
        "records": report,
    }
    (STUDY / "legacy-excluded-source-mapping.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
