"""Check fields and basic array integrity of every frozen R1 native-cache NPZ.

This inspects the derived cache. It does not certify its source MAT files or
derive spatial traction/contact-radius fields, which were not cached.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/revision/R1/data"
STUDY = ROOT / "rdm/studies/main_v3_R1"
EXPECTED = {"metadata", "t", "x", "w", "intervals", "fms90", "fms120", "fms150"}


def main() -> None:
    manifest = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    records = {entry["cache"]: entry for entry in manifest["records"]}
    cache = DATA / "native"
    files = sorted(cache.glob("*.npz"))
    errors = []
    field_sets = Counter()
    complete = 0
    incomplete = 0
    native_lengths = []
    observed_lengths = []
    masked_nodes = Counter()
    source_ids = set()
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as archive:
                fields = set(archive.files)
                field_sets[tuple(sorted(fields))] += 1
                if fields != EXPECTED:
                    raise ValueError("unexpected keys")
                meta = json.loads(str(archive["metadata"]))["meta"]
                t, x, w = archive["t"], archive["x"], archive["w"]
                intervals = archive["intervals"]
                if not (len(t) == len(x) == sum(intervals) - 2 and 0 < len(w) <= len(t)):
                    raise ValueError("native array lengths disagree")
                if not (np.isfinite(t).all() and np.isfinite(x).all() and np.isfinite(w).all() and np.all(np.diff(t) > 0)):
                    raise ValueError("nonfinite or nonmonotonic native trajectory")
                for resolution in (90, 120, 150):
                    array = archive[f"fms{resolution}"]
                    if array.shape != (resolution, 4) or not np.isfinite(array).all():
                        raise ValueError(f"invalid fms{resolution} array")
                    mask = array[:, 3]
                    if not np.isin(mask, (0, 1)).all() or np.any(array[mask == 0, 2] != 0):
                        raise ValueError(f"invalid fms{resolution} observation mask")
                    if not np.all(np.diff(array[:, 0]) > 0):
                        raise ValueError(f"nonmonotonic fms{resolution} time")
                    masked_nodes[str(resolution)] += int(np.count_nonzero(mask == 0))
                record = records.get(path.name)
                if record is None or meta["source_id"] != record["source_id"] or len(w) != record["observed_count"]:
                    raise ValueError("cache identity disagrees with manifest")
                if meta["source_id"] in source_ids:
                    raise ValueError("duplicate source identifier")
                source_ids.add(meta["source_id"])
                native_lengths.append(len(t))
                observed_lengths.append(len(w))
                if len(w) == len(t):
                    complete += 1
                else:
                    incomplete += 1
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append({"cache": path.name, "issue": f"{type(exc).__name__}: {exc}"})
    missing = sorted(set(records) - {path.name for path in files})
    unexpected = sorted({path.name for path in files} - set(records))
    report = {
        "scope": "All local derived NPZ files in results/revision/R1/data/native",
        "files_seen": len(files),
        "manifest_eligible_count": manifest["eligible_count"],
        "manifest_record_count": len(records),
        "complete_force_trajectories": complete,
        "incomplete_force_trajectories": incomplete,
        "native_grid_length_range": [min(native_lengths), max(native_lengths)] if native_lengths else None,
        "observed_force_length_range": [min(observed_lengths), max(observed_lengths)] if observed_lengths else None,
        "masked_fms_nodes": dict(masked_nodes),
        "field_sets": [{"fields": list(fields), "count": count} for fields, count in field_sets.items()],
        "missing_cache_files": missing,
        "unexpected_cache_files": unexpected,
        "errors": errors,
        "spatial_traction_in_cache": False,
        "contact_radius_in_cache": False,
        "status": "pass" if len(files) == manifest["eligible_count"] == len(records) and not (missing or unexpected or errors) else "fail",
    }
    (STUDY / "native-cache-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("field_sets", "errors", "missing_cache_files", "unexpected_cache_files")}, indent=2))
    if report["status"] != "pass":
        raise SystemExit("Native cache validation failed; inspect native-cache-audit.json")


if __name__ == "__main__":
    main()
