"""Map legacy CSV row numbers to frozen R1 native source IDs by trajectory data.

Uses the four legacy numeric CSV slices and native FMS120 arrays. A match
requires time, indentation, and Tabor parameter to agree within 1e-7;
observed force is checked separately. Does not use filenames or row order.
Outputs a portable crosswalk with stable source IDs and no private paths.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/seq2seq"
NATIVE = ROOT / "results/revision/R1/data/native"
STUDY = ROOT / "rdm/studies/main_v3_R1"
ATOL = 1e-7


def main() -> None:
    slices = [np.loadtxt(DATA / f"slice_{index}.csv", delimiter=",") for index in range(1, 5)]
    time, indentation, force, tabor = slices
    if not all(array.shape == (12450, 120) for array in slices):
        raise ValueError("Unexpected legacy CSV shape")
    mu = tabor.mean(axis=1)
    if not np.allclose(tabor, mu[:, None], rtol=0, atol=ATOL):
        raise ValueError("Legacy Tabor parameter is not constant within each row")
    mu_order = np.argsort(mu)
    sorted_mu = mu[mu_order]
    time_end = time[:, -1]
    peak = indentation.max(axis=1)
    manifest = json.loads((ROOT / "results/revision/R1/data/dataset.json").read_text(encoding="utf-8"))
    crosswalk = []
    unmatched_native = []
    ambiguous_native = []
    largest_force_difference = 0.0
    matched_legacy = set()
    force_exact_count = 0
    force_changed_count = 0
    complete_force_changed_count = 0

    for record in manifest["records"]:
        with np.load(NATIVE / record["cache"], allow_pickle=False) as archive:
            fms = archive["fms120"]
        rmu = float(record["mu"])
        left = np.searchsorted(sorted_mu, rmu - ATOL, side="left")
        right = np.searchsorted(sorted_mu, rmu + ATOL, side="right")
        candidates = mu_order[left:right]
        candidates = candidates[np.abs(time_end[candidates] - fms[-1, 0]) <= ATOL]
        candidates = candidates[np.abs(peak[candidates] - np.max(fms[:, 1])) <= ATOL]
        candidates = [
            int(index) for index in candidates
            if np.allclose(time[index], fms[:, 0], rtol=0, atol=ATOL)
            and np.allclose(indentation[index], fms[:, 1], rtol=0, atol=ATOL)
        ]
        if len(candidates) == 0:
            unmatched_native.append(record["source_id"])
            continue
        if len(candidates) > 1:
            ambiguous_native.append({"source_id": record["source_id"], "candidate_rows_zero_based": candidates})
            continue
        row = candidates[0]
        mask = fms[:, 3].astype(bool)
        force_error = float(np.max(np.abs(force[row, mask] - fms[mask, 2])))
        largest_force_difference = max(largest_force_difference, force_error)
        if force_error <= ATOL:
            force_exact_count += 1
        else:
            force_changed_count += 1
            if np.all(mask):
                complete_force_changed_count += 1
        crosswalk.append({
            "legacy_row_zero_based": row,
            "source_id": record["source_id"],
            "cache": record["cache"],
            "observed_force_nodes": int(np.count_nonzero(mask)),
            "max_observed_force_abs_difference": f"{force_error:.9g}",
        })
        matched_legacy.add(row)

    crosswalk.sort(key=lambda item: item["legacy_row_zero_based"])
    if len(crosswalk) != len(matched_legacy):
        raise ValueError("Multiple native sources mapped to one legacy row")
    remaining = sorted(set(range(len(mu))) - matched_legacy)
    excluded_by_legacy_rule = [
        int(index) for index in np.where((time > 300).any(axis=1) | (indentation > 200).any(axis=1))[0]
    ]
    historical_retained = set(range(1, len(mu))) - set(excluded_by_legacy_rule)
    summary = {
        "scope": "Legacy 120-step CSV to eligible native R1 FMS120; trajectory matching, no row-order assumption",
        "matching_tolerance_abs": ATOL,
        "legacy_rows": len(mu),
        "native_eligible_records": len(manifest["records"]),
        "unique_matched_rows": len(crosswalk),
        "unmatched_legacy_rows_zero_based": remaining,
        "unmatched_native_source_ids": unmatched_native,
        "ambiguous_native": ambiguous_native,
        "legacy_rows_excluded_by_original_outlier_rule_zero_based": excluded_by_legacy_rule,
        "historical_skip_first_then_filter_rows": len(historical_retained),
        "historical_retained_matching_native_eligible": len(historical_retained & matched_legacy),
        "historical_retained_not_in_native_eligible_zero_based": sorted(historical_retained - matched_legacy),
        "native_eligible_not_in_historical_retained_source_ids": [
            item["source_id"] for item in crosswalk if item["legacy_row_zero_based"] not in historical_retained
        ] + unmatched_native,
        "historical_first_row_skip_source_id": next((item["source_id"] for item in crosswalk if item["legacy_row_zero_based"] == 0), None),
        "largest_observed_force_abs_difference": largest_force_difference,
        "force_agrees_within_tolerance": force_exact_count,
        "force_differs_on_observed_nodes": force_changed_count,
        "complete_force_rows_with_difference": complete_force_changed_count,
        "status": "pass_complete_eligible_mapping" if len(crosswalk) == len(manifest["records"]) and not (unmatched_native or ambiguous_native) else "partial_mapping",
    }
    output_csv = STUDY / "legacy-native-crosswalk.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(crosswalk[0]))
        writer.writeheader()
        writer.writerows(crosswalk)
    (STUDY / "legacy-native-crosswalk-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
