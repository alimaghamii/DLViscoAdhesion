# Quality and release blockers

The deterministic file audit currently confirms that every active manuscript figure reference resolves and has a candidate route, and that all 9 active tables are indexed. It verifies file hashes, not scientific values. The audit can be rerun with `code/rdm/audit_study.py`.

| Priority | Finding | Closure evidence |
| --- | --- | --- |
| Human review pending | The project owner confirmed redistribution rights for the selected legacy CSVs, native derived trajectories, and trained weights on 2026-10-01. The restored `data.rar` integrity passed, but the archive itself is omitted from the curated package. | Final collaborator/institutional rights and attribution review under the DMP release gate. |
| Documented limitation | The 12,450 legacy rows and 12,446 native eligible records have a partial identity crosswalk. The historically filtered legacy and native sets share 12,444 identities; two legacy rows lack a verified raw source, and one native eligible source has no legacy row. 2,802 shared partial-force rows have differing force values. | Publish `legacy-native-crosswalk.csv`, its summary, and `legacy-excluded-source-mapping.json`; keep both datasets distinct in release metadata. No unsupported source assignment. |
| Documented limitation | The older bundle's paper MSE/MAE match the archived Config D validation subset and its saved minimum validation loss; `pareto.py` calls that subset test. | Disclose validation provenance and the independently evaluated first-subset score in release metadata. The exact training command is not archived. See `legacy-split-evaluation.json` and `legacy-source-provenance.json`. |
| Verified route | Paper XGBoost table is from a separate 16-grid; selected rows and continued M1 comparison match the fixed text. The 120 selected model files match the originals and load with the recorded dimensions. | `XGBOOST_PROVENANCE.md`, `fixed-split-verification.json`, and `xgboost-model-audit.json`; weights are staged in the local Zenodo candidate. |
| Release block | Figure/table producer routes are mostly candidates. | Clean reruns in scratch output and value-level comparisons. |
| Human review pending | MIT for project-owned Python and CC BY 4.0 for curated data/model weights were selected by the owner. Third-party attribution, backup/restore, extraction check, and required reviews remain open. | Signed records using protocol Sections 15–17. |
| Packaging | Standalone processed CSVs and main model are Git ignored. The tracked `data.rar` carries identical legacy CSV/HDF5 data, but no MAT cache or checkpoint. | Curated manifest, model/data deposit, independent extraction check. |
| Packaging | Sidecars include personal paths and dirty-tree notes. | Public portable provenance derived from hashes and controlled paths; retain internal originals. |
| Packaging | Tracked R1 JSON, metadata inside all native NPZ caches, a review note, and code defaults reveal private storage/worktree paths. | Public-safe derivatives or reviewed path defaults in a clean export; inspect history before making the repository public. |
| Packaging | Fixed manuscript states code/data are openly shared and has different funding wording. | Public release metadata accurately states availability and includes required REAL ADHERE EU text/emblem where supported; paper itself remains fixed. |

See `release-readiness.yaml` for the gate state. Do not change a check to `pass` based only on this checklist.
