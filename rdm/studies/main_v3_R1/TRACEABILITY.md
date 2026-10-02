# Study evidence and traceability

`main_v3_R1` is the historical study identifier used in these records. The published manuscript is [`main_R1.tex` in the Zenodo deposit](https://doi.org/10.5281/zenodo.23086527), with a compiled PDF and figure exports. The [paper is also on arXiv](https://arxiv.org/abs/2607.19060).

| Evidence | What it establishes |
| --- | --- |
| `figure-register.json`, `table-register.json`, `routes.json` | Each indexed manuscript display, associated files and hashes, and a candidate Python producer route. A candidate route is not a clean figure rerun. |
| `legacy-native-crosswalk.csv`, `legacy-native-crosswalk-summary.json` | Stable source-identity mapping, exceptions, and differences between legacy and native force products. |
| `legacy-split-evaluation.json`, `legacy-source-provenance.json` | Scores of the older M1 checkpoint on both historical 1,245-row subsets and the validation/test naming conflict. |
| `fixed-split-verification.json`, `XGBOOST_PROVENANCE.md` | Frozen native test identities, selected 16-configuration XGBoost grid, saved predictions, and the distinct continued M1 comparison. |
| `MODEL_CARD.md`, `NATIVE_DATA.md`, `QUALITY.md` | Checkpoint scope, derived data fields, verified facts, and known limits. |
| `SOURCE_TO_RELEASE_SHA256.csv`, `MANIFEST_SHA256.txt` at repository root | Code release file lineage and byte-integrity checks. The Zenodo archive has its own manifest. |

The four legacy CSV slices contain 12,450 numeric rows. The later native manifest has 12,446 eligible records after five source exclusions from 12,451 MAT identities. The source-hash crosswalk identifies 12,445 legacy rows with eligible native sources and three more with excluded sources; two legacy rows have no verified source match, while one eligible native source has no legacy row. The historically filtered legacy and native eligible sets share 12,444 source identities. Their force arrays differ in some shared partial-force cases. These products should be labeled separately in analysis.

The older M1 `.h5` and the later continued M1 `.keras` are distinct model artifacts. The older paper MSE/MAE match the archived Config D validation subset, which the Pareto script labels test. The XGBoost table instead traces to a separate 16-configuration grid and the frozen native test split; the exploratory 8-configuration R1 campaign is a different experiment. See the named evidence records before assigning a metric to a checkpoint or split.

The register's producer assignments are historical route hypotheses where no completed rerun is documented. The published Zenodo archive provides the manuscript, figure exports, data, weights, and hashes; it does not by itself certify independent regeneration of every plotted value.
