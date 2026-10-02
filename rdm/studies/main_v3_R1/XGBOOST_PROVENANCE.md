# Provenance of the fixed XGBoost table

The paper's Table `tab:r1_xgboost` comes from a separate **16-configuration** grid, not from the general R1 campaign's 8-configuration/1,500-tree search. The manuscript itself names the archived `XGBoost_grid16` selection and `config_09/test_metrics.csv` in a source comment. The grid evidence was copied into `evidence/xgboost_grid16/` without the private absolute path in its original grid-spec file. Exact historical source snapshots are in `code/historical_xgb_grid16/`.

The grid has two levels each of `n_estimators` (100, 300), depth (6, 3), learning rate (0.3, 0.05), and minimum child weight (1, 10). Its 16 validation results select zero-based `config_09`: 300 trees, depth 6, learning rate 0.3, minimum child weight 10, validation FMS signed-log MSE `0.004219591301428323`. No early stopping was used. The selected model was evaluated once on the frozen random test split of 1,245 source IDs from dataset identity `048d71a656047086adaa78ce30b01934be65ac7fa28485240b4cd6c8a306e503`.

`code/rdm/verify_fixed_split.py` independently recalculates each saved prediction's FMS signed-log MSE from `results/revision/R1/data/fms.npz`, checks exact test source-ID membership and row order, and aggregates the selected test CSV. It also checks the continued M1-concat seed-1337 run used for the manuscript's matched-model comparison. Its result is `fixed-split-verification.json`.

| Metric | XGBoost mean ± population SD | Cases |
| --- | ---: | ---: |
| FMS signed-log force MSE | 0.0046759685 ± 0.0139177437 | 1,245 |
| Pull-off force error (%) | 13.9551 ± 22.0921 | 1,245 |
| Hysteresis error (%) | 3.1258 ± 7.8540 | 935 |
| Pull-off time error (%) | 2.8370 ± 4.2984 | 1,245 |

These round to the four values in the fixed paper table. The separate continued M1-concat seed-1337 run in `results/revision/R1_continue600/jobs/M1-concat_N120_random_full_s1337/` gives FMS signed-log MSE `0.0005403380 ± 0.0010222014` over the same 1,245 test identities, matching the text's `0.540 ± 1.022` in units of `10^-3`. Its `best.keras` and scaler bundle are **different artifacts** from the older `results/models/main_model/` reference bundle. Do not substitute one for the other in a figure or metric route.

The evidence bundle includes the selected test predictions, per-trajectory metrics, 16-grid results, selection, and configuration summaries. The 120 selected `.ubj` models are published in the [Zenodo data/model record](https://doi.org/10.5281/zenodo.23086527) under `results/models/xgboost_grid16_config09/`. `xgboost-model-audit.json` records their hashes, confirms byte identity with the original archived models, and checks that each loads with 481 input features and 300 boosting rounds. The archived script fits its feature and target scalers from the frozen training partition at runtime. The release includes `scalers.joblib`, exported by that same fitting function from the frozen 9,956-case training split, and `scaler-verification.json`. Three target models (0, 60, and 119) reproduced their saved test predictions exactly with these scalers. The model files and scalers support portable inference without retraining the grid. The separate older CSV-model validation provenance is documented in `legacy-source-provenance.json`.
