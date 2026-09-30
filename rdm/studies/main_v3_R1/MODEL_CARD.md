# M1-concat reference model: draft card

**Status:** identification only; release and reuse approval pending.

The protected bundle is `results/models/main_model/LSTM_unsteady_model0_tabor_concat.h5` with `scaler_Xseq.pkl`, `scaler_Xtab.pkl`, and `scaler_y.pkl`. The fixed manuscript describes a scalar-conditioned stateful LSTM mapping a prescribed 120-point loading, dwell, and unloading history and Tabor parameter to a tensile-positive force trajectory. The manuscript's stated domain includes loading/unloading rates 0.1–1,000, dwell time 0.001–3, indentation depth 0–100, and Tabor parameter 0.2–3.2, in its dimensionless definitions. These are manuscript claims, not independently validated limits of the saved bundle.

The later continued M1-concat seed-1337 run in `results/revision/R1_continue600/jobs/M1-concat_N120_random_full_s1337/` has a distinct `best.keras` checkpoint and `scalers.joblib`. Its saved test predictions and FMS force MSE were verified on the frozen R1 split for the paper's matched XGBoost comparison. Do not use the older `.h5` reference bundle to claim that later result.

| Field | Current evidence or task |
| --- | --- |
| Architecture and preprocessing | Inspect `train_unsteady_hyperparameter_search.py`, `utilities_unsteady.py`, and `model_artifacts.py`; record exact checkpoint training commit and scaler-fitting partition. |
| Training data and split | The four source CSV slices, saved `.h5`, and three scalers match the separate `Seq2Seq4Adhesion` checkout byte-for-byte. The four-channel Config D training script assigns the second 1,245-row subset to validation and monitors it for early stopping; `pareto.py` labels that same subset test. The exact command that created the checkpoint is not recorded. |
| Performance | `legacy-split-evaluation.json` gives scores on both branches. The source repository's 18-model row and minimum saved validation loss independently match the second-subset MSE/MAE (`legacy-source-provenance.json`). Thus the displayed older-model score is validation-based in the available archive; a distinct held-out-test score for this checkpoint is `0.0005125044` MSE and `0.0093419172` MAE under the archived first-subset assignment. Pull-off, time, and hysteresis figure routes need separate reconciliation. |
| Known limitations | Extrapolation beyond training ranges, fast unloading and near-instability cases, incomplete native force tails, and FMS interpolation require review. |
| Intended use | Research comparison and surrogate evaluation for the stated simulation regime; no experimental validation is established by this repository inventory. |
| Dependencies | TensorFlow/Keras, NumPy, scikit-learn, joblib; checked environment in `environment-r1.txt` is for the R1 campaign and may differ from original checkpoint training. |
| Rights and release | The project owner confirmed redistribution rights for the selected trained weights and chose CC BY 4.0 for the data/model package on 2026-10-01. Final DMP human review and Zenodo approval remain pending. External dependencies retain their own licences. |

The release package records model/scaler hashes, available training histories, split evidence, and metric definitions. The exact legacy training command and original environment are not archived; document those limits rather than inferring them. A load/inference check from an isolated extraction and the required human reviews remain release-gate tasks.
