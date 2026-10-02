# Using the saved research artifacts

Start with the [Zenodo data and model release](https://doi.org/10.5281/zenodo.23086527) and follow [`data/README.md`](../../../data/README.md) to verify and add its runtime payload to a scratch copy of this repository. Use Python 3.12 and [`requirements-r1.txt`](../../../requirements-r1.txt) for the recorded R1 dependencies. The archived 18-model training run has a separate historical environment.

From the scratch repository root, these commands inspect the published caches and saved checkpoints without retraining:

```powershell
python code/Seq2Seq4Adhesion/check_main_model_bundle.py
python code/rdm/inspect_native_cache.py
python code/rdm/verify_xgb_model_bundle.py
python code/rdm/verify_fixed_split.py
python code/rdm/evaluate_legacy_split.py
```

The XGBoost verification checks the selected 16-grid result and continued M1 predictions on the frozen 1,245-source-ID native test split. The legacy evaluation loads the older M1 `.h5` and its three scalers on both historical 1,245-row subsets. The displayed older M1 MSE/MAE match the subset used for validation and early stopping by the archived Config D training code; the archived Pareto script calls it test. The two names must remain distinguishable.

The trajectory products have separate populations and force values. Their identity crosswalk and exceptions are in `legacy-native-crosswalk.csv` and `legacy-native-crosswalk-summary.json`. The native `.npz` files contain time, indentation, force, phase allocation, and FMS arrays. The MATLAB timing vector is a separate data product.

The [paper](https://arxiv.org/abs/2607.19060), release manuscript `main_R1.tex`, PDF, and figure exports are available with the Zenodo deposit. `figure-register.json`, `table-register.json`, and `routes.json` index paper outputs and candidate producer scripts. Full figure regeneration and retraining all 18 historical models were outside the packaging scope. The saved checkpoints, predictions, hashes, and documented checks support inspection of the deposited results; they do not assert that every manuscript figure has been independently regenerated.
