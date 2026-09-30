# Routes available from the paired release folders

Extract the Zenodo data/model folder over the clean Python code folder so that
`data/`, `SavedModels/`, `results/`, and `rdm/` sit beside `code/`. First verify
each original folder independently using `python code/rdm/verify_release_folder.py
<folder>` before the overlay. Run later commands from a scratch copy: some audit
scripts write JSON in `rdm/studies/main_v3_R1/`.

The code environment is specified in `requirements-r1.txt`; it records the R1
Python dependencies rather than reproducing the historical 18-model training
environment. Model loading additionally needs the archived TensorFlow/Keras
dependencies. The three fitted scaler pickles are trusted project artifacts.

## Low-cost checks

```powershell
python code/Seq2Seq4Adhesion/check_main_model_bundle.py
python code/rdm/inspect_native_cache.py
python code/rdm/verify_xgb_model_bundle.py
python code/rdm/verify_fixed_split.py
```

`verify_fixed_split.py` checks the archived XGBoost and continued M1 saved
predictions against all 1,245 frozen native test source IDs and recomputes the
per-case force metrics. `evaluate_legacy_split.py` loads the older M1 H5 and
scalers and evaluates both historical 1,245-row subsets without retraining:

```powershell
python code/rdm/evaluate_legacy_split.py
```

The second legacy subset matches the older displayed paper MSE/MAE. Config D
training used it for validation and early stopping, while the Pareto script
named it test. Keep that discrepancy visible; do not relabel the score.

The two trajectory populations have separate manifests. The verified row to
source identity map and unresolved exceptions are in
`rdm/studies/main_v3_R1/legacy-native-crosswalk.csv` and its summary. The
legacy slices and native cache have different force values in 2,802 shared
partial-force cases. Native NPZ files contain time, displacement, force, and
interval/FMS arrays; spatial local traction and contact radius were not cached.

`figure-register.json`, `table-register.json`, and `routes.json` document
candidate routes for every fixed-paper display. Other figures and tables were
not all regenerated for this deposit. The registers describe the private
source checkout and some indexed images, reference inputs, and intermediate
outputs are absent from the public package. The original 18-model training route
is archived under `code/legacy18_source/`, with 18 weights, 18 training
histories, scalers, and the historical result CSV supplied in the data folder.
The original raw BEM MAT sources and MATLAB implementations are excluded,
so raw simulation regeneration is outside the scope of this deposit.
