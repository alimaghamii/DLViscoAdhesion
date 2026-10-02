# Using the published data and models

The large data and trained weights are in the [Zenodo record](https://doi.org/10.5281/zenodo.23086527). Keep the downloaded ZIP and this Git checkout as separate, verifiable releases. Use a scratch copy of the checkout when adding data for analysis.

After extracting the Zenodo ZIP, verify it with the code in this repository:

```powershell
python code/rdm/verify_release_folder.py "C:\path\to\zenodo-extracted"
```

Run the following from a **scratch copy of the repository root**. Set `$release` to the extracted folder. Copy only the runtime payload; a full overlay would replace this repository's README and hash manifest with the Zenodo versions.

```powershell
$release = 'C:\path\to\zenodo-extracted'
Copy-Item -LiteralPath (Join-Path $release 'data/processed') -Destination 'data' -Recurse
Copy-Item -LiteralPath (Join-Path $release 'results') -Destination '.' -Recurse
Copy-Item -LiteralPath (Join-Path $release 'SavedModels') -Destination '.' -Recurse
foreach ($name in 'scaler_Xseq.pkl', 'scaler_Xtab.pkl', 'scaler_y.pkl') {
    Copy-Item -LiteralPath (Join-Path $release $name) -Destination '.'
}
New-Item -ItemType Directory -Force 'rdm/studies/main_v3_R1/evidence' | Out-Null
Copy-Item -LiteralPath (Join-Path $release 'rdm/studies/main_v3_R1/evidence/xgboost_grid16') -Destination 'rdm/studies/main_v3_R1/evidence' -Recurse
```

The four legacy CSV slices under `data/processed/seq2seq/` contain 12,450 numeric rows each. The MATLAB-recorded runtime vector has 12,451 finite values; it is a separate timing product. The native R1 cache under `results/revision/R1/data/native/` contains 12,446 eligible derived trajectories. See the [data dictionary](../rdm/studies/main_v3_R1/data-dictionary.csv), [native-data guide](../rdm/studies/main_v3_R1/NATIVE_DATA.md), and [quality notes](../rdm/studies/main_v3_R1/QUALITY.md) before relating these populations.

The Zenodo record also carries the `main_R1.tex` manuscript, its PDF, and figure exports. The Zenodo manifest verifies the archived files; this repository's manifest verifies the code checkout before the scratch copy is populated.
