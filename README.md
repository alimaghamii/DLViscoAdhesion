# DL4Adhesion: main_v3_R1 code release candidate

This is a clean-history candidate containing project-owned Python code and
audited provenance records for the fixed `main_v3_R1` study. MATLAB source,
`UsefulFunctions`, raw MAT files, third-party reference code, model binaries,
and bulk trajectory data are deliberately absent. This folder is not yet a
published GitHub repository or an approved release.

The linked Zenodo data/model candidate supplies the four legacy 120-step CSV
slices, the distinct native R1 trajectories, 18 archived legacy model weights
and scalers, the selected XGBoost baseline, and the continued M1 checkpoint.
Extract its contents into this repository root to satisfy the relative data
paths used by the Python workflows. Add the final Zenodo DOI here after review.

The 12,450 legacy CSV rows and 12,446 native eligible records are different
populations. The historical filtered legacy and native sets share 12,444
source identities. The displayed older M1-concat MSE/MAE come from the subset
used for validation and early stopping by the archived Config D training
split, although one Pareto script calls it test. The later XGBoost comparison
uses a separate frozen native test split. See `rdm/studies/main_v3_R1/`.

`code/legacy18_source/` contains portable-path copies of the original
Seq2Seq4Adhesion Python training and Pareto scripts. Their only change is
`MATLAB/Seq2Seq/` to `data/processed/seq2seq/`; the original source hashes
are recorded in `SOURCE_TO_RELEASE_SHA256.csv`. No 18-model retraining was
performed for this candidate. Other figure routes are documented but have
not all been independently regenerated. The figure/table registers describe
the private source checkout; some indexed images, manual sources, third-party
reference inputs, and intermediate result files are absent from this curated
package. Do not claim full raw-to-paper reproduction from this release.

Project-owned Python code is MIT licensed. Data-derived evidence and the
separate Zenodo data/model package use CC BY 4.0. External libraries retain
their own licences. Funding: European Union Horizon Europe MSCA grant
101285102 (REAL ADHERE). Views and opinions are those of the authors and do
not necessarily reflect those of the EU or REA; neither is responsible.
