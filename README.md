# DLViscoAdhesion

**Research code and provenance for time-resolved viscoelastic adhesive contact.** Given a loading, dwell, and unloading displacement history and a Tabor parameter, the study predicts the corresponding adhesive-force trajectory with sequence-to-sequence models. A fixed-measurement-step (FMS) representation places trajectories with different physical time grids on a common sequence length.

[Read the paper on arXiv](https://arxiv.org/abs/2607.19060) · [Get the data and models on Zenodo](https://doi.org/10.5281/zenodo.23086527) · [MIT code licence](LICENSE)

## What is published where

| Resource | Contents |
| --- | --- |
| [Paper: Maghami et al., *Deep learning-based prediction of time-resolved adhesive forces in viscoelastic Hertzian contacts*](https://arxiv.org/abs/2607.19060) | Study, methods, figures, and reported results. |
| [Zenodo record, DOI 10.5281/zenodo.23086527](https://doi.org/10.5281/zenodo.23086527) | Curated legacy and native trajectory data, saved model weights and scalers, the `main_R1.tex` release manuscript and compiled PDF, figure exports, and file hashes. |
| This repository | Python preparation, training, inference, evaluation, and figure scripts, plus provenance records for the paper. Bulk data and model weights are distributed through Zenodo. |

The `rdm/studies/main_v3_R1/` directory keeps the historical study identifier used by the audit. The manuscript file in the Zenodo archive is named `main_R1.tex`.

## Repository guide

| Path | Purpose |
| --- | --- |
| [`code/Seq2Seq4Adhesion/`](code/Seq2Seq4Adhesion/) | Sequence-model training, saved-model inference, metrics, and figure producers. |
| [`code/historical_xgb_grid16/`](code/historical_xgb_grid16/) | Source snapshot for the paper's 16-configuration XGBoost comparison. |
| [`code/legacy18_source/`](code/legacy18_source/) | Portable-path copies of the archived 18-model Python training and evaluation scripts. |
| [`code/rdm/`](code/rdm/) | Read-only data, checkpoint, split, and package verification tools. |
| [`rdm/studies/main_v3_R1/`](rdm/studies/main_v3_R1/) | Data dictionary, model card, figure/table registers, and scientific provenance notes. |
| [`data/README.md`](data/README.md) | How to add the Zenodo payload to a scratch checkout without overwriting this repository's documentation. |

## Start with the published artifacts

1. Clone this repository and download the ZIP attached to the [Zenodo record](https://zenodo.org/records/23086527). Extract the ZIP to a **separate folder**.
2. Check that folder against its manifest: `python code/rdm/verify_release_folder.py "C:\path\to\zenodo-extracted"`.
3. Follow [`data/README.md`](data/README.md) to place the required data and weights in a scratch copy of the code checkout.
4. Use Python 3.12 and install [`requirements-r1.txt`](requirements-r1.txt) for the recorded R1 environment. The archived 18-model training environment is a separate historical environment.

The low-cost saved-artifact checks are listed in [`REPRODUCE.md`](rdm/studies/main_v3_R1/REPRODUCE.md). Training all 18 models or regenerating the original boundary-element simulations is a substantially larger task and is not required to inspect the published checkpoints.

## Reading the results responsibly

The paper's 12,450 trajectories correspond to the numeric rows of the legacy CSV product. The later native R1 cache contains 12,446 eligible records. Their source-identity crosswalk and differences are documented in [`QUALITY.md`](rdm/studies/main_v3_R1/QUALITY.md); the products should be kept distinct.

## Citation and licences

Please cite the [paper](https://doi.org/10.48550/arXiv.2607.19060) and the [Zenodo data/model record](https://doi.org/10.5281/zenodo.23086527) when using both code and released artifacts. Citation metadata is in [`CITATION.cff`](CITATION.cff). Project-owned Python code is [MIT licensed](LICENSE); data and model weights in the linked archive are CC BY 4.0. Other included material retains the terms identified with its source.

This work was carried out as part of the Postdoctoral Fellowship of the first author, AM, and received funding from the European Union’s Horizon Europe research and innovation programme under the Marie Skłodowska-Curie Actions, Grant Agreement No. 101285102, “Real-time Adhesion Trajectories & Inverse Design via Physics-Enhanced Machine Learning” (REAL-ADHERE). A.P. was supported by the European Union (ERC-2021-STG, “Towards Future Interfaces With Tuneable Adhesion By Dynamic Excitation” - SURFACE, Project ID: 101039198, CUP: D95F22000430006). Views and opinions expressed are however, those of the authors only and do not necessarily reflect those of the European Union or the European Research Council. Neither the European Union nor the granting authority can be held responsible for them.
