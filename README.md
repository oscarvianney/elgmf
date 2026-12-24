# ELGMF

Code, folds and per-image predictions for the paper

> **ELGMF: A Selective Explainable Mixture Framework for Brain Tumor MRI Classification**
> O. V. Eone Etoua, H. M. Tapamo Kenfack, J. R. Tapamo (under review)

ELGMF classifies brain MRI slices into glioma, meningioma, pituitary tumor and no tumor with a mixture of five
experts (LBP + KNN, GLCM + MLP, and MobileNetV2, EfficientNet-B0 and SqueezeNet 1.0 embeddings + SVM). Each
expert gives its probabilities through a calibration layer chosen on a validation split (its own probabilities
or an isotonic regression, whichever has the lower log-loss). A gate weights the experts image by image from
two scores, the confidence `S_i(x)` of that layer and, for the three CNN experts, a Grad-CAM focus score `R_i(x)`
(a constant `r0` for the two handcrafted experts): `w_i(x) = softmax_i(alpha S_i(x) + beta R_i(x))`,
`P(c|x) = sum_i w_i(x) P_i(c|x)`. A reject option abstains when the confidence of the mixture is below a
threshold `theta`, the largest value of a 14-value grid that keeps at least 70 % coverage on Val-Tune (it is the upper
edge of the grid, 0.95, in the five folds). Everything is evaluated with a
stratified 5-fold protocol; each fold has a train split, a calibration split (Val-Calib), a tuning split
(Val-Tune) and a test split.

**Protocol of the experts.** The classifier of an expert (SVM, KNN or MLP) is fitted on Train only. Its hyper-parameter
(`C` of the SVM, `k` of the KNN) is chosen by the balanced accuracy on Val-Calib, with every candidate fitted on Train
and no refit afterwards. One isotonic calibrator per expert is then fitted on Val-Calib with the classifier frozen.
For each expert and each fold, the layer that gives the probabilities to the gate is chosen on Val-Tune: the
probabilities of the classifier itself ("own": Platt scaling inside the SVC, neighbour fractions of the KNN, softmax
of the MLP) or the isotonic probabilities, whichever has the lower log-loss (a tie keeps "own"). `alpha`, `beta` and
`theta` are tuned on Val-Tune with the probabilities of the chosen layers, and the test split is used once, for
reporting. Val-Tune therefore serves two purposes, the choice of the layer and the tuning of the gate and of the
threshold, and no test image serves either. `scripts/run_calibration_layer.py` reports the three designs side by side
(layer chosen, isotonic on every expert, own probabilities on every expert).

This is research code. It is not a medical device and must not be used for clinical decisions.

## Contents

| Path | What it is |
|---|---|
| `elgmf/` | the Python package: dataset and folds, handcrafted features, CNN fine-tuning, experts and calibration, Grad-CAM, fusion and reject option, metrics, statistics |
| `scripts/run_pipeline.py` | the main experiment: five folds, all experts, all baselines, ablations, tables and figures |
| `scripts/` (others) | the supplementary analyses and the four additional experiments (see below) |
| `splits/` | `image_list.csv` and `folds.json`: the exact images and fold indices (seed 42) used in the paper |
| `results/predictions/` | per-image probabilities of every method, one file per fold (format in [docs/OUTPUTS.md](docs/OUTPUTS.md)) |
| `tests/` | unit tests and an end-to-end smoke test on synthetic images |
| `docs/` | experiments, output formats, running on Kaggle |

## Installation

Python 3.12 or later (the paper was run with Python 3.12.4). A GPU is optional (see "Time" below).

```bash
git clone https://github.com/oscarvianney/elgmf.git
cd elgmf
python -m venv .venv
# Linux / macOS:  source .venv/bin/activate
# Windows:        .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch is installed from PyPI by the last command. For a specific CUDA build, install `torch` and
`torchvision` first with the command given on https://pytorch.org/get-started/locally/.

Check the installation on synthetic images (about 10 to 15 minutes on a laptop CPU, nothing of your data is
touched; the numbers it prints have no meaning):

```bash
python tests/run_smoke_test.py
```

## Data

The experiments use the Kaggle *Brain Tumor MRI Dataset* (M. Nickparvar, 2021,
[kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset),
DOI [10.34740/KAGGLE/DSV/2645886](https://doi.org/10.34740/KAGGLE/DSV/2645886)): 7,023 images in the folders
`Training/` and `Testing/`, which are merged before the 5-fold split. The images are not redistributed here.

```
data/BT-dataset-4-class/
    Training/{glioma,meningioma,notumor,pituitary}/*.jpg
    Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
```

The folder can be anywhere: set `ELGMF_DATA_DIR` to the folder that contains `Training/` and `Testing/`.

```bash
python scripts/check_dataset.py      # counts per class, compared with the paper (1321/1339/1595/1457 + 300/306/405/300)
```

## Reproducing the paper

```bash
python scripts/run_pipeline.py
```

writes the tables (`results/*.csv` and `.tex`), the figures (`figures/`) and the per-image predictions
(`results/predictions/fold*.npz`). The folds come from `splits/folds.json`, so they are identical on every
machine; the list of images is `splits/image_list.csv`.

**Time.** Fine-tuning one EfficientNet-B0 took about one hour on a CPU-only workstation (median of 15 runs: 58
minutes), and the pipeline fine-tunes three CNNs in each of the five folds: on a CPU, a run from scratch takes
many hours. A GPU shortens it considerably (see [docs/KAGGLE_COLAB.md](docs/KAGGLE_COLAB.md)). The run is cached:
the CNN files `models/cnn_*.pth` and the features in `features/` are loaded when they exist, and what remains
(the 25 experts, the fusion, the tables and the figures) takes 15 to 40 minutes. `python scripts/check_cache.py`
lists which cache files are present. The expert files are `models/expert_<name>_base_fold<k>.pkl` (classifier) and
`models/expert_<name>_calibrated_fold<k>.pkl` (classifier + isotonic calibrator + chosen layer); files named `expert_<name>_fold<k>.pkl`
or `expert_<name>_calib_fold<k>.pkl` come from an earlier version of the code and are never read.

To run every script of the paper in the right order (the pipeline first, then the analyses, the figures and the
additional experiments):

```bash
python scripts/run_all.py --list      # the steps, with the durations
python scripts/run_all.py             # everything except the external cohort
```

**What is exactly reproducible.** The folds, the handcrafted features, the SVM / KNN / MLP experts, the
calibration, the fusion, the reject option and every metric are deterministic given the cached CNN
embeddings and Grad-CAM scores. CNN fine-tuning is not bit-for-bit reproducible across hardware and library
versions (the seeds are fixed, but cuDNN and CPU kernels differ), so a retraining gives numbers close to, not
identical with, those of the paper. The files in `results/predictions/` are the reference: every table that
compares fusion methods can be recomputed from them without any CNN.

## Supplementary analyses and additional experiments

| Script | Question | Needs | Output |
|---|---|---|---|
| `run_deep_ensemble.py`, `analyze_deep_ensemble.py` | ELGMF against a deep ensemble: M independently fine-tuned EfficientNet-B0 networks per fold, softmax averaging, with and without temperature scaling, at matched coverage | dataset, `splits/`, `results/predictions/` | `results/deep_ensemble/` |
| `run_external_validation.py` | the five fold models applied, without any retraining or re-tuning, to another cohort (exact duplicates with the primary data are counted and excluded in a second table); `--self-test` first checks that the script reproduces the main pipeline | the other cohort, `models/`, `results/predictions/` | `results/external/` |
| `run_head_svm_agreement.py` | how often the softmax head of a CNN (the class used by Grad-CAM) and the SVM of the same expert disagree, who is right, and what happens to ELGMF if the focus is computed for the class of the SVM | dataset, `models/`, `features/` | `results/head_vs_svm/` |
| `run_input_size_sensitivity.py` | sensitivity of the LBP and GLCM experts, and of ELGMF, to the input size (128, 224, 336, 512 pixels) | dataset, `results/predictions/` | `results/input_size/` |
| `run_calibration_layer.py` | the three calibration designs side by side (layer chosen on Val-Tune, isotonic regression on the five experts, own probabilities of the five classifiers): ELGMF and uniform voting for each, log-loss, Brier score and ECE of the experts on Val-Tune, share of probabilities at 0.999 or more and the errors made at that level, layer chosen in each fold | `results/predictions/` | `results/calibration_layer/` |
| `run_baseline_comparison.py` | ELGMF against uniform voting of the own probabilities of the classifiers (A1) and of the experts with their calibration layer (A2), the best single expert, stacking, two learned gates and the one-term gates, each with and without one temperature; exact McNemar tests (Holm) and per-fold differences | `results/predictions/` | `results/baselines/` |
| `run_gate_diagnostics.py` | scale of the two terms of the gate, rescaled inputs, controls on the focus term (no focus, negative, constant per expert, permuted between images) | `results/predictions/` | `results/gate_diagnostics/` |
| `run_selective_analyses.py` | sweep of the reject threshold, rejection at equal coverage for every method (fold by fold and pooled), and the risk-coverage curves at 50 coverage levels | `results/predictions/` | `results/selective/` |
| `run_expert_diversity.py` | error correlation and complementarity of the experts, error rate of each expert, focus score of the correct and incorrect predictions | `results/predictions/` | `results/diversity/` |
| `run_duplicate_sensitivity.py` | groups of exact duplicates, test images with a copy in the training data of their fold, results with and without them (`--check-pixels` also compares with the identity of the decoded pixels) | `results/predictions/`, `features/` | `results/duplicates/` |
| `run_expert_ablation.py` | expert pools (CNNs only, + LBP, + GLCM, all) for the gate and for uniform voting, with a temperature baseline | `models/`, `features/` | `results/expert_ablation_*` |
| `run_gating_weights_analysis.py`, `run_ri_wi_analysis.py`, `run_verification_finale.py` | gating weights per expert, relation between `R_i`, `w_i` and correctness, rejection analysis | `models/`, `features/` | `results/`, `figures/` |
| `make_manuscript_figures.py` | Figs. 2 to 6, 8, 10, 11 and 13 of the manuscript, drawn at their printed size from the per-image predictions; also writes the gating dumps read by Figs. 7 and 9 | `results/predictions/` | `figures/manuscript/` |
| `make_fig7.py`, `make_fig9.py` | Figs. 7 and 9 of the manuscript | `results/gating_dump_fold*.npz` | the folder given by `--out` |
| `regenerate_fig6.py` | Fig. 12 (Grad-CAM of three test images of fold 0); recomputes the focus scores and compares them with the saved ones | `models/`, `results/predictions/`, dataset | `figures/` |
| `run_extract_stats_figures.py` | the figures and values used for the statistical text of the paper | `results/`, `features/` | `figures/` |
| `run_clinical_cost.py` | clinical cost of the errors of every method (cost matrix of the paper), without rejection and on the accepted images at the coverage of ELGMF | `results/predictions/` | `results/clinical_cost.csv` |
| `run_stacking_equal_data.py` | stacking (B6) fitted on Val-Tune alone, the images that tune ELGMF, against B6 of the main table and against ELGMF | `results/predictions/` | `results/baselines/stacking_equal_data.csv` |
| `run_corruption_stress.py`, then `analyze_corruption_stress.py` and `analyze_stress_gate.py` | stress test: the test images degraded in 7 ways (3 severities are defined, the paper runs severity 2), read by the fold models without any retraining; the fusion methods applied with parameters fixed on the clean images; exploratory diagnostics of the gate. `show_corruptions.py` previews the degradations | dataset, `models/`, `results/predictions/` | `results/stress/`, `results/stress_analysis/` |
| `make_supplementary_tables.py` | supplementary tables S1 to S12 as one LaTeX file | the files written by the scripts above | `results/supplementary/` |
| `run_all.py` | runs the scripts above in the right order, one log file per step (the stress test is started on its own, see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)) | everything above | `logs/run_all/` |

Commands, durations and how to read the outputs: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Which script gives which
table or figure of the paper: [docs/PAPER_MAP.md](docs/PAPER_MAP.md).

## Configuration

All hyper-parameters of the paper are in `elgmf/config.py`. A few settings can be changed with environment
variables, none of which is needed to reproduce the paper:

| Variable | Meaning |
|---|---|
| `ELGMF_DATA_DIR` | folder that contains `Training/` and `Testing/` |
| `ELGMF_ROOT` | project root (default: the folder of the repository) |
| `ELGMF_DEVICE` | `cpu` or `cuda` |
| `ELGMF_NUM_WORKERS` | data-loader workers (default 0; 2 to 4 on Linux with a GPU) |
| `ELGMF_USE_SAVED_SPLITS` | `0` to scan the folders instead of reading `splits/` |

Windows `cmd`: `set ELGMF_DATA_DIR=D:\data\BT-dataset-4-class`; PowerShell: `$env:ELGMF_DATA_DIR = "D:\data\BT-dataset-4-class"`.
`ELGMF_IMG_SIZE`, `ELGMF_N_FOLDS`, `ELGMF_FINETUNE_EPOCHS`, `ELGMF_FINETUNE_BATCH` and `ELGMF_PRETRAINED=0`
exist only for the smoke test.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                  # unit tests, a few seconds
python tests/run_smoke_test.py          # every script, on synthetic images
```

## Licence and citation

MIT licence (see `LICENSE`). The release `v1.0.0` of this repository is the version used for the paper; it is
archived on Zenodo, and the DOI is given in the paper. If you use the code, please cite the paper (the reference
will be added here when it is published) and this repository (`CITATION.cff`). The datasets keep their own licences and must
be cited: M. Nickparvar, *Brain Tumor MRI Dataset*, Kaggle, 2021, doi:10.34740/KAGGLE/DSV/2645886.
