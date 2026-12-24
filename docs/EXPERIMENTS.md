# Additional experiments

Five experiments extend the main pipeline. They all start from what `scripts/run_pipeline.py` leaves behind
(`splits/`, `models/`, `features/` and `results/predictions/fold*.npz`), so run these first:

```bash
python scripts/export_splits.py       # once: writes splits/image_list.csv and splits/folds.json
python scripts/run_pipeline.py        # writes results/predictions/fold*.npz (with the caches: 15 to 40 minutes)
python scripts/check_cache.py         # lists what is present
```

Every script is resumable (what is already computed is read back), prints its progress, and writes its files
in `results/<name>/`. Commands are given for a shell; on Windows use `python` in `cmd` or PowerShell.

| Experiment | Script | Time on a CPU | Time on a GPU |
|---|---|---|---|
| Deep ensemble | `run_deep_ensemble.py` | about 1 h per member (median 58 min; 15 members: 24 h measured) | minutes per member |
| External cohort | `run_external_validation.py` | about 1 h for 1,781 images, about 3 h for 5,941 | much less |
| Head versus SVM | `run_head_svm_agreement.py` | 30 to 60 min | a few minutes |
| Input size | `run_input_size_sensitivity.py` | 20 to 40 min | not used (CPU descriptors) |
| Stress test | `run_corruption_stress.py`, then `analyze_corruption_stress.py` | about 9 min per condition without Grad-CAM and about 35 min per condition with it (21 conditions) | not measured |

The durations are measured or estimated on the authors' CPU-only workstation. Time one unit before launching a
long job (`--folds 0 --members 1`, `--max-images 40 --folds 0`). `python scripts/run_all.py --list` gives the order
of all the scripts of the paper and `python scripts/run_all.py` runs them.

---

## 1. Deep ensemble (B7)

**Question.** Does ELGMF beat a deep ensemble (Lakshminarayanan, Pritzel and Blundell, NeurIPS 2017), the
standard way of getting calibrated uncertainty from several networks?

**Design.** In every fold, M copies of EfficientNet-B0 are fine-tuned independently with the recipe of the
ELGMF CNN experts: same Train and Val-Calib splits, same optimiser, learning rate, epochs, early stopping.
The copies differ only by the seed (head initialisation, order of the mini-batches, augmentation). Their
softmax outputs are averaged. One temperature is then fitted on Val-Tune (as it is for `ELGMF + T`) so that
calibration is compared fairly. Accuracy on the accepted images is compared at the same coverage as ELGMF.

```bash
python scripts/run_deep_ensemble.py --folds 0 --members 1        # time one fine-tuning
python scripts/run_deep_ensemble.py --members 3                  # 5 folds x 3 members, resumable
python scripts/analyze_deep_ensemble.py --members 3
```

On a GPU add `--device cuda`; see [KAGGLE_COLAB.md](KAGGLE_COLAB.md) for a free GPU. A member whose file
exists is skipped, so an interrupted run restarts where it stopped.

**Output** (`results/deep_ensemble/efficientnet_b0/`): one `fold<k>_member<m>.npz` per member (softmax
probabilities on Val-Calib, Val-Tune and test, seeds, training time). `analyze_deep_ensemble.py` writes
`efficientnet_b0_M3_summary.csv` (mean and standard deviation over folds of Macro-F1, balanced accuracy, ECE,
Brier score, NLL and accuracy at matched coverage, for M = 1 to 3 members, with and without temperature),
`..._per_fold.csv` and `..._tests.json` (paired t-test over folds and exact McNemar test on the pooled test
images, ELGMF against each baseline). If `run_head_svm_agreement.py` was run first, the table also has a row
with the softmax heads of the three ELGMF CNNs averaged, which costs no training.

---

## 2. External cohort

**Question.** Do the results hold on images from another source?

**Design.** The five fold models (CNN fine-tuning, experts, calibration, `alpha`, `beta`, `r0`, `theta`) are
applied unchanged to the images of another dataset: nothing is retrained and nothing is tuned on it.
Methods compared: each expert, uniform soft voting (B1) and ELGMF, with and without a temperature fitted on the
primary Val-Tune. Before running the models, each external image is compared with the 7,023 primary images
(MD5 of the decoded grey-level pixels and the shape): exact duplicates are counted and a second table is
given without them. Re-encoded or resized copies are not detected.

A suitable cohort is BDNeuro-MRI (Mendeley Data, CC BY 4.0; version 7, published 1 July 2026,
doi:10.17632/zwr4ntf94j.7; images from Epic & CSCR Hospital, Bangladesh). Version 7 has 5,941 T1-weighted
contrast-enhanced images with the same four classes (glioma 2,191, meningioma 1,478, pituitary 1,485, no tumor 787),
split by the authors into train 4,160, validation 892 and test 889. The split is by image, and no patient
identifier is kept, so it cannot be checked for patient overlap. Cite the version you downloaded. The folders
are `train/ val/ test/` with `glioma/ meningioma/ pituitary/ no_tumor/`; any layout with class folders is accepted.

```bash
python scripts/run_external_validation.py --self-test                    # must print SELF-TEST PASSED
python scripts/run_external_validation.py --data D:\datasets\BDNeuro-MRI                # validation + test partitions
python scripts/run_external_validation.py --data D:\datasets\BDNeuro-MRI --splits all  # every image
python scripts/run_external_validation.py --data ... --class-map "No Tumor=notumor"    # unusual folder names
```

`--self-test` applies the same code to the fold-0 test images of the primary dataset and compares the
probabilities with `results/predictions/fold0.npz`; the largest difference must be of the order of 1e-6. Run it
first: it shows that the script reproduces the main pipeline. The script prints how each folder was
understood (folder to class) and the number of images per class; check them.

**Output** (`results/external/<name>/`): `summary.json` and `per_fold.csv` (Macro-F1, balanced accuracy, ECE,
Brier score, NLL, coverage and accuracy on the accepted images at the threshold of the primary tuning,
accuracy at matched coverage, per-class recalls of ELGMF; mean and standard deviation over the five fold
models), `overlap.json` (duplicates), `fold<k>_predictions.npz` (per-image probabilities of every method).
The five fold models are evaluated on the same images, so the standard deviation is the variation between
models, not between images.

---

## 3. Head versus SVM

**Question.** In ELGMF the Grad-CAM map of a CNN expert is computed for the class predicted by the softmax
head of the fine-tuned CNN, while the decision of the expert is the SVM trained on the CNN
embeddings (through its calibration layer). How often do the two differ, who is right when they do, and does it matter for the gate?

```bash
python scripts/run_head_svm_agreement.py                 # 5 folds
python scripts/run_head_svm_agreement.py --folds 0       # quick look
```

For each fold and each CNN expert it reports the disagreement rate between the head and the SVM on
Val-Calib, Val-Tune and test, the accuracy of each when they disagree, and the change of the focus score when
Grad-CAM is computed for the class of the SVM (only the images where the two differ need a new Grad-CAM pass).
It then re-tunes `alpha`, `beta` and `theta` with the new focus scores and compares ELGMF (Macro-F1, ECE,
coverage, accuracy on the accepted images) with the version of the paper. Three self-checks are printed:
the cached focus scores are reproduced by recomputing a sample of images, `r0` equals the one of the paper run,
and the re-tuned `alpha`, `beta`, `theta` for the head class equal the saved ones.

**Output** (`results/head_vs_svm/`): `agreement_per_fold.csv`, `elgmf_variant_per_fold.csv`, `summary.json`,
and `head_<backbone>_<split>_fold<k>.npz` (softmax probabilities of the heads).

---

## 4. Input size of the handcrafted experts

**Question.** Every image is resized to 224 x 224 before the LBP and GLCM descriptors are computed. How much
does the size matter?

**Design.** For each size S (default 128, 224, 336, 512) the descriptors are recomputed from the images, the two
handcrafted experts are retrained and recalibrated in the five folds with the same protocol as the main
pipeline (classifier fitted on Train, `k` selected on Val-Calib, isotonic calibration fitted once on Val-Calib, calibration
layer chosen on Val-Tune), and ELGMF is recomputed with `alpha` and `beta` re-tuned on Val-Tune (the
CNN experts are unchanged). LBP keeps a 7 x 7 grid of blocks whatever S (the block is `S // 7` pixels, 32 for
S = 224, so the descriptor always has 490 values); the GLCM distances stay at 1 and 2 pixels, so they cover a
different physical scale when S changes. At S = 224 the experts must reproduce the paper run: the script prints
the difference.

```bash
python scripts/run_input_size_sensitivity.py                          # sizes 128 224 336 512, 5 folds
python scripts/run_input_size_sensitivity.py --sizes 112 224 --folds 0 1
```

**Output** (`results/input_size/`): `summary.csv` and `summary.json` (Macro-F1 of E1, E2, B1 and ELGMF and ELGMF
ECE, mean and standard deviation over folds, for each size) and `per_fold.csv`. The descriptors are cached in
`features_size/`.

---

## 5. Stress test (acquisition shifts)

**Question.** The external cohort differs from the primary data in many ways at once, so it cannot say which change in
the images matters. What happens to ELGMF and to the other methods when the test images are degraded in one controlled
way at a time?

**Design.** Inference only: nothing is retrained, re-tuned or re-calibrated. The test images of every fold are degraded
(7 families x 3 severities, 21 conditions, see `elgmf/corruptions.py`), read by the five experts of that fold exactly as
`run_pipeline.py` reads the clean images, and the outputs of the experts are saved (calibrated probabilities of the five
experts and Grad-CAM focus scores of the three CNN experts). `analyze_corruption_stress.py` then applies the fusion
methods to the saved outputs, with alpha, beta, theta, r0, the temperatures, the stacking weights and the choice of the
best single expert all fitted on the clean Val-Tune images of the fold, as a deployed system would have them, and
prints the decision rule that was fixed before the experiment (`elgmf/stress.py`, `decision_rule`).
`analyze_stress_gate.py` adds exploratory diagnostics that were written after the results had been seen (Table S12).

```bash
python scripts/show_corruptions.py --image path/to/one_image_of_the_dataset.jpg   # preview of the 21 conditions, no model
python scripts/run_corruption_stress.py --self-test                 # first: the chain reproduces run_pipeline.py on fold 0
python scripts/run_corruption_stress.py --severities 2 --no-focus   # middle severity, without Grad-CAM
python scripts/run_corruption_stress.py --severities 2              # then the Grad-CAM scores of the middle severity
python scripts/analyze_corruption_stress.py                         # about 2 minutes for the 21 conditions
python scripts/analyze_stress_gate.py
python scripts/make_supplementary_tables.py                         # Tables S10 to S12 are written when results/stress_analysis/ exists
```

Every unit (condition x fold) is saved as soon as it is finished and is skipped when the script is started again, so the
run can be stopped and resumed. `--status` shows what is done and `--list` the 21 conditions. About 9 minutes per
condition without Grad-CAM and about 35 minutes with it, on a CPU, for the 7,023 images. `run_all.py` does not start this
experiment.

**Output** (`results/stress/<condition>/fold<k>.npz`, about 15 MB for the 21 conditions; `results/stress_analysis/`):
`stress_main.csv`, `stress_selective.csv`, `stress_deployed.csv`, `stress_paired.csv`, `stress_experts.csv`,
`stress_gate.csv`, `stress_digest.txt`, `figure_stress.png`, and, from `analyze_stress_gate.py`,
`stress_gate_diagnostics.csv`, `stress_expert_behaviour.csv` and `stress_gate_digest.txt`.

The paper runs severity 2 only (Table S10), with the Grad-CAM scores: the seven conditions `<family>_2` of `results/stress/`
are the ones that the repository holds, and `analyze_corruption_stress.py` and `analyze_stress_gate.py` reproduce
`results/stress_analysis/` from them in about a minute without the dataset, the models or any image.

---

# Analyses of the main results (no retraining)

Five more scripts read `results/predictions/fold*.npz` only (and `features/` for the duplicates), retrain nothing and
take a few seconds each. They are meant to be run after `run_pipeline.py`. Every value is a percentage unless
stated, mean and population standard deviation over the folds.

| Script | Question | Output |
|---|---|---|
| `run_baseline_comparison.py` | How does ELGMF compare with the other ways of combining the same experts, and are the differences more than noise? | `results/baselines/` |
| `run_gate_diagnostics.py` | What do the confidence term and the focus term contribute to the gate? | `results/gate_diagnostics/` |
| `run_selective_analyses.py` | How does the reject threshold behave, and which method rejects the right images? | `results/selective/` |
| `run_duplicate_sensitivity.py` | Do the exact duplicates of the dataset change the conclusions? | `results/duplicates/` |
| `run_expert_diversity.py` | Do the experts make different errors? | `results/diversity/` |

```bash
python scripts/run_baseline_comparison.py
python scripts/run_gate_diagnostics.py
python scripts/run_selective_analyses.py
python scripts/run_expert_diversity.py
python scripts/run_duplicate_sensitivity.py
python scripts/run_duplicate_sensitivity.py --check-pixels      # also reads the images (about 2 minutes)
```

Each script accepts `--folds 0 1` for a quick look and `--out` to choose the output folder.

## Baselines and paired tests

Methods: A1 (uniform voting of the five classifiers with the probabilities that the classifiers give by themselves:
Platt scaling inside the SVC fitted on Train, neighbour fractions of the KNN, softmax of the MLP), A2 (= B1, uniform
voting of the same five classifiers through their calibration layer, the layer chosen on Val-Tune, so that A1 and A2
differ by the calibration layer only, and only for the experts whose layer is the isotonic one), the best single expert
chosen on Val-Tune, B0, B2, B3 and B4 of the paper,
stacking (B6), a linear gate trained by cross-entropy on Val-Tune from the confidences, and the same gate fed with the
confidences and the focus scores of the CNN experts, and ELGMF. A1, A2, the best single expert and ELGMF are also
given with one temperature fitted on Val-Tune after the fusion (`+ T`). Variants: B3 with the alpha tuned alone, B4
with the beta tuned alone, ELGMF with alpha and beta searched up to 20, ELGMF with the focus replaced by its mean per
expert. The selective risk is the error rate of the accepted images when every method rejects, in each fold, the same
fraction of images as ELGMF at its threshold (the least confident ones).

ELGMF is tested against the baselines on the pooled test images (each image is tested once, exact McNemar test,
Holm correction over the six main comparisons) and fold by fold. With five folds the t-tests of `run_pipeline.py`
have little power, which is why the McNemar tests are given.

## Calibration layer

Each expert gives the gate its own probabilities ("own") or isotonic probabilities fitted on Val-Calib, the layer with
the lower log-loss on Val-Tune (a tie keeps "own"). `run_calibration_layer.py` compares the three designs, with the
same classifiers, folds and focus scores: the layer chosen, isotonic regression on the five experts, and the own
probabilities of the five classifiers. For each design `alpha` and `beta` are tuned on Val-Tune by the expected
clinical risk and `theta` by the rule of `run_pipeline.py`, then ELGMF and uniform voting are evaluated on the test
images (Macro-F1, ECE, AURC, coverage, risk of the accepted images, and the risk when every design keeps the coverage
of ELGMF with the chosen layers). The script also gives the log-loss, the Brier score and the ECE of the two layers of
each expert on Val-Tune, the share of probabilities at 0.999 or more and the errors made at that level, and the layer
chosen in each fold. The selected design reproduces `results/predictions/` exactly (the script checks it).

```bash
python scripts/run_calibration_layer.py                 # needs results/predictions/ (run_pipeline.py)
```

## Gate diagnostics and controls on the focus term

The inputs of the gate (quantiles of S and R), the variance of each term of `g_i = alpha S_i + beta R_i`, S and R
standardised or divided by their standard deviation with alpha and beta searched on `{0, 0.5, 1, 2, 5, 10, 20}`, and
four controls that replace the focus term: beta = 0, beta < 0 (that is, -R), R replaced by its mean per expert, and R
permuted between images (mean of 20 permutations, fixed seed). The table shows how much each control changes the
Macro-F1 and the ECE and in how many folds, so that the part of the focus term that is specific to the image can be
separated from the part that is a constant per expert.

## Selective prediction

The sweep gives, for each of the 14 thresholds, the coverage, the error of the accepted images and the criterion rho of
`RejectOption.tune_theta` on Val-Tune and on the test images, and checks that the rule selects the threshold that it
should. The equal-coverage tables give, for every method, the number of rejected images, the share of them that are
errors, the share of all the errors that are rejected, the error rate of the accepted images, the tumour images
accepted as `notumor` and the no-tumor images rejected. The pooled version takes one threshold per method on the
pooled confidences so that every method accepts the same number of images.

The last part gives the selective risk of every method at 50 coverage levels (50 % to 99 %) on the 7,023 pooled test
images (`risk_by_coverage.csv`, and the figure `figures/risk_coverage_pooled.png`), and counts the levels at which
ELGMF has a higher, equal or lower risk than each method. Saturated classifiers give many images the same confidence
(exactly 1.0), so the order of those images is unknown: the value at a level that falls inside such a block is the
expected risk if the block were put in a random order.

## Duplicates

The dataset contains images that are present more than once, also between its `Training` and `Testing` folders.
Because the folds are drawn image by image, a test image can have an exact copy in Train or Val-Calib. The script
lists the groups of copies of the whole dataset, counts the test images concerned in each fold, and gives the
Macro-F1 and the error rate of the main methods with and without them. Two images are the same when their LBP and GLCM
descriptors are identical (hash of the 538 values); `--check-pixels` verifies on the decoded pixels that this is the
same partition of the dataset. Near-duplicates and images of the same patient are not searched: the dataset has no
patient identifier.
