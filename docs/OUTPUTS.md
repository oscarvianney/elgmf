# Files written by the code

## `splits/`

| File | Content |
|---|---|
| `image_list.csv` | `index, relative_path, label, class` for the 7,023 images, paths relative to the dataset root with `/` separators |
| `folds.json` | `seed`, `n_folds`, `n_images`, `image_list_sha256` and, for each fold, the indices (rows of `image_list.csv`) of `train`, `val_calib`, `val_tune` and `test` |

## `results/predictions/fold<k>.npz`

One file per fold (k = 0 to 4), written by `scripts/run_pipeline.py`. Load it with
`elgmf.evalutils.load_predictions(k)` or `numpy.load`. `n_test`, `n_tune` are the sizes of the test and
Val-Tune splits of the fold. Class order: glioma, meningioma, notumor, pituitary.

| Key | Shape | Content |
|---|---|---|
| `fold` | () | fold index |
| `idx_val_calib`, `idx_val_tune`, `idx_test` | (n,) | rows of `splits/image_list.csv` |
| `y_tune`, `y_test` | (n_tune,), (n_test,) | labels |
| `alpha`, `beta`, `theta`, `r0` | () | values tuned on Val-Tune (`theta`: reject threshold; `r0`: constant focus of the handcrafted experts) |
| `expert_names`, `cnn_expert_names` | (5,), (3,) | `lbp_knn, glcm_mlp, mobilenet_svm, efficientnet_svm, squeezenet_svm` and the last three |
| `P_ELGMF` | (n_test, 4) | ELGMF probabilities on the test split |
| `W_ELGMF` | (n_test, 5) | gating weights, in the order of `expert_names` |
| `P_ELGMF_tune` | (n_tune, 4) | ELGMF probabilities on Val-Tune (to fit a temperature) |
| `decisions` | (n_test,) | predicted class, or -1 when ELGMF abstains at `theta` |
| `confidence` | (n_test,) | largest ELGMF probability |
| `P_Best_Single`, `best_single_name` | (n_test, 4), () | the best single expert on Val-Tune |
| `P_B0_Hard_Voting` | (n_test, 4) | majority vote of the five experts |
| `P_B1_Uniform` | (n_test, 4) | uniform soft voting of the experts with their calibration layer (A2) |
| `P_B2_Static` | (n_test, 4) | static weights |
| `P_B3_Conf_Only` | (n_test, 4) | gate with the confidence term only |
| `P_B4_Focus_Only` | (n_test, 4) | gate with the focus term only |
| `P_B6_Stacking` | (n_test, 4) | stacking |
| `P_A1_no_calib` | (n_test, 4) | uniform soft voting of the own probabilities of the five classifiers (ablation A1; A2 is the same classifiers with their calibration layer, so A1 and A2 differ only for the experts whose layer is isotonic) |
| `tune_<expert>`, `test_<expert>` | (n_tune, 4), (n_test, 4) | probabilities of each expert through its calibration layer (the layer chosen on Val-Tune: these are the probabilities that the gate and every calibrated baseline use) |
| `base_tune_<expert>`, `base_test_<expert>` | (n_tune, 4), (n_test, 4) | layer "own": probabilities that the classifier of each expert gives by itself (Platt scaling inside the SVC, neighbour fractions of the KNN, softmax of the MLP; baseline A1, with and without a temperature) |
| `iso_tune_<expert>`, `iso_test_<expert>` | (n_tune, 4), (n_test, 4) | layer "isotonic": isotonic probabilities, fitted on Val-Calib with the classifier frozen |
| `layer_<expert>` | () | layer chosen on Val-Tune for this expert in this fold: `own` or `isotonic` |
| `ll_own_<expert>`, `ll_iso_<expert>` | () | log-loss of the two layers on Val-Tune, the criterion of the choice |
| `focus_tune_<cnn expert>`, `focus_test_<cnn expert>` | (n_tune,), (n_test,) | Grad-CAM focus score `R_i` of each CNN expert |

Every fusion number of the paper can be recomputed from these arrays with no CNN.

## `models/`

| File | Content |
|---|---|
| `cnn_<backbone>_fold<k>.pth` | fine-tuned CNN of the fold (weights of the best epoch on Val-Calib) |
| `expert_<name>_base_fold<k>.pkl` | classifier of an expert, fitted on Train, before calibration (the `uncalibrated` experts of A1) |
| `expert_<name>_calibrated_fold<k>.pkl` | a `CalibratedExpert`: the same classifier, frozen, one isotonic calibrator fitted on Val-Calib, the layer chosen on Val-Tune and the two log-losses behind the choice (the experts used by ELGMF and by every calibrated baseline) |
| `deep_ensemble/` | members of the deep ensemble (B7) |

Files named `expert_<name>_fold<k>.pkl` and `expert_<name>_calib_fold<k>.pkl` were written by an earlier version of the
code (classifier refitted on Train + Val-Calib, calibrator made of five copies fitted on about 450 images each).
They are never read; move them to another folder.

## Other result files

| Script | Files |
|---|---|
| `run_pipeline.py` | `results/table*.csv/.tex` (single experts, fusion baselines, ablation, selective prediction, statistical tests, runtime, per-class rejection), `results/analyse_A_Ri_by_decision_status`, `analyse_B_matched_coverage`, `analyse_C_cost_sensitivity` (`.csv/.tex`), `results/rq7_*`, `figures/*` |
| `run_expert_ablation.py` | `results/expert_ablation_main_table`, `expert_ablation_T_table` (`.csv/.tex`), `figures/fig_expert_ablation_*.png` |
| `run_gating_weights_analysis.py` | `results/gating_dump_fold<k>.npz`, `gating_weights_by_expert_subset`, `figures/fig_gating_*` |
| `run_ri_wi_analysis.py` | `results/ri_wi_correctness_correlations`, `ri_quartile_wi_accuracy`, `figures/fig_ri_wi_*` |
| `run_verification_finale.py` | `results/verification_E3_quartile_rejection_rates`, `figures/fig_verification_causale_finale.png` |
| `make_manuscript_figures.py` | `figures/manuscript/`: `fig_expert_complementarity.png`, `fig2_confusion_matrix.png`, `fig4_reliability_diagrams.png`, `fig_expert_ablation_main.png`, `fig_expert_ablation_delta.png`, `fig_ri_wi_quartile_analysis.png`, `risk_coverage_pooled.pdf`, `fig10_reject_per_class.png`, `fig9_focus_correctness.pdf` (Figs. 2 to 6, 8, 10, 11, 13 of the manuscript, at printed size), `results/gating_dump_fold<k>.npz`; prints the numbers that the captions quote |
| `make_fig7.py`, `make_fig9.py` | `fig7_values.csv`, `fig9_values.csv` and the figures, in the folder given by `--out` |
| `run_all.py` | `logs/run_all/<number>_<step>.txt`, one log per step |
| `run_baseline_comparison.py` | `results/baselines/`: `summary.csv`, `per_fold.csv`, `temperatures.csv`, `mcnemar.csv`, `fold_differences.csv` |
| `run_gate_diagnostics.py` | `results/gate_diagnostics/`: `inputs.csv`, `term_contributions.csv`, `rescaled_inputs.csv`, `focus_controls.csv` |
| `run_selective_analyses.py` | `results/selective/`: `theta_sweep.csv`, `theta_sweep_per_fold.csv`, `theta_rule.csv`, `equal_coverage.csv`, `equal_coverage_per_fold.csv`, `equal_coverage_pooled.csv`, `risk_by_coverage.csv` (risk at 50 coverage levels), and `figures/risk_coverage_pooled.png` and `.pdf` |
| `run_duplicate_sensitivity.py` | `results/duplicates/`: `per_fold.csv`, `summary.csv`, `paired.csv`, `dataset_groups.json` |
| `run_expert_diversity.py` | `results/diversity/`: `error_correlation.csv`, `complementarity.csv`, `error_rates.csv`, `focus_by_outcome.csv`, `agreement_vs_rejection.csv` (rejection and errors when the five experts agree or not, and when the three CNN experts disagree) |
| `run_clinical_cost.py` | `results/clinical_cost.csv`: errors by kind and clinical cost of every method, without rejection and on the accepted images at the coverage of ELGMF |
| `run_stacking_equal_data.py` | `results/baselines/stacking_equal_data.csv`: B6 fitted on Val-Tune alone, compared with B6 of the main table and with ELGMF |
| `make_supplementary_tables.py` | `results/supplementary/`: `elgmf_supplementary.tex` (tables S1 to S12, to compile with `pdflatex`; S10 to S12 are skipped when `results/stress_analysis/` is absent), `S1_selected_values.csv`, `S5_split_sizes.csv`, `S6_hyperparameters.csv`; and `results/hyperparameters.csv`, the hyperparameters chosen in each fold, read from the log of the pipeline or from `models/` when they exist and kept in the repository so that S6 can be rebuilt without them |
| `run_corruption_stress.py` | `results/stress/<condition>/fold<k>.npz` (probabilities of the five experts and Grad-CAM focus of the three CNN experts on the degraded test images; the script defines 21 conditions and the repository holds the 7 of severity 2, the only ones run for the paper), `results/stress/meta.json` |
| `analyze_corruption_stress.py` | `results/stress_analysis/`: `stress_main.csv`, `stress_selective.csv`, `stress_deployed.csv`, `stress_paired.csv`, `stress_experts.csv`, `stress_gate.csv`, `stress_digest.txt`, `figure_stress.png` |
| `analyze_stress_gate.py` | `results/stress_analysis/`: `stress_gate_diagnostics.csv`, `stress_expert_behaviour.csv`, `stress_gate_digest.txt` |
| `show_corruptions.py` | a PNG with one image and its 21 degraded versions (`--out`) |
| `regenerate_fig6.py` | `figures/fig6_gradcam_fold0.pdf`, `.png`; the confidence, class and focus score of the three images are printed on screen, with the difference from the saved focus scores |
| experiments | see [EXPERIMENTS.md](EXPERIMENTS.md): `results/deep_ensemble/`, `results/external/`, `results/head_vs_svm/`, `results/input_size/` |
