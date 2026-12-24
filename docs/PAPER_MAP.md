# From the paper to the code

Which script produces which table or figure of the paper, and in which file the numbers are. The numbers of the
tables and figures are those of the revised manuscript. Everything below starts from `python scripts/run_pipeline.py`
(which writes `results/predictions/fold*.npz`); the other scripts then read those files and retrain nothing, except
where the last column says otherwise.

The tables are produced with the protocol of the README: the classifier of each expert is fitted on Train, its
hyper-parameter is selected on Val-Calib, one isotonic calibrator per expert is fitted once on Val-Calib, and the
calibration layer that gives the probabilities to the gate (the classifier's own probabilities or the isotonic ones) is
chosen for each expert and each fold by the log-loss on Val-Tune. Small
differences (a few hundredths of a point in some ECE values) can come from the SVM and MLP libraries, which are not
bit-for-bit identical across platforms; the per-image predictions in `results/predictions/` are the reference.
`python scripts/run_all.py` produces everything in this table in the right order, except Fig. 12, which needs the
networks of fold 0 and the images (`python scripts/regenerate_fig6.py`).

## Tables

| Paper | Content | Script | File |
|---|---|---|---|
| Table 1 | expert pool configuration | `elgmf/config.py` (hyper-parameters); the values chosen in each fold are in Table S6 | - |
| Table 2 | partition that drives each quantity in each fold | the protocol of the README; the sizes of the partitions are in Table S5 | `splits/`, `results/table1_dataset_summary.csv` |
| Table 3 | cost matrix | `elgmf/config.py` (`COST_MATRIX`) | - |
| Table 4 | individual experts and fusion baselines | `run_pipeline.py`; the rows A1, A2, the learned gate and the temperature rows come from `run_baseline_comparison.py`; the row B7 (deep ensemble) from `analyze_deep_ensemble.py` | `results/table3_single_expert_results.csv`, `results/table4_fusion_comparison.csv`, `results/baselines/summary.csv`, `results/deep_ensemble/efficientnet_b0_M3_summary.csv` |
| Table 5 | per-class F1 | `run_pipeline.py` | `results/table3b_perclass_*.csv` |
| Table 6 | ELGMF under three calibration designs (layer chosen on Val-Tune, isotonic for all five experts, own probabilities for all five) | `run_calibration_layer.py` | `results/calibration_layer/designs.csv`, `designs_per_fold.csv` |
| Table 7 | incremental ablation (A1 to A6) | `run_pipeline.py` (A1 and A2 use the same five classifiers, before and after calibration) | `results/table5_ablation.csv` |
| Table 8 | expert pool ablation | `run_expert_ablation.py` | `results/expert_ablation_main_table.csv`, `results/expert_ablation_T_table.csv` |
| Table 9 | correlations of `R_i`, `w_i` and correctness | `run_ri_wi_analysis.py` | `results/ri_wi_correctness_correlations.csv` |
| Table 10 | quartiles of `R_i` (E3) | `run_ri_wi_analysis.py` | `results/ri_quartile_wi_accuracy.csv` |
| Table 11 | selective prediction and rejection by class | `run_pipeline.py` | `results/table6_selective_prediction.csv`, `results/table9_reject_per_class.csv` |
| Table 12 | selective risk at matched coverage, efficiency of the deferral, cost of the accepted decisions | `run_selective_analyses.py` (pooled part: all the columns but the cost); `run_clinical_cost.py` (column Cost); `run_pipeline.py` writes the risk column of the first methods | `results/selective/equal_coverage_pooled.csv`, `results/clinical_cost.csv`, `results/analyse_B_matched_coverage.csv` |
| Table 13 | paired t-tests | `run_pipeline.py` | `results/table7_statistical_tests.csv` |
| Table 14 | external cohort (BDNeuro-MRI version 7), all images and images without exact copy | `run_external_validation.py` | `results/external/bdneuro_all/summary.json`, `overlap.json`, `per_fold.csv` |

## Supplementary tables

`python scripts/make_supplementary_tables.py` writes `results/supplementary/elgmf_supplementary.tex` (compile it twice
with `pdflatex`; the package `booktabs` is needed) and the CSV files `S1_selected_values.csv`, `S5_split_sizes.csv` and
`S6_hyperparameters.csv`. No value is typed by hand: every number is read from the files in the last column. Run the
analyses of the last column first (`python scripts/run_all.py` does it in the right order). S10 to S12 read the stress
test (`results/stress_analysis/`), which `run_all.py` does not start because it takes hours: run it first as described in
[EXPERIMENTS.md](EXPERIMENTS.md) (section 5); without it the script writes S1 to S9 and says that S10 to S12 are skipped.

| Table | Content | Read from |
|---|---|---|
| S1 | values chosen in each fold: alpha, beta, theta*, r0, coverage | `results/predictions/fold*.npz`, `results/selective/theta_sweep_per_fold.csv` |
| S2 | inputs and terms of the gate: distribution of `S_i` and `R_i`, share of the variance of `g_i`, weights | `results/gate_diagnostics/inputs.csv`, `term_contributions.csv` |
| S3 | rescaled inputs, wider grid for alpha and beta | `results/gate_diagnostics/rescaled_inputs.csv` |
| S4 | threshold sweep on Val-Tune and on the test images | `results/selective/theta_sweep.csv`, `theta_rule.csv` |
| S5 | sizes of Train, Val-Calib, Val-Tune and Test in each fold, by class | `results/predictions/fold*.npz` |
| S6 | hyperparameters chosen on Val-Calib in each fold | `logs/run_all/02_pipeline.txt`, or the classifiers of `models/` when the log is absent, or `results/hyperparameters.csv` (kept in the repository, rewritten whenever the log or the classifiers are read) |
| S7 | probability layer of each expert in each fold, log-loss on Val-Tune | `results/calibration_layer/layer_per_fold.csv` |
| S8 | clinical cost of the errors of every method | `results/clinical_cost.csv` (`run_clinical_cost.py`) |
| S9 | Wilcoxon signed-rank tests over the five folds, with the Holm correction | `results/table7_statistical_tests.csv` |
| S10 | degradations of the stress test and their parameters | `elgmf/corruptions.py`, `results/stress_analysis/stress_main.csv` |
| S11 | stress test: results of every method, paired differences and the two decision rules | `results/stress_analysis/stress_main.csv`, `stress_selective.csv`, `stress_paired.csv` (`analyze_corruption_stress.py`) |
| S12 | stress test: exploratory analyses of the gate and of the handcrafted experts | `results/stress_analysis/stress_gate_diagnostics.csv`, `stress_expert_behaviour.csv` (`analyze_stress_gate.py`) |

## Figures

All the figures except Fig. 1 (drawn by hand) are drawn at the size at which they are printed (text width of the journal
class 6.99 in, column width 3.36 in), so that LaTeX does not scale them and the text keeps its size (7.5 to 8.5 pt).
They are computed from `results/predictions/fold*.npz`; none of them needs a classifier to be retrained, and only
Fig. 12 needs the networks and the images. `python scripts/make_manuscript_figures.py` draws Figs. 2 to 6, 8, 10, 11 and
13 and writes the gating dumps that Figs. 7 and 9 read; it prints the numbers that the captions quote.

| Paper | Content | Script | File |
|---|---|---|---|
| Fig. 1 | architecture | drawn by hand, not generated | - |
| Fig. 2 | diversity of the experts: error correlation, complementarity, error rates | `make_manuscript_figures.py` (the same numbers are written to CSV by `run_expert_diversity.py`) | `figures/manuscript/fig_expert_complementarity.png`; `results/diversity/error_correlation.csv`, `complementarity.csv`, `error_rates.csv` |
| Fig. 3 | confusion matrix of ELGMF | `make_manuscript_figures.py` | `figures/manuscript/fig2_confusion_matrix.png` |
| Fig. 4 | reliability diagrams | `make_manuscript_figures.py` | `figures/manuscript/fig4_reliability_diagrams.png` |
| Fig. 5, 6 | expert pool ablation | `make_manuscript_figures.py` (Table 8: `run_expert_ablation.py`) | `figures/manuscript/fig_expert_ablation_main.png`, `fig_expert_ablation_delta.png` |
| Fig. 7 | gating weight of each expert | `make_manuscript_figures.py` (or `run_gating_weights_analysis.py`) writes `results/gating_dump_fold*.npz`, then `make_fig7.py --dump "results/gating_dump_fold*.npz"` | `fig7_gating_weights.png` and `fig7_values.csv` in the folder given to `--out` |
| Fig. 8 | quartiles of `R_i` for the three CNNs | `make_manuscript_figures.py` (Table 10: `run_ri_wi_analysis.py`) | `figures/manuscript/fig_ri_wi_quartile_analysis.png` |
| Fig. 9 | confidence and gating weight (GLCM) | same dumps as Fig. 7, then `make_fig9.py --dump "results/gating_dump_fold*.npz" --pool cnn_glcm` | `fig9_confidence_weight.png` and `fig9_values.csv` in the folder given to `--out` |
| Fig. 10 | risk-coverage curves | `make_manuscript_figures.py` (the same curves are written to CSV by `run_selective_analyses.py`) | `figures/manuscript/risk_coverage_pooled.pdf`, `results/selective/risk_by_coverage.csv` |
| Fig. 11 | rejection by class | `make_manuscript_figures.py` | `figures/manuscript/fig10_reject_per_class.png` |
| Fig. 12 | Grad-CAM examples | `regenerate_fig6.py` (reads `results/predictions/fold0.npz`, the three fine-tuned networks of fold 0 in `models/` and the images; it recomputes the focus scores, compares them with the saved ones and prints the values that the caption quotes) | `figures/fig6_gradcam_fold0.pdf` |
| Fig. 13 | focus scores by outcome | `make_manuscript_figures.py` (medians, correlations: `run_expert_diversity.py`) | `figures/manuscript/fig9_focus_correctness.pdf`, `results/diversity/focus_by_outcome.csv` |

The files of the manuscript keep the names written in the third column; copy them into the `figures/` folder of the
manuscript project.

## Numbers quoted in the text

| Statement | Script | File |
|---|---|---|
| layer chosen for each expert and fold, log-loss of the two layers on Val-Tune, ELGMF with the layer chosen, with isotonic regression on the five experts and with the own probabilities | `run_calibration_layer.py` | `results/calibration_layer/designs.csv`, `designs_per_fold.csv`, `experts_val_tune.csv`, `layer_per_fold.csv` |
| share of probabilities of 0.999 or more of each expert, and the errors made at that level | `run_calibration_layer.py` | `results/calibration_layer/saturation.csv` |
| scale of `alpha S_i` and `beta R_i`, share of images where each expert has the largest weight | `run_gate_diagnostics.py` | `results/gate_diagnostics/term_contributions.csv`, `inputs.csv` |
| S and R standardised, wider grid for alpha and beta | `run_gate_diagnostics.py` | `results/gate_diagnostics/rescaled_inputs.csv` |
| one temperature fitted on Val-Tune (`+ T` rows) | `run_baseline_comparison.py` | `results/baselines/temperatures.csv`, `summary.csv` |
| learned gate (B8), B3 and B4 with their own parameters | `run_baseline_comparison.py` | `results/baselines/summary.csv`, `fold_differences.csv` |
| the threshold rule (largest feasible threshold, 14 values, coverage of at least 70 %) | `run_selective_analyses.py` | `results/selective/theta_sweep.csv`, `theta_rule.csv` |
| deferral at equal coverage, per fold | `run_selective_analyses.py` | `results/selective/equal_coverage.csv`, `equal_coverage_per_fold.csv` |
| number of coverage levels at which a method has a lower risk than ELGMF | `run_selective_analyses.py` | printed, and `results/selective/risk_by_coverage.csv` |
| 575 test images with an exact copy in the training data, 300 groups of copies | `run_duplicate_sensitivity.py` | `results/duplicates/per_fold.csv`, `dataset_groups.json` |
| correlation of `w_i` with `S_i` and the share of images below the equal weight | `run_gating_weights_analysis.py`, `make_fig9.py` | `fig9_values.csv` |
| controls on the focus term (observed `R`, `beta = 0`, constant `R`, permuted `R`, `-R`) | `run_gate_diagnostics.py` | `results/gate_diagnostics/focus_controls.csv` |
| exact McNemar tests of ELGMF against six other methods, `p` before and after the Holm correction | `run_baseline_comparison.py` | `results/baselines/mcnemar.csv` |
| clinical cost of the errors without rejection (all methods), and of the accepted decisions at the coverage of ELGMF | `run_clinical_cost.py` | `results/clinical_cost.csv` |
| stacking fitted on Val-Tune alone, the images that tune ELGMF (macro-F1, ECE, AURC, errors, McNemar test against ELGMF) | `run_stacking_equal_data.py` | `results/baselines/stacking_equal_data.csv` |
| rejection and errors when the five experts agree or do not agree, and when the three CNN experts disagree | `run_expert_diversity.py` | `results/diversity/agreement_vs_rejection.csv` |
| deep ensemble B7: macro-F1, ECE, tests against ELGMF; fine-tuning time of each member (key `train_time`, in seconds) | `analyze_deep_ensemble.py`; `run_deep_ensemble.py` | `results/deep_ensemble/efficientnet_b0_M3_*.csv`, `_tests.json`; `results/deep_ensemble/<backbone>/fold<k>_member<m>.npz` |
| agreement between the softmax head and the SVM, and the ELGMF variants | `run_head_svm_agreement.py` | `results/head_vs_svm/` |
| sensitivity of LBP, GLCM and ELGMF to the input size (128 to 512 pixels) | `run_input_size_sensitivity.py` | `results/input_size/summary.csv`, `per_fold.csv` |
| external cohort: exact copies of primary images, results on all the images and on the images without copy | `run_external_validation.py` | `results/external/bdneuro_all/overlap.json`, `summary.json` |
| stress test (Section VI-L, paragraph c): results under the seven families of degradations, the two decision rules fixed before the experiment, the exploratory analyses of the gate | `run_corruption_stress.py`, then `analyze_corruption_stress.py` and `analyze_stress_gate.py` | `results/stress_analysis/stress_digest.txt`, `stress_gate_digest.txt` and the CSV files of Tables S11 and S12 |

A few numbers of the text are simple counts or ratios of the per-image predictions pooled over the five folds, for
example the 844 images rejected at the thresholds of the folds or the mean confidence of a method. No script writes
each of them to a file: they are recomputed from `results/predictions/fold*.npz` (the keys are listed in
[OUTPUTS.md](OUTPUTS.md)), with no CNN.

The deep ensemble, the external cohort, the agreement between the softmax head and the SVM, the sensitivity of the
handcrafted experts to the input size and the stress test are described in [EXPERIMENTS.md](EXPERIMENTS.md). `run_all.py` runs the analysis
steps (and the external cohort with `--external`); the fine-tuning of the members of the deep ensemble is started on its
own with `run_deep_ensemble.py`.
