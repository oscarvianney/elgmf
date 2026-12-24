"""
ELGMF - Pipeline Principal
Executez ce fichier pour lancer tout le pipeline experimental.

Usage :
    python run_pipeline.py

Le pipeline effectue dans l'ordre :
  1. Chargement et analyse du dataset
  2. Extraction des features (LBP, GLCM, CNN embeddings)
  3. Entrainement des experts (classifieur ajuste sur Train seul ; C et k choisis sur Val-Calib, sans refit)
  4. Calibration des experts (isotonique ajustee une seule fois sur tout Val-Calib, classifieur fige)
  5. Calcul des scores Grad-CAM et focus
  6. Fusion ELGMF + toutes les baselines
  7. Ablation study
  8. Metriques completes + tests statistiques
  9. Generation de toutes les figures et tableaux
"""

import os, sys, time, json, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import gc

# -- Modules ELGMF -------------------------------------------------------------
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf.config import *
from elgmf.dataset import (load_dataset, make_folds, plot_dataset_summary,
                              save_dataset_table)
from elgmf.features_handcrafted import extract_handcrafted_for_fold
from elgmf.cnn_expert import (finetune_cnn, extract_embeddings_for_fold,
                              build_cnn)
from elgmf.experts import (train_expert, calibrate_expert, predict_proba,
                              compute_calibration_metrics,
                              plot_reliability_diagrams, CNN_EXPERTS, HC_EXPERTS,
                              EXPERT_DEFINITIONS, describe_expert,
                              warn_legacy_expert_files)
from elgmf.gradcam import (compute_focus_scores_for_fold, compute_r0,
                              visualize_gradcam_cases, GradCAM,
                              compute_focus_score)
from elgmf.fusion import (ELGMFFusion, RejectOption, uniform_soft_voting,
                              hard_voting, best_single_expert,
                              static_weighted_fusion, confidence_only_fusion,
                              focus_only_fusion, stacking_fusion,
                              build_cost_matrix, expected_risk_loss)
from elgmf.metrics import (compute_classification_metrics,
                             compute_selective_metrics, compute_aurc,
                             compute_reject_per_class, analyze_focus_correctness,
                             compute_per_class_metrics,
                             plot_confusion_matrix, plot_risk_coverage_curves,
                             plot_weight_distributions, plot_ablation,
                             plot_reject_per_class, save_results_csv,
                             plot_baseline_comparison, plot_radar_comparison,
                             plot_ri_analysis, plot_matched_coverage_comparison)
from elgmf.stats_tests import (run_statistical_tests, run_friedman_test,
                             compute_summary_with_ci, plot_statistical_summary,
                             bootstrap_ci)
from elgmf.complexity import (RuntimeProfiler, compute_theoretical_complexity,
                             plot_runtime_comparison)

# -- Setup ----------------------------------------------------------------------
for d in [DATA_DIR, FEAT_DIR, MODEL_DIR, RESULT_DIR, FIG_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

_dev = os.environ.get("ELGMF_DEVICE", "").lower()
DEVICE = torch.device(_dev if _dev in ("cpu", "cuda") else ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"\n{'='*60}")
print(f"  ELGMF - Pipeline Experimental Complet")
print(f"  Device: {DEVICE}")
print(f"{'='*60}\n")

# -- Log file ------------------------------------------------------------------
log_path = os.path.join(LOG_DIR, "pipeline_log.txt")
class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj); f.flush()
    def flush(self):
        for f in self.files: f.flush()

log_file = open(log_path, 'w', encoding='utf-8', errors='replace')
sys.stdout = Tee(sys.__stdout__, log_file)
warn_legacy_expert_files()

# ==============================================================================
# ÉTAPE 1 - Dataset
# ==============================================================================
print("\n" + "="*50)
print("ÉTAPE 1 - Chargement du dataset")
print("="*50)

all_paths, all_labels, class_names, df_summary = load_dataset()
n_classes = len(class_names)
folds     = make_folds(all_paths, all_labels)

plot_dataset_summary(df_summary, class_names, all_labels)
save_dataset_table(df_summary, folds, all_labels)
print(df_summary.to_string(index=False))

cost_mat = build_cost_matrix(COST_MATRIX, class_names)

# ==============================================================================
# STRUCTURES DE COLLECTE DES RÉSULTATS
# ==============================================================================
fold_metrics    = {}   # {method: [metrics_fold_0, ..., metrics_fold_K]}
all_fold_weights = []  # weights ELGMF sur tous les folds
all_test_probs  = {}   # {method: concat probs sur tous les folds}
all_test_labels = []   # concat labels de test
all_test_decisions = []
profiler = RuntimeProfiler()

# Pour ablation
ablation_fold_metrics = {
    'A1_no_calib':      [],
    'A2_calib_only':    [],
    'A3_conf_only':     [],
    'A4_conf_focus':    [],
    'A5_reject':        [],
    'A6_risk_theta':    [],
}

# Pour RQ7
rq7_focus_scores = {}  # {expert: list concat}
rq7_preds        = {}  # {expert: list concat}
rq7_labels       = []

# Pour reliability diagrams
rel_before_all = {}  # {expert: (probs_concat, labels_concat)}
rel_after_all  = {}

# Accumulators for the supplementary analyses A, B and C
ri_acc_ok_all  = []   # R_i dominant sur cas acceptes corrects   (Analyse A)
ri_acc_err_all = []   # R_i dominant sur cas acceptes incorrects  (Analyse A)
ri_rej_all     = []   # R_i dominant sur cas rejetes              (Analyse A)
sensitivity_results = {'C_soft (1/2/4)': [], 'C_base (1/3/6)': [], 'C_severe (2/5/10)': []}  # Analyse C

# Initialiser les dicts de fold_metrics
method_names = ['Single_LBP_KNN', 'Single_GLCM_MLP',
                'Single_MobileNet_SVM', 'Single_EfficientNet_SVM',
                'Single_SqueezeNet_SVM',
                'Best_Single', 'B0_Hard_Voting',
                'B1_Uniform', 'B2_Static', 'B3_Conf_Only',
                'B4_Focus_Only', 'B6_Stacking', 'ELGMF']
for m in method_names:
    fold_metrics[m]   = []
    all_test_probs[m] = []

# ==============================================================================
# BOUCLE PRINCIPALE SUR LES FOLDS
# ==============================================================================
for fold_idx, fold in enumerate(folds):
    print(f"\n{'-'*50}")
    print(f"FOLD {fold_idx + 1}/{N_FOLDS}")
    print(f"  train={len(fold['train'])}, val_calib={len(fold['val_calib'])}, "
          f"val_tune={len(fold['val_tune'])}, test={len(fold['test'])}")
    print(f"{'-'*50}")

    # Donnees de ce fold
    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'val_tune':  (all_paths[fold['val_tune']],  all_labels[fold['val_tune']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]

    # -- 2. Features handcrafted ------------------------------------------------
    print("\n[2] Extraction features handcrafted...")
    t0 = time.time()
    hc_feats = extract_handcrafted_for_fold(all_paths, fold, fold_idx)
    profiler.record('LBP+GLCM extraction', time.time()-t0,
                    len(fold['train'])+len(fold['test']))

    # -- 3. CNN fine-tuning + embeddings ---------------------------------------
    print("\n[3] CNN fine-tuning et extraction d'embeddings...")
    cnn_models    = {}
    cnn_feat_dims = {}
    cnn_embs      = {}   # {backbone: {split: embs}}

    for bname in CNN_BACKBONES:
        print(f"\n  Backbone: {bname}")
        t0 = time.time()
        model, feat_dim, hist = finetune_cnn(
            bname,
            splits['train'][0], splits['train'][1],
            splits['val_calib'][0], splits['val_calib'][1],
            n_classes=n_classes, fold_idx=fold_idx, device=DEVICE
        )
        profiler.record(f'CNN finetune {bname}', time.time()-t0,
                        len(fold['train']))
        cnn_models[bname]    = model
        cnn_feat_dims[bname] = feat_dim

        # Extraire embeddings
        embs_fold = extract_embeddings_for_fold(
            bname, model, all_paths, fold, fold_idx, device=DEVICE)
        cnn_embs[bname] = embs_fold
        # Liberer la memoire GPU/RAM du modele apres extraction
        model.cpu()
        import gc; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # -- 4. Entrainement et calibration des experts ----------------------------
    print("\n[4] Entrainement et calibration des experts...")

    expert_pipes      = {}  # expert_name -> fitted pipeline
    expert_calib      = {}  # expert_name -> calibrated pipeline

    # Features par expert et split
    def get_features(expert_name, split_name):
        feat_key, _ = EXPERT_DEFINITIONS[expert_name]
        if feat_key == 'lbp':
            return hc_feats[split_name]['lbp']
        elif feat_key == 'glcm':
            return hc_feats[split_name]['glcm']
        else:  # CNN backbone
            return cnn_embs[feat_key][split_name]

    for exp_name in EXPERT_DEFINITIONS:
        print(f"\n  Expert: {exp_name}")
        X_tr  = get_features(exp_name, 'train')
        y_tr  = splits['train'][1]
        X_vc  = get_features(exp_name, 'val_calib')
        y_vc  = splits['val_calib'][1]

        t0 = time.time()
        pipe, tr_time = train_expert(exp_name, X_tr, y_tr, X_vc, y_vc,
                                     fold_idx=fold_idx)
        profiler.record(f'Train {exp_name}', time.time()-t0, len(y_tr))
        expert_pipes[exp_name] = pipe

        # Predictions non calibrees (pour reliability diagrams)
        X_test_feats = get_features(exp_name, 'test')
        probs_uncalib = predict_proba(pipe, X_test_feats)

        if exp_name not in rel_before_all:
            rel_before_all[exp_name] = ([], [])
        rel_before_all[exp_name][0].append(probs_uncalib)
        rel_before_all[exp_name][1].append(y_test)

        # Calibration layer: the classifier is frozen, one isotonic calibrator is fitted on all of Val-Calib, and
        # the layer of the expert (its own probabilities or the isotonic ones) is chosen by the log-loss on Val-Tune
        calib_pipe = calibrate_expert(pipe, X_vc, y_vc, exp_name, fold_idx,
                                      X_select=get_features(exp_name, 'val_tune'),
                                      y_select=splits['val_tune'][1])
        expert_calib[exp_name] = calib_pipe
        print(describe_expert(exp_name, pipe, calib_pipe, len(y_vc)))

        # Isotonic probabilities of every expert (figure 3, and the isotonic variant of the calibration-layer analysis)
        probs_isotonic = predict_proba(calib_pipe, X_test_feats, layer="isotonic")
        if exp_name not in rel_after_all:
            rel_after_all[exp_name] = ([], [])
        rel_after_all[exp_name][0].append(probs_isotonic)
        rel_after_all[exp_name][1].append(y_test)

    # -- 5. Grad-CAM focus scores -----------------------------------------------
    print("\n[5] Calcul des focus scores Grad-CAM...")
    t0 = time.time()
    focus_scores = compute_focus_scores_for_fold(
        cnn_models, all_paths, fold, fold_idx, device=DEVICE, method='gradcam')
    profiler.record('GradCAM focus scores', time.time()-t0, len(fold['test']))

    r0 = compute_r0(focus_scores, split='val_calib')

    # Focus dict pour val_tune et test
    def make_focus_dict(split_name):
        fd = {}
        for bname in CNN_BACKBONES:
            exp_name = [k for k, v in EXPERT_DEFINITIONS.items()
                       if v[0] == bname]
            if exp_name:
                fd[exp_name[0]] = focus_scores[bname][split_name]
        return fd

    focus_tune = make_focus_dict('val_tune')
    focus_test = make_focus_dict('test')

    # -- 6. Predictions calibrees pour val_tune et test -----------------------
    print("\n[6] Predictions calibrees sur val_tune et test...")

    def get_calib_probs(split_name):
        probs_dict = {}
        for exp_name, calib in expert_calib.items():
            X = get_features(exp_name, split_name)
            probs_dict[exp_name] = predict_proba(calib, X)
        return probs_dict

    probs_tune = get_calib_probs('val_tune')
    probs_test = get_calib_probs('test')
    y_tune     = splits['val_tune'][1]

    # Probabilities that the classifiers give by themselves (own layer) on Val-Tune, and the isotonic ones (with
    # those on the test images, computed below, they are kept in results/predictions/: A1, the isotonic variant and
    # the uniform baseline that votes on the own probabilities, with and without a temperature)
    probs_tune_base = {n: predict_proba(expert_pipes[n], get_features(n, 'val_tune'))
                       for n in expert_pipes}
    probs_tune_iso = {n: predict_proba(expert_calib[n], get_features(n, 'val_tune'), layer="isotonic")
                      for n in expert_calib}

    # Definir exp_names et listes de probs ici pour toutes les sections
    exp_names     = list(EXPERT_DEFINITIONS.keys())
    cnn_exp_names = [k for k, v in EXPERT_DEFINITIONS.items()
                     if v[0] in CNN_BACKBONES]
    probs_tune_list = [probs_tune[n] for n in exp_names]
    probs_test_list = [probs_test[n] for n in exp_names]

    # -- 7. Resultats experts individuels --------------------------------------
    print("\n[7] Évaluation experts individuels...")
    expert_to_method = {
        'lbp_knn':          'Single_LBP_KNN',
        'glcm_mlp':         'Single_GLCM_MLP',
        'mobilenet_svm':    'Single_MobileNet_SVM',
        'efficientnet_svm': 'Single_EfficientNet_SVM',
        'squeezenet_svm':   'Single_SqueezeNet_SVM',
    }
    val_f1_per_expert = {}
    for exp_name, method_key in expert_to_method.items():
        probs = probs_test[exp_name]
        m = compute_classification_metrics(y_test, probs, class_names)
        fold_metrics[method_key].append(m)
        all_test_probs[method_key].append(probs)
        val_f1_per_expert[exp_name] = np.mean([
            compute_classification_metrics(y_tune, probs_tune[exp_name],
                                           class_names)['Macro_F1']
        ])
        print(f"  {exp_name}: F1={m['Macro_F1']:.4f}, "
              f"ECE={m['ECE']:.4f}, AUC={m['Macro_AUC']:.4f}")

    # -- 7b. Best single expert + hard voting ---------------------------------
    print("\n[7b] Best single expert + Hard voting...")

    # Metriques val_tune par expert pour selectionner le meilleur
    val_tune_f1 = {
        exp: compute_classification_metrics(
            y_tune, probs_tune[exp], class_names)['Macro_F1']
        for exp in EXPERT_DEFINITIONS
    }

    # Best single expert (selection sur val_tune, evaluation sur test)
    P_best, best_exp_name = best_single_expert(
        probs_test, val_tune_f1, metric='Macro_F1')
    m_best = compute_classification_metrics(y_test, P_best, class_names)
    m_best.update(compute_selective_metrics(y_test, P_best, 0.5))
    fold_metrics['Best_Single'].append(m_best)
    all_test_probs['Best_Single'].append(P_best)
    print(f"  Best single: {best_exp_name} F1={m_best['Macro_F1']:.4f}")

    # Hard voting sur tous les experts
    P_hv = hard_voting(probs_test_list)
    m_hv = compute_classification_metrics(y_test, P_hv, class_names)
    m_hv.update(compute_selective_metrics(y_test, P_hv, 0.5))
    fold_metrics['B0_Hard_Voting'].append(m_hv)
    all_test_probs['B0_Hard_Voting'].append(P_hv)
    print(f"  Hard voting:   F1={m_hv['Macro_F1']:.4f}")

    # -- 8. Fusion ELGMF - tuning sur val_tune --------------------------------
    print("\n[8] Fusion ELGMF...")

    elgmf = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0,
                        expert_names=exp_names,
                        cnn_expert_names=cnn_exp_names)
    best_a, best_b = elgmf.tune(probs_tune_list, y_tune, focus_tune,
                                 ALPHA_VALUES, BETA_VALUES, cost_mat)

    P_elgmf, weights_elgmf = elgmf.predict_proba(probs_test_list, focus_test)

    # Rejet - tuning sur val_tune
    P_tune_elgmf, _ = elgmf.predict_proba(probs_tune_list, focus_tune)
    reject = RejectOption(cost_matrix=cost_mat, class_names=class_names,
                          min_coverage=MIN_COVERAGE)
    reject.tune_theta(P_tune_elgmf, y_tune, cost_mat)

    decisions, rejected_mask, confidence = reject.decide(P_elgmf)

    # -- Analyse A : R_i de l'expert dominant selon le statut de la decision ---
    dominant_idx = np.argmax(weights_elgmf, axis=1)
    Ri_dominant  = np.array([
        focus_test.get(exp_names[dominant_idx[k]], r0)
        if isinstance(focus_test.get(exp_names[dominant_idx[k]], r0), float)
        else float(np.mean(focus_test.get(exp_names[dominant_idx[k]], [r0])))
        for k in range(len(y_test))
    ])
    y_pred_hard  = P_elgmf.argmax(axis=1)
    mask_acc_ok  = (~rejected_mask) & (y_pred_hard == y_test)
    mask_acc_err = (~rejected_mask) & (y_pred_hard != y_test)
    mask_rej_A   = rejected_mask
    ri_acc_ok_all.extend(Ri_dominant[mask_acc_ok].tolist())
    ri_acc_err_all.extend(Ri_dominant[mask_acc_err].tolist())
    ri_rej_all.extend(Ri_dominant[mask_rej_A].tolist())
    print(f"  [Analyse A fold {fold_idx+1}]  R_i acc-ok={Ri_dominant[mask_acc_ok].mean():.3f}  "
          f"acc-err={Ri_dominant[mask_acc_err].mean():.3f}  "
          f"rejet={Ri_dominant[mask_rej_A].mean():.3f}")
    # --------------------------------------------------------------------------

    m_elgmf = compute_classification_metrics(y_test, P_elgmf, class_names)
    m_sel   = compute_selective_metrics(y_test, P_elgmf, reject.theta)
    m_elgmf.update(m_sel)
    fold_metrics['ELGMF'].append(m_elgmf)
    all_test_probs['ELGMF'].append(P_elgmf)
    all_fold_weights.append(weights_elgmf)
    all_test_decisions.extend(decisions.tolist())
    print(f"  ELGMF: F1={m_elgmf['Macro_F1']:.4f}, "
          f"AURC={m_elgmf['AURC']:.4f}, Coverage={m_sel['Coverage']:.4f}")

    # -- 9. Baselines de fusion -------------------------------------------------
    print("\n[9] Baselines de fusion...")

    # B1 Uniform
    P_b1 = uniform_soft_voting(probs_test_list)
    m_b1 = compute_classification_metrics(y_test, P_b1, class_names)
    fold_metrics['B1_Uniform'].append(m_b1)
    all_test_probs['B1_Uniform'].append(P_b1)

    # B2 Static weighted
    static_w = [val_f1_per_expert[n] for n in exp_names]
    P_b2 = static_weighted_fusion(probs_test_list, static_w)
    m_b2 = compute_classification_metrics(y_test, P_b2, class_names)
    fold_metrics['B2_Static'].append(m_b2)
    all_test_probs['B2_Static'].append(P_b2)

    # B3 Confidence only
    P_b3 = confidence_only_fusion(probs_test_list, alpha=best_a, r0=r0,
                                   expert_names=exp_names,
                                   cnn_names=cnn_exp_names)
    m_b3 = compute_classification_metrics(y_test, P_b3, class_names)
    fold_metrics['B3_Conf_Only'].append(m_b3)
    all_test_probs['B3_Conf_Only'].append(P_b3)

    # B4 Focus only
    P_b4 = focus_only_fusion(probs_test_list, focus_test, beta=best_b, r0=r0,
                              expert_names=exp_names, cnn_names=cnn_exp_names)
    m_b4 = compute_classification_metrics(y_test, P_b4, class_names)
    fold_metrics['B4_Focus_Only'].append(m_b4)
    all_test_probs['B4_Focus_Only'].append(P_b4)

    # B6 Stacking (entraine sur val_calib + val_tune pour plus de donnees)
    probs_calib_list = [predict_proba(expert_calib[n],
                        get_features(n, 'val_calib')) for n in exp_names]
    y_calib = splits['val_calib'][1]
    X_stack_train = [np.vstack([pc, pt])
                     for pc, pt in zip(probs_calib_list, probs_tune_list)]
    y_stack_train = np.concatenate([y_calib, y_tune])
    P_b6, meta_clf = stacking_fusion(
        X_stack_train, y_stack_train,
        probs_tune_list, y_tune,
        probs_test_list, clf_type='lr'
    )
    m_b6 = compute_classification_metrics(y_test, P_b6, class_names)
    fold_metrics['B6_Stacking'].append(m_b6)
    all_test_probs['B6_Stacking'].append(P_b6)

    # -- Analyse C : Sensibilite de la matrice de cout ----------------------
    _cost_variants = {
        'C_soft (1/2/4)':    {'glioma':[0,1,4,1],'meningioma':[1,0,4,1],
                               'notumor':[2,2,0,2],'pituitary':[1,1,4,0]},
        'C_base (1/3/6)':    COST_MATRIX,
        'C_severe (2/5/10)': {'glioma':[0,2,10,2],'meningioma':[2,0,10,2],
                               'notumor':[5,5,0,5],'pituitary':[2,2,10,0]},
    }
    for _vname, _cm_dict in _cost_variants.items():
        _cm_v = build_cost_matrix(_cm_dict, class_names)
        _rej_v = RejectOption(cost_matrix=_cm_v, class_names=class_names,
                              min_coverage=MIN_COVERAGE)
        _rej_v.tune_theta(P_tune_elgmf, y_tune, _cm_v)
        _dv, _rv, _ = _rej_v.decide(P_elgmf)
        _y_pred_v = P_elgmf.argmax(axis=1)
        _sel_acc_v = float((_y_pred_v[~_rv] == y_test[~_rv]).mean()) if (~_rv).sum() > 0 else 0.0
        sensitivity_results[_vname].append({
            'theta':    float(_rej_v.theta),
            'coverage': float((~_rv).mean()),
            'sel_acc':  _sel_acc_v,
        })
    # --------------------------------------------------------------------------

    print(f"  B0 Hard voting: F1={m_hv['Macro_F1']:.4f}")
    print(f"  B1 Uniform:     F1={m_b1['Macro_F1']:.4f}")
    print(f"  B2 Static:      F1={m_b2['Macro_F1']:.4f}")
    print(f"  B3 Conf-only:   F1={m_b3['Macro_F1']:.4f}")
    print(f"  B4 Focus-only:  F1={m_b4['Macro_F1']:.4f}")
    print(f"  B6 Stacking:    F1={m_b6['Macro_F1']:.4f}")

    # -- 10. Ablation study ----------------------------------------------------
    print("\n[10] Ablation study...")

    # A1 - no calibration layer: the five classifiers vote with the probabilities they give by themselves
    # (A2 is the same classifiers with the layer chosen on Val-Tune, so A1 and A2 differ by the layer only)
    probs_test_uncalib = {}
    probs_test_iso = {}
    for exp_name, pipe in expert_pipes.items():
        X = get_features(exp_name, 'test')
        probs_test_uncalib[exp_name] = predict_proba(pipe, X)
        probs_test_iso[exp_name] = predict_proba(expert_calib[exp_name], X, layer="isotonic")
    P_a1 = uniform_soft_voting([probs_test_uncalib[n] for n in exp_names])
    ablation_fold_metrics['A1_no_calib'].append(
        compute_classification_metrics(y_test, P_a1, class_names))

    # A2 - calibration seulement, pas de gating
    ablation_fold_metrics['A2_calib_only'].append(
        compute_classification_metrics(y_test, P_b1, class_names))

    # A3 - confidence only
    ablation_fold_metrics['A3_conf_only'].append(
        compute_classification_metrics(y_test, P_b3, class_names))

    # A4 - confidence + focus (ELGMF sans rejet)
    ablation_fold_metrics['A4_conf_focus'].append(
        compute_classification_metrics(y_test, P_elgmf, class_names))

    # A5 - + reject (theta fixe 0.5)
    reject_a5 = RejectOption(theta=0.5)
    d_a5, rej_a5, _ = reject_a5.decide(P_elgmf)
    m_a5 = compute_classification_metrics(y_test[~rej_a5], P_elgmf[~rej_a5],
                                          class_names) if (~rej_a5).sum() > 0 \
           else compute_classification_metrics(y_test, P_elgmf, class_names)
    m_a5.update(compute_selective_metrics(y_test, P_elgmf, 0.5))
    ablation_fold_metrics['A5_reject'].append(m_a5)

    # A6 - + threshold theta (full ELGMF)
    m_a6 = m_elgmf.copy()
    ablation_fold_metrics['A6_risk_theta'].append(m_a6)

    # -- 11. RQ7 : correlation focus/justesse ----------------------------------
    print("\n[11] Donnees pour RQ7...")
    for bname in CNN_BACKBONES:
        exp_name = [k for k,v in EXPERT_DEFINITIONS.items()
                    if v[0] == bname][0]
        if exp_name not in rq7_focus_scores:
            rq7_focus_scores[exp_name] = []
            rq7_preds[exp_name]        = []
        rq7_focus_scores[exp_name].extend(
            focus_scores[bname]['test'].tolist())
        rq7_preds[exp_name].extend(
            probs_test[exp_name].argmax(axis=1).tolist())
    rq7_labels.extend(y_test.tolist())

    # -- 12. Grad-CAM qualitatif ------------------------------------------------
    if fold_idx == 0:
        print("\n[12] Visualisation Grad-CAM qualitative...")
        test_paths = all_paths[fold['test']]
        test_labels = all_labels[fold['test']]
        # Selectionner des cas : correct, incorrect, rejete
        correct_mask   = decisions == y_test
        incorrect_mask = (decisions != y_test) & (decisions != -1)
        rejected_mask_vis = decisions == -1

        case_indices = []
        for mask in [correct_mask, incorrect_mask, rejected_mask_vis]:
            idx_list = np.where(mask)[0]
            if len(idx_list) > 0:
                case_indices.append(idx_list[0])

        # Completer si necessaire
        while len(case_indices) < GRADCAM_N_EXAMPLES:
            case_indices.append(np.random.randint(len(y_test)))

        case_indices = list(set(case_indices))[:GRADCAM_N_EXAMPLES]
        test_paths_full = np.array([all_paths[fold['test'][i]]
                                    for i in range(len(fold['test']))])
        test_labels_full = all_labels[fold['test']]

        # Labels de ligne dans l'ordre : correct, incorrect, rejeté
        row_labels_vis = []
        for mask in [correct_mask, incorrect_mask, rejected_mask_vis]:
            if np.any(mask):
                row_labels_vis.append(
                    'Correctly classified' if mask is correct_mask
                    else 'Misclassified' if mask is incorrect_mask
                    else 'Rejected'
                )

        visualize_gradcam_cases(
            cases=case_indices,
            cnn_models=cnn_models,
            all_paths=test_paths_full,
            all_labels=test_labels_full,
            class_names=class_names,
            fold_idx=fold_idx,
            device=DEVICE,
            row_labels=row_labels_vis
        )

    # -- 13. Per-image predictions of every method (released with the paper) ----
    # One file per fold in results/predictions/. The deep-ensemble, external-validation and
    # head-versus-SVM scripts read these files, so that they use exactly the predictions of this run.
    pred_dir = os.path.join(RESULT_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    dump = dict(
        fold=np.int32(fold_idx),
        idx_val_calib=fold['val_calib'], idx_val_tune=fold['val_tune'], idx_test=fold['test'],
        y_tune=y_tune, y_test=y_test,
        alpha=best_a, beta=best_b, theta=reject.theta, r0=r0,
        expert_names=np.array(exp_names), cnn_expert_names=np.array(cnn_exp_names),
        P_ELGMF=P_elgmf, W_ELGMF=weights_elgmf, P_ELGMF_tune=P_tune_elgmf,
        decisions=decisions, confidence=confidence,
        P_Best_Single=P_best, P_B0_Hard_Voting=P_hv, P_B1_Uniform=P_b1, P_B2_Static=P_b2,
        P_B3_Conf_Only=P_b3, P_B4_Focus_Only=P_b4, P_B6_Stacking=P_b6, P_A1_no_calib=P_a1,
        best_single_name=best_exp_name)
    for _n in exp_names:
        dump["tune_" + _n] = probs_tune[_n]                      # the layer chosen on Val-Tune (the experts of ELGMF)
        dump["test_" + _n] = probs_test[_n]
        dump["base_tune_" + _n] = probs_tune_base[_n]            # own probabilities of the classifier
        dump["base_test_" + _n] = probs_test_uncalib[_n]
        dump["iso_tune_" + _n] = probs_tune_iso[_n]              # isotonic probabilities (always)
        dump["iso_test_" + _n] = probs_test_iso[_n]
        _c = expert_calib[_n]
        dump["layer_" + _n] = np.array(_c.layer)                 # "own" or "isotonic"
        dump["ll_own_" + _n] = np.float64(_c.log_loss.get("own", np.nan))   # log-loss on Val-Tune behind the choice
        dump["ll_iso_" + _n] = np.float64(_c.log_loss.get("isotonic", np.nan))
    for _n in cnn_exp_names:
        dump["focus_tune_" + _n] = focus_tune[_n]
        dump["focus_test_" + _n] = focus_test[_n]
    np.savez_compressed(os.path.join(pred_dir, f"fold{fold_idx}.npz"), **dump)

    print(f"\n  v Fold {fold_idx+1} termine")

# AURC of every method (the baselines B1 to B6 were stored without it, which printed 0.0000 in Table 4)
for _m, _vals in fold_metrics.items():
    for _f, _v in enumerate(_vals):
        if 'AURC' not in _v and _m in all_test_probs and len(all_test_probs[_m]) > _f:
            _v['AURC'] = compute_aurc(all_labels[folds[_f]['test']], all_test_probs[_m][_f])[0]

# ==============================================================================
# ÉTAPE FINALE - Agregation et generation des resultats
# ==============================================================================
print(f"\n{'='*50}")
print("AGRÉGATION DES RÉSULTATS")
print(f"{'='*50}")

# Concatener toutes les probs de test
y_all_test = all_labels[np.concatenate([fold['test'] for fold in folds])]
for m in method_names:
    if all_test_probs[m]:
        all_test_probs[m] = np.vstack(all_test_probs[m])

all_weights_concat = np.vstack(all_fold_weights) if all_fold_weights else None
all_decisions_arr  = np.array(all_test_decisions)

# -- Table 3 : Experts individuels --------------------------------------------
print("\n[Table 3] Single expert results...")
single_methods = [k for k in method_names if k.startswith('Single_')]
rows_t3 = []
for m in single_methods:
    vals = fold_metrics[m]
    row = {'Method': m.replace('Single_', '')}
    for metric in ['Accuracy', 'Balanced_Accuracy', 'Macro_F1', 'Macro_AUC',
                   'ECE', 'NLL', 'Brier']:
        scores = [v.get(metric, np.nan) for v in vals]
        mean, lo, hi = bootstrap_ci([s for s in scores if not np.isnan(s)]
                                     or [0])
        row[metric] = f"{mean:.4f} +- {np.std(scores):.4f}"
    rows_t3.append(row)
df_t3 = pd.DataFrame(rows_t3)
df_t3_display = df_t3.rename(columns={
    'Accuracy':          'Accuracy (up)',
    'Balanced_Accuracy': 'Bal.Acc (up)',
    'Macro_F1':          'Macro-F1 (up)',
    'Macro_AUC':         'Macro-AUC (up)',
    'ECE':               'ECE (down)',
    'NLL':               'NLL (down)',
    'Brier':             'Brier (down)',
})
save_results_csv(df_t3, "table3_single_expert_results")
save_results_csv(df_t3_display, "table3_single_expert_results_with_arrows")
print(df_t3_display.to_string(index=False))

# -- Table 4 : Fusion baselines ------------------------------------------------
print("\n[Table 4] Fusion baseline comparison (avec directions metriques)...")
# Table 3 and 4: the metric directions (arrows) are carried by the column names of the CSV
fusion_methods = ['Best_Single', 'B0_Hard_Voting', 'B1_Uniform',
                  'B2_Static', 'B3_Conf_Only',
                  'B4_Focus_Only', 'B6_Stacking', 'ELGMF']
rows_t4 = []
for m in fusion_methods:
    vals = fold_metrics[m]
    row = {'Method': m}
    for metric in ['Accuracy', 'Balanced_Accuracy', 'Macro_F1',
                   'Macro_AUC', 'ECE', 'AURC']:
        scores = [v.get(metric, np.nan) for v in vals]
        valid  = [s for s in scores if not np.isnan(s)]
        mean, lo, hi = bootstrap_ci(valid or [0])
        row[metric] = f"{mean:.4f} +- {np.std(valid or [0]):.4f}"
    rows_t4.append(row)
df_t4 = pd.DataFrame(rows_t4)
# Renommer les colonnes avec les fleches pour le papier (R1 suggestion)
df_t4_display = df_t4.rename(columns={
    'Accuracy':          'Accuracy (up)',
    'Balanced_Accuracy': 'Bal.Acc (up)',
    'Macro_F1':          'Macro-F1 (up)',
    'Macro_AUC':         'Macro-AUC (up)',
    'ECE':               'ECE (down)',
    'AURC':              'AURC (down)',
})
save_results_csv(df_t4, "table4_fusion_comparison")
save_results_csv(df_t4_display, "table4_fusion_comparison_with_arrows")
print(df_t4_display.to_string(index=False))

# -- Table 5 : Ablation --------------------------------------------------------
print("\n[Table 5] Ablation study...")
rows_t5 = []
for config_name, vals in ablation_fold_metrics.items():
    row = {'Configuration': config_name}
    for metric in ['Balanced_Accuracy', 'Macro_F1', 'ECE', 'AURC',
                   'Coverage', 'Sel_Accuracy', 'Sel_Risk']:
        scores = [v.get(metric, np.nan) for v in vals]
        valid  = [s for s in scores if not np.isnan(s)]
        if valid:
            row[metric] = f"{np.mean(valid):.4f} +- {np.std(valid):.4f}"
        else:
            row[metric] = 'N/A'
    rows_t5.append(row)
df_t5 = pd.DataFrame(rows_t5)
save_results_csv(df_t5, "table5_ablation")
print(df_t5.to_string(index=False))

# -- Table 6 : Prediction selective -------------------------------------------
print("\n[Table 6] Selective prediction results...")
rows_t6 = []
for m in ['ELGMF', 'Best_Single', 'B0_Hard_Voting',
             'B1_Uniform', 'B3_Conf_Only', 'B6_Stacking']:
    vals = fold_metrics[m]
    row = {'Method': m}
    for metric in ['Coverage', 'Sel_Accuracy', 'Sel_Risk', 'AURC', 'E_AURC']:
        scores = [v.get(metric, np.nan) for v in vals]
        valid  = [s for s in scores if not np.isnan(s)]
        row[metric] = f"{np.mean(valid):.4f}" if valid else 'N/A'
    rows_t6.append(row)
df_t6 = pd.DataFrame(rows_t6)
save_results_csv(df_t6, "table6_selective_prediction")
print(df_t6.to_string(index=False))

# -- Table 7 : Tests statistiques ---------------------------------------------
print("\n[Table 7] Statistical tests...")
df_stats = run_statistical_tests(fold_metrics,
    metric_keys=['Macro_F1', 'Balanced_Accuracy', 'ECE', 'AURC'])
if len(df_stats) > 0:
    save_results_csv(df_stats, "table7_statistical_tests")
    print(df_stats.to_string(index=False))
    plot_statistical_summary(df_stats)

friedman_res = run_friedman_test(fold_metrics, metric='Macro_F1')
print(f"\n  Friedman test (Macro_F1): {friedman_res}")

# -- Table 8 : Complexite computationnelle ------------------------------------
print("\n[Table 8] Computational complexity...")
df_runtime   = profiler.summary()
df_theory    = compute_theoretical_complexity(n_classes)
save_results_csv(df_runtime, "table8_runtime")
save_results_csv(df_theory,  "table8_theoretical_complexity")
plot_runtime_comparison(df_runtime)
print(df_runtime.to_string(index=False))

# -- Table 9 : Rejets par classe -----------------------------------------------
print("\n[Table 9] Reject distribution per class...")
df_reject = compute_reject_per_class(y_all_test, all_decisions_arr,
                                     class_names)
save_results_csv(df_reject, "table9_reject_per_class")
plot_reject_per_class(df_reject)
print(df_reject.to_string(index=False))

# -- Resume global avec CI -----------------------------------------------------
df_summary_ci = compute_summary_with_ci(fold_metrics)
save_results_csv(df_summary_ci, "table_summary_with_CI")


# -- Table 3b : Per-class metrics ELGMF ---------------------------------------
print("\n[Table 3b] Per-class metrics ELGMF...")
if len(all_test_probs['ELGMF']) > 0 and isinstance(all_test_probs['ELGMF'], np.ndarray):
    df_perclass = compute_per_class_metrics(
        y_all_test, all_test_probs['ELGMF'], class_names)
    save_results_csv(df_perclass, "table3b_perclass_metrics_ELGMF")
    print(df_perclass.to_string(index=False))

    # Per-class pour chaque baseline aussi
    for method in ['B1_Uniform', 'B3_Conf_Only', 'B6_Stacking']:
        if isinstance(all_test_probs.get(method), np.ndarray):
            df_pc = compute_per_class_metrics(
                y_all_test, all_test_probs[method], class_names)
            save_results_csv(df_pc, f"table3b_perclass_{method}")

# -- Figure 2 : Confusion matrix ELGMF ----------------------------------------
print("\n[Figure 2] Confusion matrix ELGMF...")
if len(all_test_probs['ELGMF']) > 0:
    y_pred_elgmf = all_test_probs['ELGMF'].argmax(axis=1)
    plot_confusion_matrix(y_all_test, y_pred_elgmf, class_names)

# -- Figure 3 : Reliability diagrams ------------------------------------------
print("\n[Figure 3] Reliability diagrams...")
rel_before_concat = {}
rel_after_concat  = {}
for exp_name in EXPERT_DEFINITIONS:
    if exp_name in rel_before_all:
        pb = np.vstack(rel_before_all[exp_name][0])
        lb = np.concatenate(rel_before_all[exp_name][1])
        rel_before_concat[exp_name] = (pb, lb)
    if exp_name in rel_after_all:
        pa = np.vstack(rel_after_all[exp_name][0])
        la = np.concatenate(rel_after_all[exp_name][1])
        rel_after_concat[exp_name] = (pa, la)
plot_reliability_diagrams(rel_before_concat, rel_after_concat,
                          ['lbp_knn', 'mobilenet_svm', 'efficientnet_svm'],
                          row_titles=("Own probabilities of the classifier", "Isotonic regression"))

# -- Figure 4 : Risk-Coverage curves ------------------------------------------
print("\n[Figure 4] Risk-coverage curves...")
rc_methods = {
    'ELGMF':      all_test_probs['ELGMF'],
    'B1_Uniform': all_test_probs['B1_Uniform'],
    'B3_Conf':    all_test_probs['B3_Conf_Only'],
    'B6_Stack':   all_test_probs['B6_Stacking'],
}
rc_methods = {k: v for k, v in rc_methods.items()
              if isinstance(v, np.ndarray) and len(v) > 0}
if rc_methods:
    plot_risk_coverage_curves(rc_methods, y_all_test, class_names,
                              operating_coverage=float((all_decisions_arr != -1).mean()))

# -- Analyse B : comparison at the coverage of ELGMF (pooled over the five folds) ----------------------------
_target_cov = round(float((all_decisions_arr != -1).mean()), 3)
print(f"\n[Analyse B] Selective risk at the coverage of ELGMF ({_target_cov * 100:.1f} %)")
_rc_ext = {
    'ELGMF':       all_test_probs['ELGMF'],
    'Best_Single': all_test_probs['Best_Single'],
    'B0_Hard':     all_test_probs['B0_Hard_Voting'],
    'B1_Uniform':  all_test_probs['B1_Uniform'],
    'B3_Conf':     all_test_probs['B3_Conf_Only'],
    'B6_Stacking': all_test_probs['B6_Stacking'],
}
_analyse_b_rows = []
for _mname, _probs in _rc_ext.items():
    if not isinstance(_probs, np.ndarray) or len(_probs) == 0:
        continue
    _conf  = _probs.max(axis=1)
    _order = np.argsort(-_conf)
    _n     = len(y_all_test)
    _n_acc = max(1, int(_target_cov * _n))
    _theta_m = float(_conf[_order[_n_acc - 1]])
    _accepted = _conf >= _theta_m
    _ypred    = _probs.argmax(axis=1)
    _risk_m   = float(1.0 - (_ypred[_accepted] == y_all_test[_accepted]).mean())
    _cov_m    = float(_accepted.mean())
    _analyse_b_rows.append({'Method': _mname,
                            'Coverage_fixed': f"{_cov_m:.3f}",
                            'Theta_used':     f"{_theta_m:.3f}",
                            'Selective_Risk':  f"{_risk_m*100:.2f}%"})
    print(f"  {_mname:20s}: coverage={_cov_m:.3f}  theta={_theta_m:.3f}  "
          f"selective_risk={_risk_m*100:.2f}%")
_df_b = pd.DataFrame(_analyse_b_rows)
save_results_csv(_df_b, "analyse_B_matched_coverage")

# -- Analyse A : rapport final sur tous les folds ------------------------------
print("\n[Analyse A] R_i moyen de l'expert dominant par statut de decision")
_ri_ok  = float(np.mean(ri_acc_ok_all))  if ri_acc_ok_all  else float('nan')
_ri_err = float(np.mean(ri_acc_err_all)) if ri_acc_err_all else float('nan')
_ri_rej = float(np.mean(ri_rej_all))     if ri_rej_all     else float('nan')
print(f"  Accepte correct  : {_ri_ok:.4f}  (n={len(ri_acc_ok_all)})")
print(f"  Accepte errone   : {_ri_err:.4f}  (n={len(ri_acc_err_all)})")
print(f"  Rejete           : {_ri_rej:.4f}  (n={len(ri_rej_all)})")
_df_a = pd.DataFrame([{'Status': 'Accepted_Correct',   'Ri_mean': _ri_ok,  'N': len(ri_acc_ok_all)},
                       {'Status': 'Accepted_Incorrect', 'Ri_mean': _ri_err, 'N': len(ri_acc_err_all)},
                       {'Status': 'Rejected',           'Ri_mean': _ri_rej, 'N': len(ri_rej_all)}])
save_results_csv(_df_a, "analyse_A_Ri_by_decision_status")

# -- Analyse C : rapport final sensibilite cout --------------------------------
print("\n[Analyse C] Sensibilite de la matrice de cout")
_df_c_rows = []
for _vname, _vlist in sensitivity_results.items():
    if _vlist:
        _df_c_rows.append({
            'Cost_variant': _vname,
            'Theta_mean':   f"{np.mean([v['theta']    for v in _vlist]):.3f}",
            'Coverage_mean':f"{np.mean([v['coverage'] for v in _vlist]):.3f}",
            'Sel_Acc_mean': f"{np.mean([v['sel_acc']  for v in _vlist])*100:.2f}%",
        })
        print(f"  {_vname}: theta={np.mean([v['theta'] for v in _vlist]):.3f}  "
              f"cov={np.mean([v['coverage'] for v in _vlist]):.3f}  "
              f"sel_acc={np.mean([v['sel_acc'] for v in _vlist])*100:.2f}%")
if _df_c_rows:
    save_results_csv(pd.DataFrame(_df_c_rows), "analyse_C_cost_sensitivity")

# -- Figure Analyse A : R_i par statut ----------------------------------------
print("\n[Figure Analyse A] Focus score by decision status...")
if ri_acc_ok_all or ri_acc_err_all or ri_rej_all:
    plot_ri_analysis(ri_acc_ok_all, ri_acc_err_all, ri_rej_all)

# -- Figure Analyse B : comparaison a couverture fixee ------------------------
print("\n[Figure Analyse B] Matched coverage comparison...")
try:
    _df_b_fig = pd.read_csv(os.path.join(RESULT_DIR, 'analyse_B_matched_coverage.csv'))
    plot_matched_coverage_comparison(_df_b_fig)
except Exception:
    pass

# -- Figure 5 : Poids ---------------------------------------------------------
print("\n[Figure 5] Weight distributions...")
if all_weights_concat is not None:
    plot_weight_distributions(all_weights_concat,
                              list(EXPERT_DEFINITIONS.keys()))


# -- Figure : ELGMF vs Baselines (barplot comparatif) --------------------------
print("\n[Figure] ELGMF vs Baselines comparison...")
plot_baseline_comparison(fold_metrics)

# -- Figure : Radar chart multi-dimensionnel -----------------------------------
print("\n[Figure] Radar comparison...")
plot_radar_comparison(fold_metrics)

# -- Figure 7 : Ablation ------------------------------------------------------
print("\n[Figure 7] Ablation plot...")
ablation_mean = {}
for config_name, vals in ablation_fold_metrics.items():
    if vals:
        ablation_mean[config_name] = {
            k: np.nanmean([v.get(k, np.nan) for v in vals])
            for k in ['Balanced_Accuracy', 'Macro_F1', 'ECE', 'AURC']
        }
plot_ablation(ablation_mean)

# -- Figure 9 : RQ7 ------------------------------------------------------------
print("\n[Figure 9 / RQ7] Focus score vs correctness...")
rq7_focus_np = {k: np.array(v) for k, v in rq7_focus_scores.items()}
rq7_preds_np = {k: np.array(v) for k, v in rq7_preds.items()}
rq7_labels_np = np.array(rq7_labels)
cnn_exp_list  = [k for k in EXPERT_DEFINITIONS
                 if EXPERT_DEFINITIONS[k][0] in CNN_BACKBONES]
df_rq7 = analyze_focus_correctness(rq7_focus_np, rq7_preds_np,
                                    rq7_labels_np, cnn_exp_list, class_names)
save_results_csv(df_rq7, "rq7_focus_correctness_correlation")
print("\n  RQ7 - Correlation focus/justesse :")
print(df_rq7.to_string(index=False))

# ==============================================================================
# RÉSUMÉ FINAL
# ==============================================================================
print(f"\n{'='*60}")
print("  PIPELINE TERMINÉ")
print(f"{'='*60}")
print(f"\n  Resultats sauvegardes dans : {RESULT_DIR}")
print(f"  Figures sauvegardees dans  : {FIG_DIR}")
print(f"  Logs sauvegardes dans      : {LOG_DIR}")

print("\n  ELGMF - Performances finales (moyenne sur folds) :")
for metric in ['Accuracy', 'Balanced_Accuracy', 'Macro_F1',
               'Macro_AUC', 'ECE', 'AURC']:
    scores = [v.get(metric, np.nan) for v in fold_metrics['ELGMF']]
    valid  = [s for s in scores if not np.isnan(s)]
    if valid:
        mean, lo, hi = bootstrap_ci(valid)
        print(f"  {metric:20s}: {mean:.4f} +- {np.std(valid):.4f} "
              f"[95% CI: {lo:.4f}-{hi:.4f}]")

print("\n  Fichiers generes :")
for f in sorted(os.listdir(RESULT_DIR)):
    print(f"    results/{f}")
for f in sorted(os.listdir(FIG_DIR)):
    print(f"    figures/{f}")

log_file.close()
sys.stdout = sys.__stdout__
print(f"\n  v Log sauvegarde : {log_path}")
