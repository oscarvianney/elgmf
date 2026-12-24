"""
ELGMF -- Ablation sur les experts (Expert Pool Ablation)
Demontre que le gating adaptatif est ROBUSTE aux experts faibles
contrairement au soft-voting uniforme.

Configurations testees :
  - CNNs only   : {E3 MobileNet, E4 EfficientNet, E5 SqueezeNet}
  - CNNs + LBP  : {E1 LBP, E3, E4, E5}
  - CNNs + GLCM : {E2 GLCM, E3, E4, E5}
  - Full        : {E1, E2, E3, E4, E5}

Methodes comparees pour chaque configuration :
  - B1 Uniform Soft Voting
  - B3 Confidence-Only Gating
  - ELGMF (gating adaptatif complet)

Hypothese cle : quand on ajoute GLCM (expert faible),
  B1 se degrade  =>  gating uniforme ne filtre pas les experts faibles
  ELGMF reste stable => gating adaptatif filtre automatiquement

Usage : python run_expert_ablation.py
Prerequis : features et modeles en cache depuis run_pipeline.py
"""

import os, sys, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf.config import *
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_handcrafted_for_fold
from elgmf.cnn_expert import extract_embeddings_for_fold, build_cnn, finetune_cnn
from elgmf.experts import (train_expert, calibrate_expert, predict_proba,
                              EXPERT_DEFINITIONS, CNN_EXPERTS)
from elgmf.gradcam import compute_focus_scores_for_fold, compute_r0
from elgmf.fusion import (ELGMFFusion, RejectOption, build_cost_matrix,
                              uniform_soft_voting, confidence_only_fusion)
from elgmf.metrics import (compute_classification_metrics,
                              compute_selective_metrics, save_results_csv)
import torch

# -- Configuration --------------------------------------------------------------
for d in [RESULT_DIR, FIG_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COST_MAT = build_cost_matrix(COST_MATRIX, CLASS_NAMES)

# Temperature unique, reglee sur Val-Tune apres la fusion (lignes +T de l'ablation des pools)
from scipy.optimize import minimize_scalar

def fit_temperature(Pm, y):
    z = np.log(np.clip(Pm.astype(np.float64), 1e-12, 1.0))
    def nll(logT):
        s = z / np.exp(logT)
        s = s - s.max(axis=1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))

def apply_temperature(Pm, T):
    z = np.log(np.clip(Pm.astype(np.float64), 1e-12, 1.0)) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

# Sous-ensembles d'experts a tester
# Chaque entree : (label, liste des noms d'experts)
EXPERT_SUBSETS = {
    'CNNs only':  ['mobilenet_svm', 'efficientnet_svm', 'squeezenet_svm'],
    'CNNs + LBP': ['lbp_knn', 'mobilenet_svm', 'efficientnet_svm', 'squeezenet_svm'],
    'CNNs + GLCM':['glcm_mlp', 'mobilenet_svm', 'efficientnet_svm', 'squeezenet_svm'],
    'Full (all)': ['lbp_knn', 'glcm_mlp', 'mobilenet_svm', 'efficientnet_svm',
                   'squeezenet_svm'],
}

# Methodes de fusion
FUSION_METHODS = ['B1_Uniform', 'B3_Conf_Only', 'ELGMF']

# Resultats accumules
# dict[(subset_label, method)] -> list of fold metric dicts
results_all = {(s, m): [] for s in EXPERT_SUBSETS for m in FUSION_METHODS}
results_T   = {(s, m): [] for s in EXPERT_SUBSETS for m in ('B1_Uniform+T', 'ELGMF+T')}

print(f"\n{'='*65}")
print(f"  ELGMF -- Expert Pool Ablation Study")
print(f"  {len(EXPERT_SUBSETS)} subsets x {len(FUSION_METHODS)} methods ="
      f" {len(EXPERT_SUBSETS)*len(FUSION_METHODS)} configurations")
print(f"  Device: {DEVICE}")
print(f"{'='*65}\n")

# -- Dataset -------------------------------------------------------------------
all_paths, all_labels, class_names, _ = load_dataset()
folds = make_folds(all_paths, all_labels)

# -- Boucle folds --------------------------------------------------------------
for fold_idx, fold in enumerate(folds):
    print(f"\n{'-'*50}")
    print(f"FOLD {fold_idx+1}/{N_FOLDS}")
    print(f"{'-'*50}")

    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'val_tune':  (all_paths[fold['val_tune']],  all_labels[fold['val_tune']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]
    y_tune = splits['val_tune'][1]

    # -- Features (cache) ------------------------------------------------------
    print("  [1] Features handcrafted (cache)...")
    hc_feats = extract_handcrafted_for_fold(all_paths, fold, fold_idx)

    print("  [2] Embeddings CNN (cache)...")
    cnn_models, cnn_embs = {}, {}
    for bname in CNN_BACKBONES:
        model_path = os.path.join(MODEL_DIR, f'{bname}_fold{fold_idx}.pt')
        if os.path.exists(model_path):
            model, _, _ = build_cnn(bname, n_classes=len(class_names), pretrained=False)
            model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            model.eval()
        else:
            print(f"    Entrainement {bname}...")
            model, _, _ = finetune_cnn(
                bname,
                splits['train'][0], splits['train'][1],
                splits['val_calib'][0], splits['val_calib'][1],
                n_classes=len(class_names), fold_idx=fold_idx, device=DEVICE)
        cnn_models[bname] = model
        cnn_embs[bname] = extract_embeddings_for_fold(
            bname, model, all_paths, fold, fold_idx, device=DEVICE)
        model.cpu()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    def get_features(expert_name, split_name):
        feat_key, _ = EXPERT_DEFINITIONS[expert_name]
        if feat_key == 'lbp':
            return hc_feats[split_name]['lbp']
        elif feat_key == 'glcm':
            return hc_feats[split_name]['glcm']
        else:
            return cnn_embs[feat_key][split_name]

    # -- Entrainement + calibration de TOUS les experts ------------------------
    print("  [3] Entrainement + calibration de tous les experts...")
    expert_pipes, expert_calib = {}, {}
    for exp_name in EXPERT_DEFINITIONS:
        X_tr = get_features(exp_name, 'train');  y_tr = splits['train'][1]
        X_vc = get_features(exp_name, 'val_calib'); y_vc = splits['val_calib'][1]
        pipe, _ = train_expert(exp_name, X_tr, y_tr, X_vc, y_vc, fold_idx=fold_idx)
        expert_pipes[exp_name] = pipe
        expert_calib[exp_name] = calibrate_expert(pipe, X_vc, y_vc,
                                                   exp_name, fold_idx)

    # -- Grad-CAM focus scores -------------------------------------------------
    print("  [4] Focus scores Grad-CAM...")
    focus_scores = compute_focus_scores_for_fold(
        cnn_models, all_paths, fold, fold_idx, device=DEVICE)
    r0 = compute_r0(focus_scores, split='val_calib')

    cnn_exp_map = {k: v[0] for k, v in EXPERT_DEFINITIONS.items()
                   if v[0] in CNN_BACKBONES}

    def make_focus_dict(split_name):
        fd = {}
        for exp_name, bname in cnn_exp_map.items():
            fd[exp_name] = focus_scores[bname][split_name]
        return fd

    focus_tune = make_focus_dict('val_tune')
    focus_test = make_focus_dict('test')

    # Probabilites calibrees pour tous les experts
    def get_probs(exp_name, split_name):
        return predict_proba(expert_calib[exp_name], get_features(exp_name, split_name))

    # -- Boucle sur les sous-ensembles d'experts -------------------------------
    print("  [5] Ablation sur les sous-ensembles d'experts...")

    for subset_label, subset_names in EXPERT_SUBSETS.items():

        # Filtrer les experts presents dans ce sous-ensemble
        probs_tune_sub = [get_probs(n, 'val_tune') for n in subset_names]
        probs_test_sub = [get_probs(n, 'test')     for n in subset_names]

        focus_tune_sub = {n: focus_tune.get(n, r0) for n in subset_names}
        focus_test_sub = {n: focus_test.get(n, r0) for n in subset_names}

        cnn_names_sub = [n for n in subset_names if n in cnn_exp_map]

        # Valeur de confiance par expert sur val_tune pour Best Single
        val_f1_sub = {n: compute_classification_metrics(
                         y_tune, get_probs(n,'val_tune'), class_names)['Macro_F1']
                      for n in subset_names}

        # -- B1 Uniform ------------------------------------------------------
        P_b1 = uniform_soft_voting(probs_test_sub)
        m_b1 = compute_classification_metrics(y_test, P_b1, class_names)
        results_all[(subset_label, 'B1_Uniform')].append(m_b1)

        # -- ELGMF (regle en premier : B3 reprend son alpha) -------------------
        elgmf_sub = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0,
                                 expert_names=subset_names,
                                 cnn_expert_names=cnn_names_sub)
        elgmf_sub.tune(probs_tune_sub, y_tune, focus_tune_sub,
                       ALPHA_VALUES, BETA_VALUES, COST_MAT)

        # -- B3 Confidence-Only (alpha regle du pool, beta = 0) -----------------
        P_b3 = confidence_only_fusion(probs_test_sub, alpha=elgmf_sub.alpha, r0=r0,
                                      expert_names=subset_names,
                                      cnn_names=cnn_names_sub)
        m_b3 = compute_classification_metrics(y_test, P_b3, class_names)
        results_all[(subset_label, 'B3_Conf_Only')].append(m_b3)

        P_elgmf_sub, _ = elgmf_sub.predict_proba(probs_test_sub, focus_test_sub)
        P_tune_elgmf_sub, _ = elgmf_sub.predict_proba(
            probs_tune_sub, focus_tune_sub)

        reject_sub = RejectOption(cost_matrix=COST_MAT, class_names=class_names,
                                  min_coverage=MIN_COVERAGE)
        reject_sub.tune_theta(P_tune_elgmf_sub, y_tune, COST_MAT)
        _, rej_mask, _ = reject_sub.decide(P_elgmf_sub)

        m_elgmf = compute_classification_metrics(y_test, P_elgmf_sub, class_names)
        m_sel   = compute_selective_metrics(y_test, P_elgmf_sub, reject_sub.theta)
        m_elgmf.update(m_sel)
        results_all[(subset_label, 'ELGMF')].append(m_elgmf)

        # -- B1 + T et ELGMF + T : une temperature par pool et par pli, reglee sur Val-Tune
        T_b1 = fit_temperature(uniform_soft_voting(probs_tune_sub), y_tune)
        results_T[(subset_label, 'B1_Uniform+T')].append(
            compute_classification_metrics(y_test, apply_temperature(P_b1, T_b1), class_names))
        T_el = fit_temperature(P_tune_elgmf_sub, y_tune)
        results_T[(subset_label, 'ELGMF+T')].append(
            compute_classification_metrics(y_test, apply_temperature(P_elgmf_sub, T_el), class_names))

        print(f"    {subset_label:15s}  "
              f"B1={m_b1['Macro_F1']*100:.2f}%  "
              f"B3={m_b3['Macro_F1']*100:.2f}%  "
              f"ELGMF={m_elgmf['Macro_F1']*100:.2f}%  "
              f"ECE_ELGMF={m_elgmf['ECE']*100:.2f}%  "
              f"SelAcc={m_sel.get('Sel_Accuracy',0)*100:.2f}%")

    print(f"  Fold {fold_idx+1} termine.")

# -------------------------------------------------------------------------------
# AGREGATION ET TABLE PRINCIPALE
# -------------------------------------------------------------------------------
print(f"\n{'='*65}")
print("TABLE : Expert Pool Ablation (mean +- std over folds)")
print(f"{'='*65}")

metrics_show = ['Macro_F1', 'ECE', 'Sel_Accuracy', 'Coverage']
rows = []
for subset_label in EXPERT_SUBSETS:
    for method in FUSION_METHODS:
        key = (subset_label, method)
        vals = results_all[key]
        if not vals:
            continue
        row = {'Expert_Subset': subset_label, 'Method': method}
        for metric in metrics_show:
            scores = [v.get(metric, np.nan) for v in vals]
            valid  = [s for s in scores if not np.isnan(s)]
            if valid:
                row[metric] = f"{np.mean(valid)*100:.2f} +- {np.std(valid)*100:.2f}"
            else:
                row[metric] = 'N/A'
        rows.append(row)

df_ablation_experts = pd.DataFrame(rows)
print(df_ablation_experts.to_string(index=False))
save_results_csv(df_ablation_experts, "expert_ablation_main_table")

rows_T = []
for (s, m), vals in results_T.items():
    if not vals:
        continue
    row = {'Expert_Subset': s, 'Method': m}
    for metric in ('Macro_F1', 'ECE'):
        sc = [v[metric] for v in vals]
        row[metric] = f"{np.mean(sc)*100:.2f} +- {np.std(sc)*100:.2f}"
    rows_T.append(row)
df_T = pd.DataFrame(rows_T)
print(df_T.to_string(index=False))
save_results_csv(df_T, "expert_ablation_T_table")

# -- Calculer les delta (impact d'ajout de GLCM / LBP) -----------------------
print(f"\n{'='*65}")
print("IMPACT DE L'AJOUT D'UN EXPERT FAIBLE (GLCM) SUR CHAQUE METHODE")
print(f"{'='*65}")

for method in FUSION_METHODS:
    baseline_key = ('CNNs only', method)
    glcm_key     = ('CNNs + GLCM', method)

    vals_base = results_all[baseline_key]
    vals_glcm = results_all[glcm_key]

    if not vals_base or not vals_glcm:
        continue

    f1_base = np.mean([v.get('Macro_F1', np.nan) for v in vals_base]) * 100
    f1_glcm = np.mean([v.get('Macro_F1', np.nan) for v in vals_glcm]) * 100
    ece_base = np.mean([v.get('ECE', np.nan) for v in vals_base]) * 100
    ece_glcm = np.mean([v.get('ECE', np.nan) for v in vals_glcm]) * 100

    delta_f1  = f1_glcm  - f1_base
    delta_ece = ece_glcm - ece_base

    print(f"\n  {method}:")
    print(f"    CNNs only : F1={f1_base:.2f}%  ECE={ece_base:.2f}%")
    print(f"    CNNs+GLCM : F1={f1_glcm:.2f}%  ECE={ece_glcm:.2f}%")
    print(f"    Delta     : F1={delta_f1:+.2f}pp  ECE={delta_ece:+.2f}pp")
    if delta_ece > 0:
        print(f"    >> GLCM DEGRADE {method} (ECE monte)")
    else:
        print(f"    >> GLCM n'impacte pas {method} (ECE stable)")

# -------------------------------------------------------------------------------
# FIGURES
# -------------------------------------------------------------------------------
subset_list  = list(EXPERT_SUBSETS.keys())
method_colors = {
    'B1_Uniform':   '#95A5A6',
    'B3_Conf_Only': '#F39C12',
    'ELGMF':        '#1F4E79',
}
method_markers = {
    'B1_Uniform':   'o',
    'B3_Conf_Only': 's',
    'ELGMF':        '*',
}
method_lw = {
    'B1_Uniform':   1.5,
    'B3_Conf_Only': 1.5,
    'ELGMF':        2.5,
}

def get_mean(subset, method, metric, scale=100):
    vals = results_all[(subset, method)]
    scores = [v.get(metric, np.nan) for v in vals]
    valid  = [s for s in scores if not np.isnan(s)]
    return np.mean(valid) * scale if valid else np.nan

def get_std(subset, method, metric, scale=100):
    vals = results_all[(subset, method)]
    scores = [v.get(metric, np.nan) for v in vals]
    valid  = [s for s in scores if not np.isnan(s)]
    return np.std(valid) * scale if valid else np.nan

# -- Figure principale : F1 et ECE par sous-ensemble d'experts -----------------
fig, axes = plt.subplots(1, 3, figsize=(17, 6))
x = np.arange(len(subset_list))
w = 0.25

metrics_fig = [
    ('Macro_F1', 'Macro-F1 (%) (higher is better)', 95, 100),
    ('ECE',      'ECE (%) (lower is better)',         0,   None),
    ('Sel_Accuracy', 'Selective Accuracy (%) (higher is better)', 95, 100.5),
]

for ax, (metric, ylabel, ymin, ymax) in zip(axes, metrics_fig):
    for i, (method, col) in enumerate(method_colors.items()):
        means = [get_mean(s, method, metric) for s in subset_list]
        stds  = [get_std(s,  method, metric) for s in subset_list]
        label = method.replace('_', ' ')
        ms    = 9 if method == 'ELGMF' else 6
        ax.errorbar(x + (i-1)*w, means, yerr=stds,
                    color=col, marker=method_markers[method],
                    markersize=ms, linewidth=method_lw[method],
                    capsize=4, label=label, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(subset_list, fontsize=9.5, rotation=10, ha='right')
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(ymin, ymax)
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=9)

    # Annotation de la zone "GLCM added"
    ax.axvspan(1.5, 2.5, alpha=0.08, color='#E84855',
               label='GLCM zone')
    ax.text(2.0, ymin + (ymax - ymin if ymax else 15) * 0.03,
            'GLCM\nadded', ha='center', fontsize=8,
            color='#E84855', style='italic')

axes[0].set_title('(a) Macro-F1 by Expert Subset\nand Fusion Method',
                  fontsize=11, fontweight='bold')
axes[1].set_title('(b) ECE by Expert Subset\nand Fusion Method',
                  fontsize=11, fontweight='bold')
axes[2].set_title('(c) Selective Accuracy (ELGMF only)',
                  fontsize=11, fontweight='bold')

plt.suptitle('Expert Pool Ablation Study', fontsize=12, fontweight='bold', y=1.03)
plt.tight_layout()
path_main = os.path.join(FIG_DIR, 'fig_expert_ablation_main.png')
plt.savefig(path_main, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n  [Figure] {path_main}")

# -- Figure delta : impact de GLCM sur chaque methode -------------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))

delta_f1_vals,  delta_ece_vals  = [], []
method_labels_d = []

for method in FUSION_METHODS:
    f1_base = get_mean('CNNs only',   method, 'Macro_F1')
    f1_glcm = get_mean('CNNs + GLCM', method, 'Macro_F1')
    e_base  = get_mean('CNNs only',   method, 'ECE')
    e_glcm  = get_mean('CNNs + GLCM', method, 'ECE')
    if not np.isnan(f1_base) and not np.isnan(f1_glcm):
        delta_f1_vals.append(f1_glcm  - f1_base)
        delta_ece_vals.append(e_glcm  - e_base)
        method_labels_d.append(method.replace('_', '\n'))

col_delta = ['#1F4E79' if 'ELGMF' in m else '#95A5A6' for m in method_labels_d]

for ax2, delta_vals, title, zero_label in zip(
        axes2,
        [delta_f1_vals, delta_ece_vals],
        ['Delta Macro-F1 (pp) when GLCM added (- = hurts)',
         'Delta ECE (pp) when GLCM added (+ = hurts calib)'],
        ['No degradation', 'No degradation']):

    bars = ax2.bar(method_labels_d, delta_vals, color=col_delta, alpha=0.85,
                   edgecolor='white', width=0.5)
    ax2.axhline(0, color='black', lw=1.0, ls='--')
    ax2.text(len(delta_vals)-0.5, 0.002, zero_label,
             ha='right', fontsize=8, color='gray')
    for bar, val in zip(bars, delta_vals):
        ax2.text(bar.get_x()+bar.get_width()/2,
                 val + (0.01 if val >= 0 else -0.03),
                 f'{val:+.3f}', ha='center', va='bottom', fontsize=10,
                 fontweight='bold')
    ax2.set_title(title, fontsize=11, fontweight='bold', pad=6)
    ax2.set_ylabel('Delta (pp)', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

plt.suptitle('Impact of Adding the Weak Expert (GLCM) on Each Fusion Method',
             fontsize=11, fontweight='bold', y=1.04)
plt.tight_layout()
path_delta = os.path.join(FIG_DIR, 'fig_expert_ablation_delta.png')
plt.savefig(path_delta, dpi=300, bbox_inches='tight')
plt.close()
print(f"  [Figure] {path_delta}")

print(f"\n{'='*65}")
print("TERMINE. Lancez ce script ET lisez les resultats")
print("Le resultat cle : ELGMF degrade-t-il moins que B1 quand on ajoute GLCM ?")
print("Si oui : c'est la contribution principale a revendiquer.")
print(f"{'='*65}")
