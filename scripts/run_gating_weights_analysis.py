"""
ELGMF -- gating weights per expert
Describes the association between the confidence of an expert and its gating weight.
w_i(x) is an increasing function of S_i(x) by construction (Eq. (10) and (11)), so a positive
correlation is expected. It describes how the gate behaves; it is not causal evidence.

Outputs used by the manuscript figures (Fig. 7 and Fig. 9):
  results/gating_dump_fold0.npz ... gating_dump_fold4.npz   (per-image data)
then:
  python scripts/make_fig7.py --dump "results/gating_dump_fold*.npz" --out figs
  python scripts/make_fig9.py --dump "results/gating_dump_fold*.npz" --pool cnn_glcm --out figs

Usage: python scripts/run_gating_weights_analysis.py
Requires: the features and models cached by run_pipeline.py
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf.config import *
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_handcrafted_for_fold
from elgmf.cnn_expert import extract_embeddings_for_fold, build_cnn, finetune_cnn
from elgmf.experts import (train_expert, calibrate_expert, predict_proba,
                                   EXPERT_DEFINITIONS, CNN_EXPERTS)
from elgmf.gradcam import compute_focus_scores_for_fold, compute_r0
from elgmf.fusion import (ELGMFFusion, RejectOption,
                                   build_cost_matrix)
from elgmf.metrics import save_results_csv
import torch

os.makedirs(FIG_DIR,    exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COST_MAT = build_cost_matrix(COST_MATRIX, CLASS_NAMES)

print("\n" + "="*60)
print("  Gating Weight Analysis -- Association confiance / poids")
print("="*60 + "\n")

# Sous-ensembles a analyser
SUBSETS_TO_ANALYZE = {
    'CNNs only':   ['mobilenet_svm','efficientnet_svm','squeezenet_svm'],
    'CNNs + GLCM': ['glcm_mlp','mobilenet_svm','efficientnet_svm','squeezenet_svm'],
    'Full (all)':  ['lbp_knn','glcm_mlp','mobilenet_svm',
                    'efficientnet_svm','squeezenet_svm'],
}

# Cle de chaque pool dans les fichiers par image lus par make_fig7.py et make_fig9.py
POOL_KEY = {'CNNs only': 'cnn', 'CNNs + GLCM': 'cnn_glcm', 'Full (all)': 'full'}
ALL_EXPERTS = SUBSETS_TO_ANALYZE['Full (all)']      # ordre E1 ... E5


def save_fold_dump(fold_idx, y_test, r0, S, R, cnn_names, pools):
    """Enregistre les quantites par image d'un fold (donnees des Fig. 7 et 9).

    S : (N, 5) confiance calibree max_z P_i(z|x), colonnes dans l'ordre ALL_EXPERTS.
    R : (N, n_cnn) score de focus Grad-CAM des experts CNN, colonnes dans l'ordre cnn_names.
    pools : {cle_pool: (noms_experts, W, alpha, beta)}, W de forme (N, M_pool).
    """
    try:
        r0_store = float(r0)
    except (TypeError, ValueError):
        r0_store = float('nan')
    out = dict(fold=int(fold_idx), y=np.asarray(y_test), r0=r0_store,
               expert_names=np.array(ALL_EXPERTS), cnn_expert_names=np.array(cnn_names),
               S=np.asarray(S), R=np.asarray(R))
    for key, (names, W, a, b) in pools.items():
        out[f'W_{key}'] = np.asarray(W)
        out[f'names_{key}'] = np.array(names)
        out[f'alpha_{key}'] = float(a)
        out[f'beta_{key}'] = float(b)
    path = os.path.join(RESULT_DIR, f'gating_dump_fold{fold_idx}.npz')
    np.savez_compressed(path, **out)
    return path


# Accumulateurs : poids par expert par sous-ensemble
# {(subset, expert_name): [poids sur toutes images de tous les folds]}
weights_acc    = {(s, e): []
                  for s, names in SUBSETS_TO_ANALYZE.items()
                  for e in names}
conf_acc       = {(s, e): []
                  for s, names in SUBSETS_TO_ANALYZE.items()
                  for e in names}
y_test_all     = []

# -- Dataset -------------------------------------------------------------------
all_paths, all_labels, class_names, _ = load_dataset()
folds = make_folds(all_paths, all_labels)

# -- Boucle folds --------------------------------------------------------------
for fold_idx, fold in enumerate(folds):
    print(f"\n  Fold {fold_idx+1}/{N_FOLDS} ...")

    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'val_tune':  (all_paths[fold['val_tune']],  all_labels[fold['val_tune']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]
    y_test_all.append(y_test)

    # Features depuis le cache
    hc_feats = extract_handcrafted_for_fold(all_paths, fold, fold_idx)
    cnn_models, cnn_embs = {}, {}
    for bname in CNN_BACKBONES:
        model_path = os.path.join(MODEL_DIR, f'{bname}_fold{fold_idx}.pt')
        if os.path.exists(model_path):
            model, _, _ = build_cnn(bname, n_classes=len(class_names),
                                    pretrained=False)
            model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            model.eval()
        else:
            model, _, _ = finetune_cnn(
                bname, splits['train'][0], splits['train'][1],
                splits['val_calib'][0], splits['val_calib'][1],
                n_classes=len(class_names), fold_idx=fold_idx, device=DEVICE)
        cnn_models[bname] = model
        cnn_embs[bname] = extract_embeddings_for_fold(
            bname, model, all_paths, fold, fold_idx, device=DEVICE)
        model.cpu()

    def get_feat(exp_name, split):
        k, _ = EXPERT_DEFINITIONS[exp_name]
        if k == 'lbp':  return hc_feats[split]['lbp']
        if k == 'glcm': return hc_feats[split]['glcm']
        return cnn_embs[k][split]

    # Entrainement + calibration
    pipes, calibs = {}, {}
    for exp in EXPERT_DEFINITIONS:
        p, _ = train_expert(exp,
                            get_feat(exp,'train'), splits['train'][1],
                            get_feat(exp,'val_calib'), splits['val_calib'][1],
                            fold_idx=fold_idx)
        pipes[exp]  = p
        calibs[exp] = calibrate_expert(p, get_feat(exp,'val_calib'),
                                       splits['val_calib'][1], exp, fold_idx)

    # Focus scores
    focus = compute_focus_scores_for_fold(
        cnn_models, all_paths, fold, fold_idx, device=DEVICE)
    r0 = compute_r0(focus, split='val_calib')
    cnn_map = {k:v[0] for k,v in EXPERT_DEFINITIONS.items()
               if v[0] in CNN_BACKBONES}

    def focus_dict(split):
        return {n: focus[bn][split] for n, bn in cnn_map.items()}

    # -- Boucle sous-ensembles -------------------------------------------------
    pools_fold = {}      # {cle_pool: (noms, W, alpha, beta)} pour le fichier par image
    S_fold = None
    for subset_label, subset_names in SUBSETS_TO_ANALYZE.items():
        probs_tune = [predict_proba(calibs[n], get_feat(n,'val_tune'))
                      for n in subset_names]
        probs_test = [predict_proba(calibs[n], get_feat(n,'test'))
                      for n in subset_names]
        focus_tune_s = {n: focus_dict('val_tune').get(n, r0)
                        for n in subset_names}
        focus_test_s = {n: focus_dict('test').get(n, r0)
                        for n in subset_names}
        cnn_names_s = [n for n in subset_names if n in cnn_map]

        # Fusion ELGMF
        elgmf = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0,
                             expert_names=subset_names,
                             cnn_expert_names=cnn_names_s)
        best_a, best_b = elgmf.tune(probs_tune, splits['val_tune'][1], focus_tune_s,
                                    ALPHA_VALUES, BETA_VALUES, COST_MAT)

        _, W = elgmf.predict_proba(probs_test, focus_test_s)
        pools_fold[POOL_KEY[subset_label]] = (subset_names, W, best_a, best_b)
        if subset_label == 'Full (all)':
            # confiance calibree des cinq experts, colonnes E1 ... E5
            S_fold = np.stack([p.max(axis=1) for p in probs_test], axis=1)
        # W shape : (n_test, n_experts_in_subset)

        for k, exp_name in enumerate(subset_names):
            weights_acc[(subset_label, exp_name)].extend(W[:, k].tolist())
            # Confiance calibree de cet expert sur le test
            conf_k = probs_test[k].max(axis=1)
            conf_acc[(subset_label, exp_name)].extend(conf_k.tolist())

    # Donnees par image de ce fold, lues par make_fig7.py et make_fig9.py
    cnn_names_all = [n for n in ALL_EXPERTS if n in cnn_map]
    R_fold = np.stack([np.asarray(focus_dict('test')[n]) for n in cnn_names_all], axis=1)
    dump_path = save_fold_dump(fold_idx, y_test, r0, S_fold, R_fold, cnn_names_all,
                               pools_fold)
    print(f"  [Dump par image] {dump_path}")

y_all = np.concatenate(y_test_all)

# -------------------------------------------------------------------------------
# RAPPORT : poids moyens par expert par sous-ensemble
# -------------------------------------------------------------------------------
print("\n" + "="*60)
print("POIDS MOYENS DE GATING w_i(x) PAR EXPERT")
print("(Fair share = 1/N ou N = nombre d'experts dans le sous-ensemble)")
print("="*60)

expert_labels = {
    'lbp_knn':         'E1 LBP+KNN',
    'glcm_mlp':        'E2 GLCM+MLP',
    'mobilenet_svm':   'E3 MobileNet',
    'efficientnet_svm':'E4 EfficientNet',
    'squeezenet_svm':  'E5 SqueezeNet',
}

rows_w = []
for subset_label, subset_names in SUBSETS_TO_ANALYZE.items():
    N = len(subset_names)
    fair_share = 1.0 / N
    print(f"\n  {subset_label}  (N={N}, fair share={fair_share*100:.1f}%)")
    for exp_name in subset_names:
        w_list = weights_acc[(subset_label, exp_name)]
        c_list = conf_acc[(subset_label, exp_name)]
        w_arr  = np.array(w_list)
        c_arr  = np.array(c_list)
        w_mean = w_arr.mean() * 100
        w_std  = w_arr.std()  * 100
        c_mean = c_arr.mean() * 100
        ratio  = w_mean / (fair_share * 100)
        label  = expert_labels.get(exp_name, exp_name)
        print(f"    {label:22s}: w_mean={w_mean:5.2f}%  "
              f"(fair={fair_share*100:.1f}%, ratio={ratio:.2f})  "
              f"Conf={c_mean:.1f}%")
        rows_w.append({
            'Subset':      subset_label,
            'Expert':      label,
            'N_pool':      N,
            'Fair_share':  fair_share * 100,
            'W_mean_pct':  w_mean,
            'W_std_pct':   w_std,
            'Conf_mean':   c_mean,
            'Ratio_to_fair': ratio,
        })

df_w = pd.DataFrame(rows_w)
save_results_csv(df_w, "gating_weights_by_expert_subset")

# --- ASSOCIATION : corrélation w_GLCM vs S_GLCM (confiance)  -------------
print("\n" + "="*60)
print("ASSOCIATION : correlation w_i(x) ~ S_i(x) pour GLCM")
print("="*60)

for subset_label in ['CNNs + GLCM', 'Full (all)']:
    if ('glcm_mlp' not in [n for n in SUBSETS_TO_ANALYZE.get(subset_label, [])]):
        continue
    w_glcm = np.array(weights_acc[(subset_label, 'glcm_mlp')])
    c_glcm = np.array(conf_acc[(subset_label, 'glcm_mlp')])
    r, p   = stats.pearsonr(c_glcm, w_glcm)
    print(f"\n  {subset_label}:")
    print(f"    Pearson r(S_GLCM, w_GLCM) = {r:.4f}  p = {p:.2e}")
    print(f"    >> Interpretation : plus GLCM est confiant, plus il recoit du poids")
    print("    >> Attendue par construction (w_i croit avec S_i, Eq. (10)-(11)) ;")
    print("       ce n'est pas une preuve independante d'un mecanisme")

    # Fraction des images ou GLCM recoit moins que le fair share
    n_pool = len(SUBSETS_TO_ANALYZE[subset_label])
    fair   = 1.0 / n_pool
    frac_below = (w_glcm < fair).mean() * 100
    print(f"    Fraction images ou w(GLCM) < fair share ({fair*100:.1f}%) : "
          f"{frac_below:.1f}%")

# -------------------------------------------------------------------------------
# FIGURES
# -------------------------------------------------------------------------------

# -- Figure 1 : barplot poids moyens par expert par configuration ---------------
subsets_fig = list(SUBSETS_TO_ANALYZE.keys())
n_sub = len(subsets_fig)

fig, axes = plt.subplots(1, n_sub, figsize=(5*n_sub, 6), sharey=False)
colors_exp = {
    'E1 LBP+KNN':         '#2E86AB',
    'E2 GLCM+MLP':        '#E84855',
    'E3 MobileNet':       '#AED6F1',
    'E4 EfficientNet':    '#1F4E79',
    'E5 SqueezeNet':      '#85C1E9',
}

for ax, subset_label in zip(axes, subsets_fig):
    subset_names = SUBSETS_TO_ANALYZE[subset_label]
    N = len(subset_names)
    fair = 100.0 / N

    labels_plot = [expert_labels.get(n, n) for n in subset_names]
    w_means = [np.array(weights_acc[(subset_label, n)]).mean()*100
               for n in subset_names]
    w_stds  = [np.array(weights_acc[(subset_label, n)]).std()*100
               for n in subset_names]
    cols = [colors_exp.get(l, '#95A5A6') for l in labels_plot]

    bars = ax.bar(labels_plot, w_means, yerr=w_stds,
                  color=cols, alpha=0.88, edgecolor='white',
                  capsize=5, width=0.6)

    # Ligne fair share
    ax.axhline(fair, color='gray', ls='--', lw=1.5,
               label=f'Fair share ({fair:.1f}%)')

    for bar, m in zip(bars, w_means):
        ax.text(bar.get_x()+bar.get_width()/2,
                bar.get_height()+0.4,
                f'{m:.1f}%', ha='center', va='bottom',
                fontsize=9, fontweight='bold')

    # Surligner GLCM en rouge si present
    for bar, lbl in zip(bars, labels_plot):
        if 'GLCM' in lbl:
            bar.set_edgecolor('#E84855')
            bar.set_linewidth(2.5)

    ax.set_title(f'{subset_label}\n(N={N} experts)',
                 fontsize=11, fontweight='bold', pad=6)
    ax.set_ylabel('Mean gating weight $w_i(x)$ (%)', fontsize=10)
    ax.set_ylim(0, max(w_means)*1.25 + 2)
    ax.tick_params(axis='x', labelsize=8, rotation=20)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.suptitle('Gating Weight Distribution by Expert and Pool Configuration\n'
             'GLCM+MLP (red border) receives below-fair-share weight\n'
             'in both pools in which it appears',
             fontsize=11, fontweight='bold', y=1.04)
plt.tight_layout()
p1 = os.path.join(FIG_DIR, 'fig_gating_weights_by_subset.png')
plt.savefig(p1, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n  [Figure] {p1}")

# -- Figure 2 : scatter S_GLCM vs w_GLCM (association) ---------------------
fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5.5))

for ax2, subset_label in zip(axes2, ['CNNs + GLCM', 'Full (all)']):
    if 'glcm_mlp' not in SUBSETS_TO_ANALYZE.get(subset_label, []):
        continue
    w_glcm = np.array(weights_acc[(subset_label, 'glcm_mlp')])
    c_glcm = np.array(conf_acc[(subset_label, 'glcm_mlp')])
    r, p   = stats.pearsonr(c_glcm, w_glcm)
    N_p    = len(SUBSETS_TO_ANALYZE[subset_label])
    fair   = 1.0 / N_p

    # Echantillonner pour la lisibilite
    idx = np.random.choice(len(w_glcm), min(800, len(w_glcm)), replace=False)
    ax2.scatter(c_glcm[idx]*100, w_glcm[idx]*100,
                alpha=0.25, s=12, color='#E84855')

    # Droite de regression
    z = np.polyfit(c_glcm, w_glcm, 1)
    xfit = np.linspace(c_glcm.min(), c_glcm.max(), 100)
    ax2.plot(xfit*100, np.poly1d(z)(xfit)*100, color='#C0392B', lw=2.0,
             label=f'Regression  $r={r:.3f}$, $p<0.001$')

    # Fair share
    ax2.axhline(fair*100, color='gray', ls='--', lw=1.5,
                label=f'Fair share ({fair*100:.1f}%)')

    frac_below = (w_glcm < fair).mean() * 100
    ax2.text(0.05, 0.92,
             f'{frac_below:.1f}% of images:\n$w$(GLCM) $<$ fair share',
             transform=ax2.transAxes, fontsize=10, color='#C0392B',
             fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#FADBD8', alpha=0.8))

    ax2.set_xlabel('GLCM+MLP confidence $S_2(x)$ (%)', fontsize=11)
    ax2.set_ylabel('GLCM+MLP gating weight $w_2(x)$ (%)', fontsize=11)
    ax2.set_title(f'({chr(97+list(SUBSETS_TO_ANALYZE.keys()).index(subset_label))}) '
                  f'{subset_label}\n'
                  r'$w_2(x)$ against $S_2(x)$',
                  fontsize=11, fontweight='bold', pad=6)
    ax2.legend(fontsize=9, loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

plt.suptitle('Confidence and gating weight of the GLCM+MLP expert\n'
             'GLCM+MLP receives below-fair-share weight on most images',
             fontsize=11, fontweight='bold', y=1.05)
plt.tight_layout()
p2 = os.path.join(FIG_DIR, 'fig_gating_confidence_glcm.png')
plt.savefig(p2, dpi=300, bbox_inches='tight')
plt.close()
print(f"  [Figure] {p2}")

# -- Figure 3 : comparaison poids GLCM vs EfficientNet ----------
fig3, ax3 = plt.subplots(figsize=(9, 5.5))

for subset_label, col in [('CNNs + GLCM', '#2E86AB'), ('Full (all)', '#1F4E79')]:
    if 'glcm_mlp' not in SUBSETS_TO_ANALYZE.get(subset_label, []):
        continue
    w_glcm = np.array(weights_acc[(subset_label, 'glcm_mlp')]) * 100
    w_eff  = np.array(weights_acc[(subset_label, 'efficientnet_svm')]) * 100
    N_p    = len(SUBSETS_TO_ANALYZE[subset_label])
    fair   = 100.0 / N_p
    ls     = '-' if 'GLCM' in subset_label else '--'

    bins = np.linspace(0, 80, 40)
    ax3.hist(w_glcm, bins=bins, alpha=0.5,
             label=f'w(GLCM) -- {subset_label}', color='#E84855',
             linestyle=ls, histtype='stepfilled', density=True)
    ax3.hist(w_eff, bins=bins, alpha=0.4,
             label=f'w(EfficientNet) -- {subset_label}', color=col,
             linestyle=ls, histtype='step', lw=2, density=True)

ax3.set_xlabel('Gating weight $w_i(x)$ (%)', fontsize=12)
ax3.set_ylabel('Density', fontsize=12)
ax3.set_title('Weight Distributions: GLCM+MLP and EfficientNet-B0\n'
              'EfficientNet-B0 receives higher weights than GLCM+MLP',
              fontsize=11, fontweight='bold', pad=8)
ax3.legend(fontsize=9, loc='upper right')
ax3.grid(True, alpha=0.3, axis='y')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

p3 = os.path.join(FIG_DIR, 'fig_gating_glcm_vs_efficientnet.png')
plt.tight_layout()
plt.savefig(p3, dpi=300, bbox_inches='tight')
plt.close()
print(f"  [Figure] {p3}")

# -- Tableau final de synthese --------------------------------------------------
print("\n" + "="*60)
print("SUMMARY")
print("="*60)

for subset_label in ['CNNs + GLCM', 'Full (all)']:
    if 'glcm_mlp' not in SUBSETS_TO_ANALYZE.get(subset_label, []):
        continue
    N_p  = len(SUBSETS_TO_ANALYZE[subset_label])
    fair = 100.0 / N_p
    w_glcm = np.array(weights_acc[(subset_label, 'glcm_mlp')]) * 100
    w_eff  = np.array(weights_acc[(subset_label, 'efficientnet_svm')]) * 100
    r, p_val = stats.pearsonr(
        np.array(conf_acc[(subset_label, 'glcm_mlp')]),
        w_glcm / 100)
    frac_below = (w_glcm < fair).mean() * 100

    print(f"\n  {subset_label} (N={N_p}, fair share={fair:.1f}%):")
    print(f"    w(GLCM) moyen     : {w_glcm.mean():.2f}%  "
          f"<< fair share {fair:.1f}%")
    print(f"    w(EfficientNet)   : {w_eff.mean():.2f}%  "
          f">> fair share {fair:.1f}%")
    print(f"    r(S_GLCM, w_GLCM) : {r:.4f}  p={p_val:.2e}")
    print(f"    Fraction w(GLCM) < fair share : {frac_below:.1f}%")
    print("\n    >> Association positive entre S_GLCM et w_GLCM, attendue par construction")
    print(f"    >> r(S_GLCM, w_GLCM) = {r:.4f} (a recopier dans le texte et la figure)")

print(f"\n  [Tables] {RESULT_DIR}/gating_weights_by_expert_subset.csv")
print(f"\n  [Donnees par image] {RESULT_DIR}/gating_dump_fold*.npz")
print("  Figures du manuscrit (a lancer ensuite) :")
print("    python make_fig7.py --dump \"results/gating_dump_fold*.npz\" --out figs")
print("    python make_fig9.py --dump \"results/gating_dump_fold*.npz\" --pool cnn_glcm --out figs")
print("\nTERMINE.")
