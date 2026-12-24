"""
ELGMF -- relation between the focus score R_i, the gating weight w_i and correctness
Question: the gate gives more weight to experts with a high R_i, but a high R_i is associated with
errors. Does the weight still go to the experts that are right?

Three correlations per CNN expert:
  1. corr(R_i, w_i)           -- does R_i raise the weight? (expected > 0)
  2. corr(R_i, correctness_i) -- expected < 0
  3. corr(w_i, correctness_i) -- the real test: does the weight go to the right experts?

Analysis by quartiles of R_i:
  Q1 (low R_i) .. Q4 (high R_i): mean_w_i, accuracy, sel_accuracy

Usage: python scripts/run_ri_wi_analysis.py
Requires: the features and models cached by run_pipeline.py
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf.config import *
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_handcrafted_for_fold
from elgmf.cnn_expert import extract_embeddings_for_fold, build_cnn, finetune_cnn
from elgmf.experts import (train_expert, calibrate_expert, predict_proba,
                                   EXPERT_DEFINITIONS)
from elgmf.gradcam import compute_focus_scores_for_fold, compute_r0
from elgmf.fusion import ELGMFFusion, build_cost_matrix
from elgmf.metrics import save_results_csv
import torch

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COST_MAT = build_cost_matrix(COST_MATRIX, CLASS_NAMES)

print("\n" + "="*65)
print("  R_i / w_i / correctness analysis")
print("="*65 + "\n")

# CNN experts cibles (ceux qui ont Grad-CAM)
CNN_EXP = ['mobilenet_svm', 'efficientnet_svm', 'squeezenet_svm']
CNN_LABELS = {
    'mobilenet_svm':    'E3 MobileNet',
    'efficientnet_svm': 'E4 EfficientNet',
    'squeezenet_svm':   'E5 SqueezeNet',
}

# Accumulateurs par expert CNN
# Pour chaque image test : R_i, w_i, S_i, correct_i (1 si bonne pred)
records = {exp: {'R': [], 'w': [], 'S': [], 'correct': [], 'correct_fusion': []}
           for exp in CNN_EXP}

# Dataset
all_paths, all_labels, class_names, _ = load_dataset()
folds = make_folds(all_paths, all_labels)

for fold_idx, fold in enumerate(folds):
    print(f"  Fold {fold_idx+1}/{N_FOLDS} ...", end=' ', flush=True)

    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'val_tune':  (all_paths[fold['val_tune']],  all_labels[fold['val_tune']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]

    # Features depuis le cache
    hc_feats = extract_handcrafted_for_fold(all_paths, fold, fold_idx)
    cnn_models, cnn_embs = {}, {}
    for bname in CNN_BACKBONES:
        model_path = os.path.join(MODEL_DIR, f'{bname}_fold{fold_idx}.pt')
        if os.path.exists(model_path):
            model, _, _ = build_cnn(bname, n_classes=len(class_names), pretrained=False)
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
                            get_feat(exp, 'train'), splits['train'][1],
                            get_feat(exp, 'val_calib'), splits['val_calib'][1],
                            fold_idx=fold_idx)
        pipes[exp] = p
        calibs[exp] = calibrate_expert(p, get_feat(exp, 'val_calib'),
                                       splits['val_calib'][1], exp, fold_idx)

    # Focus scores
    focus = compute_focus_scores_for_fold(
        cnn_models, all_paths, fold, fold_idx, device=DEVICE)
    r0 = compute_r0(focus, split='val_calib')
    cnn_map = {k: v[0] for k, v in EXPERT_DEFINITIONS.items()
               if v[0] in CNN_BACKBONES}

    def focus_d(split):
        return {n: focus[bn][split] for n, bn in cnn_map.items()}

    # Probabilites test + tune
    all_exp_names = list(EXPERT_DEFINITIONS.keys())
    probs_tune = [predict_proba(calibs[n], get_feat(n, 'val_tune'))
                  for n in all_exp_names]
    probs_test = [predict_proba(calibs[n], get_feat(n, 'test'))
                  for n in all_exp_names]
    focus_tune_d = focus_d('val_tune')
    focus_test_d = focus_d('test')
    cnn_names_all = list(cnn_map.keys())

    # ELGMF complet
    elgmf = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0,
                         expert_names=all_exp_names,
                         cnn_expert_names=cnn_names_all)
    elgmf.tune(probs_tune, splits['val_tune'][1], focus_tune_d,
               ALPHA_VALUES, BETA_VALUES, COST_MAT)
    P_fusion, W_all = elgmf.predict_proba(probs_test, focus_test_d)
    y_pred_fusion = P_fusion.argmax(axis=1)
    correct_fusion = (y_pred_fusion == y_test)

    # Extraire R_i, w_i, S_i, correct_i pour chaque CNN expert
    for exp_name in CNN_EXP:
        idx_in_pool = all_exp_names.index(exp_name)
        bname = cnn_map[exp_name]

        R_i = np.array(focus_test_d.get(exp_name, [r0]*len(y_test)))
        w_i = W_all[:, idx_in_pool]
        P_i = probs_test[idx_in_pool]
        S_i = P_i.max(axis=1)
        y_pred_i = P_i.argmax(axis=1)
        correct_i = (y_pred_i == y_test).astype(float)

        records[exp_name]['R'].extend(R_i.tolist())
        records[exp_name]['w'].extend(w_i.tolist())
        records[exp_name]['S'].extend(S_i.tolist())
        records[exp_name]['correct'].extend(correct_i.tolist())
        records[exp_name]['correct_fusion'].extend(correct_fusion.astype(float).tolist())

    print("OK")

# -------------------------------------------------------------------------------
# CALCUL DES CORRELATIONS
# -------------------------------------------------------------------------------
print("\n" + "="*65)
print("CORRELATIONS R_i / w_i / CORRECTNESS par expert CNN")
print("="*65)

corr_rows = []
for exp_name in CNN_EXP:
    R = np.array(records[exp_name]['R'])
    w = np.array(records[exp_name]['w'])
    S = np.array(records[exp_name]['S'])
    C = np.array(records[exp_name]['correct'])         # correct de l'expert seul
    Cf= np.array(records[exp_name]['correct_fusion'])  # correct de la fusion

    r_Ri_wi,  p_Ri_wi  = stats.pearsonr(R, w)
    r_Ri_ci,  p_Ri_ci  = stats.pearsonr(R, C)
    r_wi_ci,  p_wi_ci  = stats.pearsonr(w, C)
    r_Si_wi,  p_Si_wi  = stats.pearsonr(S, w)
    r_wi_cf,  p_wi_cf  = stats.pearsonr(w, Cf)

    label = CNN_LABELS[exp_name]
    print(f"\n  {label}:")
    print(f"    corr(R_i, w_i)           = {r_Ri_wi:+.4f}  p={p_Ri_wi:.2e}"
          f"  {'> 0 (R_i augmente le poids)' if r_Ri_wi>0 else '< 0 (inattendu)'}")
    print(f"    corr(R_i, correctness_i) = {r_Ri_ci:+.4f}  p={p_Ri_ci:.2e}"
          f"  {'< 0 (RQ7 confirme)' if r_Ri_ci<0 else '> 0 (inattendu)'}")
    print(f"    corr(w_i, correctness_i) = {r_wi_ci:+.4f}  p={p_wi_ci:.2e}"
          f"  {'> 0 (poids -> bons experts)' if r_wi_ci>0 else '< 0 (probleme !)' if r_wi_ci<-0.05 else '(neutre)'}")
    print(f"    corr(S_i, w_i)           = {r_Si_wi:+.4f}  p={p_Si_wi:.2e}"
          f"  [signal dominant]")
    print(f"    corr(w_i, correct_fusion)= {r_wi_cf:+.4f}  p={p_wi_cf:.2e}"
          f"  [poids vs correct au niveau systeme]")

    corr_rows.append({
        'Expert':           label,
        'r(Ri,wi)':         f"{r_Ri_wi:+.4f}",
        'p(Ri,wi)':         f"{p_Ri_wi:.2e}",
        'r(Ri,correct_i)':  f"{r_Ri_ci:+.4f}",
        'p(Ri,correct_i)':  f"{p_Ri_ci:.2e}",
        'r(wi,correct_i)':  f"{r_wi_ci:+.4f}",
        'p(wi,correct_i)':  f"{p_wi_ci:.2e}",
        'r(Si,wi)':         f"{r_Si_wi:+.4f}",
        'r(wi,correct_fus)':f"{r_wi_cf:+.4f}",
    })

df_corr = pd.DataFrame(corr_rows)
save_results_csv(df_corr, "ri_wi_correctness_correlations")

# -------------------------------------------------------------------------------
# ANALYSE PAR QUARTILES DE R_i
# -------------------------------------------------------------------------------
print("\n" + "="*65)
print("ANALYSE PAR QUARTILES DE R_i")
print("="*65)
print(f"\n{'Expert':22s} {'Quartile':8s} {'R_i range':14s}"
      f" {'Mean w_i':10s} {'Accuracy_i':12s} {'N':6s}")

quartile_rows = []
for exp_name in CNN_EXP:
    R = np.array(records[exp_name]['R'])
    w = np.array(records[exp_name]['w'])
    C = np.array(records[exp_name]['correct'])
    label = CNN_LABELS[exp_name]

    quartiles = np.quantile(R, [0, 0.25, 0.50, 0.75, 1.0])
    print()
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q+1]
        if q == 3:
            mask = (R >= lo)
        else:
            mask = (R >= lo) & (R < hi)
        n = mask.sum()
        if n == 0:
            continue
        mean_w  = w[mask].mean() * 100
        acc     = C[mask].mean() * 100
        print(f"  {label:20s}  Q{q+1}  "
              f"[{lo:5.2f},{hi:5.2f}]  "
              f"w={mean_w:6.2f}%  acc={acc:6.2f}%  n={n:5d}")
        quartile_rows.append({
            'Expert':    label,
            'Quartile':  f'Q{q+1}',
            'Ri_lo':     f"{lo:.3f}",
            'Ri_hi':     f"{hi:.3f}",
            'Mean_wi_pct': f"{mean_w:.2f}",
            'Accuracy_i_pct': f"{acc:.2f}",
            'N':         n,
        })

df_quartiles = pd.DataFrame(quartile_rows)
save_results_csv(df_quartiles, "ri_quartile_wi_accuracy")

# -------------------------------------------------------------------------------
# INTERPRETATION
# -------------------------------------------------------------------------------
print("\n" + "="*65)
print("INTERPRETATION")
print("="*65)

# Verifier si w_i correle positivement avec correctness
positive_wi_corr = []
negative_wi_corr = []
for row in corr_rows:
    r_val = float(row['r(wi,correct_i)'])
    if r_val > 0.01:
        positive_wi_corr.append(row['Expert'])
    elif r_val < -0.01:
        negative_wi_corr.append(row['Expert'])

print("\nQuestion cle : corr(w_i, correctness_i) est-elle positive ou negative ?")
if positive_wi_corr and not negative_wi_corr:
    print(f"\n  >> BONNE NOUVELLE : corr(w_i, correctness_i) > 0 pour tous les experts")
    print(f"     Meme si R_i est negatif avec correctness,")
    print(f"     S_i domine w_i et S_i correle positivement avec la justesse.")
    print(f"     Conclusion : ELGMF alloue bien plus de poids aux experts corrects.")
    print(f"     The gate is therefore beneficial in spite of the negative signal of R_i,")
    print(f"     because S_i dominates the weight.")
elif negative_wi_corr:
    print(f"\n  >> PROBLEME : corr(w_i, correctness_i) < 0 pour {negative_wi_corr}")
    print(f"     Le gating alloue effectivement plus de poids aux experts qui se")
    print(f"     trompent davantage. L'argument doit rester systeme (ablation A3->A4).")
    print(f"     Reformulation necessaire de la reponse.")
else:
    print(f"\n  >> NEUTRE : corr(w_i, correctness_i) ? 0")
    print(f"     Le gating n'avantage ni les experts corrects ni les incorrects.")
    print(f"     Il equilibre la diversite. Argument systeme necessaire.")

# -------------------------------------------------------------------------------
# FIGURES
# -------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
colors_q = ['#2E86AB', '#AED6F1', '#F39C12', '#E84855']

for col_idx, exp_name in enumerate(CNN_EXP):
    R = np.array(records[exp_name]['R'])
    w = np.array(records[exp_name]['w'])
    C = np.array(records[exp_name]['correct'])
    label = CNN_LABELS[exp_name]

    quartiles = np.quantile(R, [0, 0.25, 0.50, 0.75, 1.0])
    q_labels   = ['Q1\n(low R)', 'Q2', 'Q3', 'Q4\n(high R)']
    q_wi_means, q_acc_means, q_ns = [], [], []
    for q in range(4):
        lo, hi = quartiles[q], quartiles[q+1]
        mask = (R >= lo) & (R < hi) if q < 3 else (R >= lo)
        q_wi_means.append(w[mask].mean() * 100)
        q_acc_means.append(C[mask].mean() * 100)
        q_ns.append(mask.sum())

    # Panneau haut : w_i par quartile de R_i
    ax_top = axes[0, col_idx]
    bars = ax_top.bar(q_labels, q_wi_means, color=colors_q, alpha=0.85,
                      edgecolor='white', width=0.55)
    for bar, val in zip(bars, q_wi_means):
        ax_top.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                    f'{val:.1f}%', ha='center', va='bottom',
                    fontsize=10, fontweight='bold')
    ax_top.set_title(f'{label}\n(a) Mean $w_i$ by $R_i$ quartile\n'
                     r'$R_i \uparrow \Rightarrow w_i \uparrow$ ?',
                     fontsize=10, fontweight='bold', pad=6)
    ax_top.set_ylabel('Mean gating weight $w_i$ (%)', fontsize=10)
    ax_top.set_ylim(0, max(q_wi_means)*1.35)
    ax_top.grid(True, alpha=0.3, axis='y')
    ax_top.spines['top'].set_visible(False)
    ax_top.spines['right'].set_visible(False)

    # Panneau bas : accuracy_i par quartile de R_i
    ax_bot = axes[1, col_idx]
    bars2 = ax_bot.bar(q_labels, q_acc_means, color=colors_q, alpha=0.85,
                       edgecolor='white', width=0.55)
    for bar, val, n in zip(bars2, q_acc_means, q_ns):
        ax_bot.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                    f'{val:.1f}%\n(n={n})', ha='center', va='bottom',
                    fontsize=9, fontweight='bold')
    ax_bot.set_title(f'(b) Individual accuracy by $R_i$ quartile\n'
                     r'$R_i \uparrow \Rightarrow$ accuracy $\downarrow$ ? (RQ7)',
                     fontsize=10, fontweight='bold', pad=6)
    ax_bot.set_ylabel('Individual expert accuracy (%)', fontsize=10)
    ymin = min(q_acc_means) - 2
    ax_bot.set_ylim(max(50, ymin), 100.5)
    ax_bot.grid(True, alpha=0.3, axis='y')
    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)

plt.suptitle('Quartiles of $R_i$: gating weight $w_i$ and individual accuracy',
             fontsize=11, fontweight='bold', y=1.03)
plt.tight_layout()
p1 = os.path.join(FIG_DIR, 'fig_ri_wi_quartile_analysis.png')
plt.savefig(p1, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n  [Figure] {p1}")

# -- Figure 2 : tableau des 3 correlations (vue d'ensemble) -------------------
fig2, ax2 = plt.subplots(figsize=(12, 5))
ax2.axis('off')

corr_table_data = [
    ['Expert', 'r(Ri, wi)', 'r(Ri, correct_i)', 'r(wi, correct_i)', 'r(Si, wi)'],
]
for row in corr_rows:
    corr_table_data.append([
        row['Expert'],
        row['r(Ri,wi)'],
        row['r(Ri,correct_i)'],
        row['r(wi,correct_i)'],
        row['r(Si,wi)'],
    ])

col_colors = [['#1F4E79']*5] + \
             [['#F4F6F7', '#E8DAEF', '#FADBD8', '#D5F5E3', '#D6E4F0']
              for _ in corr_rows]

tbl = ax2.table(
    cellText=corr_table_data[1:],
    colLabels=corr_table_data[0],
    cellLoc='center', loc='center',
    cellColours=col_colors[1:],
    colColours=col_colors[0],
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1.2, 2.0)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_text_props(color='white', fontweight='bold')

ax2.set_title('Correlation Summary: $R_i$ vs $w_i$ vs Correctness\n'
              'Purple: $r(R_i, w_i)$ (expected > 0) | '
              'Red: $r(R_i, \\text{correct}_i)$ (RQ7, expected < 0) | '
              'Green: $r(w_i, \\text{correct}_i)$ (KEY: is > 0 ?)',
              fontsize=11, fontweight='bold', pad=10)
p2 = os.path.join(FIG_DIR, 'fig_ri_wi_corr_summary.png')
plt.savefig(p2, dpi=300, bbox_inches='tight')
plt.close()
print(f"  [Figure] {p2}")

print(f"\n{'='*65}")
print("TERMINE. Lisez les correlations ci-dessus.")
print("La cle : corr(w_i, correctness_i) positive ou negative ?")
print("  Positive -> the confidence term S_i dominates the weight")
print("  Negative -> Argument systeme uniquement (ablation A3->A4)")
print(f"{'='*65}")
