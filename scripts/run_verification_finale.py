"""
ELGMF -- verification of the gating and rejection mechanism (hypotheses X1 to X5):

[X1] E3-Q4-faux -> desaccord E3/E4 -> Conf(x) < theta -> rejet ?
[X2] Quand E3 Q4 est faux, E4 est-il correct sur ces memes images ?
[X3] Taux de rejet plus eleve pour E3-Q4-faux vs E3-Q1-faux ?
[X4] Conf(x) plus basse pour E3-Q4 que E3-Q1 ?
[X5] r(w_E3, Conf(x)) < 0 ? (poids E3 eleve -> confiance fusionnee basse)

Usage: python scripts/run_verification_finale.py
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
from elgmf.fusion import ELGMFFusion, RejectOption, build_cost_matrix
from elgmf.metrics import save_results_csv
import torch

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
COST_MAT = build_cost_matrix(COST_MATRIX, CLASS_NAMES)

print("\n" + "="*65)
print("  Verification finale -- Chaine causale R_i -> Rejet")
print("="*65 + "\n")

all_paths, all_labels, class_names, _ = load_dataset()
folds = make_folds(all_paths, all_labels)

# Accumulateurs par image
theta_folds = []
rec = {
    'R_E3':       [],   # focus score MobileNet
    'w_E3':       [],   # poids gating MobileNet
    'correct_E3': [],   # MobileNet correct (1/0)
    'correct_E4': [],   # EfficientNet correct sur la meme image (1/0)
    'agree_E3E4': [],   # E3 et E4 font la meme prediction (1/0)
    'conf_fused': [],   # Conf(x) = max_c P(c|x) de la fusion complete
    'rejected':   [],   # image rejetee par ELGMF (1/0)
    'y_true':     [],   # vraie classe
}

for fold_idx, fold in enumerate(folds):
    print(f"  Fold {fold_idx+1}/{N_FOLDS} ...", end=' ', flush=True)

    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'val_tune':  (all_paths[fold['val_tune']],  all_labels[fold['val_tune']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]

    # Features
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

    pipes, calibs = {}, {}
    for exp in EXPERT_DEFINITIONS:
        p, _ = train_expert(exp,
                            get_feat(exp, 'train'), splits['train'][1],
                            get_feat(exp, 'val_calib'), splits['val_calib'][1],
                            fold_idx=fold_idx)
        pipes[exp]  = p
        calibs[exp] = calibrate_expert(p, get_feat(exp, 'val_calib'),
                                       splits['val_calib'][1], exp, fold_idx)

    focus = compute_focus_scores_for_fold(
        cnn_models, all_paths, fold, fold_idx, device=DEVICE)
    r0 = compute_r0(focus, split='val_calib')
    cnn_map = {k: v[0] for k, v in EXPERT_DEFINITIONS.items()
               if v[0] in CNN_BACKBONES}

    def focus_d(split):
        return {n: focus[bn][split] for n, bn in cnn_map.items()}

    all_exp = list(EXPERT_DEFINITIONS.keys())
    probs_tune = [predict_proba(calibs[n], get_feat(n, 'val_tune')) for n in all_exp]
    probs_test = [predict_proba(calibs[n], get_feat(n, 'test'))     for n in all_exp]
    focus_tune_d = focus_d('val_tune')
    focus_test_d = focus_d('test')
    cnn_names = list(cnn_map.keys())

    # ELGMF complet
    elgmf = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0,
                         expert_names=all_exp, cnn_expert_names=cnn_names)
    elgmf.tune(probs_tune, splits['val_tune'][1], focus_tune_d,
               ALPHA_VALUES, BETA_VALUES, COST_MAT)
    P_fused, W_all = elgmf.predict_proba(probs_test, focus_test_d)

    # Rejection
    rej = RejectOption(cost_matrix=COST_MAT, class_names=class_names,
                       min_coverage=MIN_COVERAGE)
    rej.tune_theta(elgmf.predict_proba(probs_tune, focus_tune_d)[0],
                   splits['val_tune'][1], COST_MAT)
    _, rejected_mask, conf_fused = rej.decide(P_fused)
    theta_folds.append(float(rej.theta))

    # Indices E3 et E4 dans le pool
    idx_E3 = all_exp.index('mobilenet_svm')
    idx_E4 = all_exp.index('efficientnet_svm')

    R_E3 = np.array(focus_test_d.get('mobilenet_svm', [r0]*len(y_test)))
    w_E3 = W_all[:, idx_E3]
    P_E3 = probs_test[idx_E3]
    P_E4 = probs_test[idx_E4]

    y_E3 = P_E3.argmax(axis=1)
    y_E4 = P_E4.argmax(axis=1)

    rec['R_E3'].extend(R_E3.tolist())
    rec['w_E3'].extend(w_E3.tolist())
    rec['correct_E3'].extend((y_E3 == y_test).astype(float).tolist())
    rec['correct_E4'].extend((y_E4 == y_test).astype(float).tolist())
    rec['agree_E3E4'].extend((y_E3 == y_E4).astype(float).tolist())
    rec['conf_fused'].extend(conf_fused.tolist())
    rec['rejected'].extend(rejected_mask.astype(float).tolist())
    rec['y_true'].extend(y_test.tolist())

    print("OK")

# Convertir en arrays
for k in rec:
    rec[k] = np.array(rec[k])

R_E3   = rec['R_E3']
w_E3   = rec['w_E3']
C_E3   = rec['correct_E3']
C_E4   = rec['correct_E4']
Ag     = rec['agree_E3E4']
CF     = rec['conf_fused']
REJ    = rec['rejected']
theta  = float(np.mean(theta_folds))   # theta tuned on Val-Tune in each fold (the same value in every fold so far)

# Quartiles de R_E3
q_bounds = np.quantile(R_E3, [0, 0.25, 0.50, 0.75, 1.0])

def get_q_mask(q):
    lo, hi = q_bounds[q], q_bounds[q+1]
    if q < 3:
        return (R_E3 >= lo) & (R_E3 < hi)
    return R_E3 >= lo

print("\n" + "="*65)
print("X2 -- E4 est-il correct quand E3-Q4 se trompe ?")
print("="*65)

for q in range(4):
    mask_q    = get_q_mask(q)
    mask_q_wrong = mask_q & (C_E3 == 0)
    n_q_wrong    = mask_q_wrong.sum()
    if n_q_wrong == 0:
        continue
    e4_correct_given_e3q_wrong = C_E4[mask_q_wrong].mean() * 100
    disagree_given_e3q_wrong   = (1 - Ag[mask_q_wrong]).mean() * 100
    print(f"  Q{q+1} E3 wrong (n={n_q_wrong:4d}): "
          f"E4 correct = {e4_correct_given_e3q_wrong:.1f}%  "
          f"E3 != E4   = {disagree_given_e3q_wrong:.1f}%")

print("\n" + "="*65)
print("X3 -- Taux de rejet : E3-Q4-faux vs E3-Q1-faux")
print("="*65)

rej_rows = []
for q in range(4):
    mask_q      = get_q_mask(q)
    mask_wrong  = mask_q & (C_E3 == 0)
    mask_correct= mask_q & (C_E3 == 1)
    n_wrong     = mask_wrong.sum()
    n_correct   = mask_correct.sum()
    rej_wrong   = REJ[mask_wrong].mean()   * 100 if n_wrong   > 0 else float('nan')
    rej_correct = REJ[mask_correct].mean() * 100 if n_correct > 0 else float('nan')
    cf_wrong    = CF[mask_wrong].mean()    * 100 if n_wrong   > 0 else float('nan')
    cf_correct  = CF[mask_correct].mean()  * 100 if n_correct > 0 else float('nan')
    print(f"  Q{q+1}:  E3 faux  (n={n_wrong:4d}): rejet={rej_wrong:5.1f}%  Conf(x)={cf_wrong:5.1f}%")
    print(f"       E3 juste (n={n_correct:4d}): rejet={rej_correct:4.1f}%  Conf(x)={cf_correct:5.1f}%")
    rej_rows.append({'Quartile': f'Q{q+1}', 'Status': 'E3_wrong',
                     'N': n_wrong, 'Reject_pct': rej_wrong, 'MeanConf': cf_wrong})
    rej_rows.append({'Quartile': f'Q{q+1}', 'Status': 'E3_correct',
                     'N': n_correct, 'Reject_pct': rej_correct, 'MeanConf': cf_correct})

df_rej = pd.DataFrame(rej_rows)
save_results_csv(df_rej, "verification_E3_quartile_rejection_rates")

print("\n" + "="*65)
print("X4 -- Conf(x) par quartile de R_E3 (toutes images)")
print("="*65)

for q in range(4):
    mask_q = get_q_mask(q)
    print(f"  Q{q+1}: mean Conf(x) = {CF[mask_q].mean()*100:.2f}%  "
          f"n={mask_q.sum():5d}  "
          f"rejet={REJ[mask_q].mean()*100:.1f}%")

print("\n" + "="*65)
print("X5 -- r(w_E3, Conf(x)) et r(w_E3, rejected)")
print("="*65)

r_w_conf, p_w_conf = stats.pearsonr(w_E3, CF)
r_w_rej,  p_w_rej  = stats.pearsonr(w_E3, REJ)
r_w_agree,p_w_agree= stats.pearsonr(w_E3, Ag)
print(f"\n  r(w_E3, Conf(x))   = {r_w_conf:+.4f}  p={p_w_conf:.2e}")
print(f"  r(w_E3, rejected)  = {r_w_rej:+.4f}  p={p_w_rej:.2e}")
print(f"  r(w_E3, E3==E4)    = {r_w_agree:+.4f}  p={p_w_agree:.2e}")
print()
if r_w_conf < -0.05 and p_w_conf < 0.05:
    print("  >> X5 CONFIRME : w_E3 eleve -> Conf(x) fusionnee plus basse")
    print("     Mecanisme : E3 dominant cree de l'incertitude dans la fusion")
else:
    print("  >> X5 : pas de lien clair entre w_E3 et Conf(x)")

if r_w_rej > 0.05 and p_w_rej < 0.05:
    print("  >> w_E3 eleve -> plus de rejets (confirme la chaine causale)")
else:
    print("  >> pas de lien direct entre w_E3 et taux de rejet")

print("\n" + "="*65)
print("SYNTHESE DES VERIFICATIONS")
print("="*65)

# Comparer taux de rejet Q4-faux vs Q1-faux
mask_q1_wrong = get_q_mask(0) & (C_E3 == 0)
mask_q4_wrong = get_q_mask(3) & (C_E3 == 0)
rej_q1_wrong  = REJ[mask_q1_wrong].mean() * 100 if mask_q1_wrong.sum() > 0 else float('nan')
rej_q4_wrong  = REJ[mask_q4_wrong].mean() * 100 if mask_q4_wrong.sum() > 0 else float('nan')
cf_q1_wrong   = CF[mask_q1_wrong].mean()  * 100 if mask_q1_wrong.sum() > 0 else float('nan')
cf_q4_wrong   = CF[mask_q4_wrong].mean()  * 100 if mask_q4_wrong.sum() > 0 else float('nan')

mask_q4_all = get_q_mask(3)
e4_acc_q4 = C_E4[mask_q4_all].mean() * 100
disagree_q4 = (1 - Ag[mask_q4_all]).mean() * 100

print(f"""
[X1] Chaine causale E3-Q4-faux -> rejet ?
     Q1-faux : rejet = {rej_q1_wrong:.1f}%  Conf(x) = {cf_q1_wrong:.1f}%  (n={mask_q1_wrong.sum()})
     Q4-faux : rejet = {rej_q4_wrong:.1f}%  Conf(x) = {cf_q4_wrong:.1f}%  (n={mask_q4_wrong.sum()})
     >> {"CONFIRME" if rej_q4_wrong > rej_q1_wrong + 5 else "MITIGE" if rej_q4_wrong > rej_q1_wrong else "INFIRME"}
        (Q4-faux rejetees a {rej_q4_wrong:.1f}% vs Q1-faux a {rej_q1_wrong:.1f}%)

[X2] E4 est-il correct quand E3-Q4 se trompe ?
     Accuracy E4 sur images E3-Q4 : {e4_acc_q4:.1f}%
     Desaccord E3 != E4 sur Q4 : {disagree_q4:.1f}%
     >> {"CONFIRME" if e4_acc_q4 > 90 else "MITIGE"}

[X3] Taux de rejet Q4-faux vs Q1-faux :
     Q4 rejet = {rej_q4_wrong:.1f}%  vs  Q1 rejet = {rej_q1_wrong:.1f}%
     Delta = {rej_q4_wrong - rej_q1_wrong:+.1f}pp
     >> {"CONFIRME (taux de rejet plus eleve en Q4)" if rej_q4_wrong > rej_q1_wrong + 5 else "MITIGE" if rej_q4_wrong > rej_q1_wrong else "INFIRME"}

[X4] Conf(x) plus basse en Q4 ?
     Q1 : Conf(x) = {CF[get_q_mask(0)].mean()*100:.2f}%
     Q4 : Conf(x) = {CF[get_q_mask(3)].mean()*100:.2f}%
     Delta = {(CF[get_q_mask(3)].mean()-CF[get_q_mask(0)].mean())*100:+.2f}pp
     >> {"CONFIRME" if CF[get_q_mask(3)].mean() < CF[get_q_mask(0)].mean() - 0.005 else "MITIGE"}

[X5] r(w_E3, Conf(x)) = {r_w_conf:+.4f}  p={p_w_conf:.2e}
     r(w_E3, rejected) = {r_w_rej:+.4f}  p={p_w_rej:.2e}
     >> {"CONFIRME (w_E3 eleve -> Conf(x) basse)" if r_w_conf < -0.05 and p_w_conf < 0.05 else "MITIGE"}
""")

# -- Figure de synthese --------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# (1,1) Taux de rejet par quartile : E3 faux vs E3 correct
ax = axes[0,0]
q_labs = ['Q1','Q2','Q3','Q4']
rej_wrong_q  = []
rej_right_q  = []
for q in range(4):
    mq = get_q_mask(q)
    mw = mq & (C_E3 == 0)
    mc = mq & (C_E3 == 1)
    rej_wrong_q.append(REJ[mw].mean()*100 if mw.sum()>0 else np.nan)
    rej_right_q.append(REJ[mc].mean()*100 if mc.sum()>0 else np.nan)

x = np.arange(4)
w = 0.35
ax.bar(x-w/2, rej_wrong_q,  width=w, color='#E84855', alpha=0.85, label='E3 wrong')
ax.bar(x+w/2, rej_right_q, width=w, color='#2E86AB', alpha=0.85, label='E3 correct')
for i, (vw, vc) in enumerate(zip(rej_wrong_q, rej_right_q)):
    if not np.isnan(vw): ax.text(i-w/2, vw+0.5, f'{vw:.1f}%', ha='center', fontsize=9, fontweight='bold', color='#C0392B')
    if not np.isnan(vc): ax.text(i+w/2, vc+0.5, f'{vc:.1f}%', ha='center', fontsize=9, fontweight='bold', color='#1F4E79')
ax.set_xticks(x); ax.set_xticklabels([f'Q{i+1}' for i in range(4)])
ax.set_ylabel('Rejection rate (%)')
ax.set_title('[X3] Rejection rate by R_i quartile\nRed=E3 wrong, Blue=E3 correct\nKey: does Q4-wrong get rejected more?', fontweight='bold', fontsize=10)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# (1,2) Conf(x) par quartile
ax2 = axes[0,1]
cf_q   = [CF[get_q_mask(q)].mean()*100 for q in range(4)]
cf_q_w = [CF[get_q_mask(q) & (C_E3==0)].mean()*100 if (get_q_mask(q)&(C_E3==0)).sum()>0 else np.nan for q in range(4)]
ax2.plot(q_labs, cf_q,   color='#1F4E79', marker='o', lw=2, label='All E3 images')
ax2.plot(q_labs, cf_q_w, color='#E84855', marker='s', lw=2, ls='--', label='E3 wrong images')
ax2.axhline(theta*100, color='gray', ls=':', lw=1.5, label=f'theta={theta:.2f}')
ax2.set_ylabel('Mean fused Conf(x) (%)')
ax2.set_title('[X4] Fused confidence by R_E3 quartile\nDoes high R_i -> lower Conf(x)?', fontweight='bold', fontsize=10)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

# (2,1) E4 accuracy et desaccord E3-E4 par quartile
ax3 = axes[1,0]
e4_acc_q = [C_E4[get_q_mask(q)].mean()*100 for q in range(4)]
disagree_q = [(1-Ag[get_q_mask(q)]).mean()*100 for q in range(4)]
ax3.bar(x-w/2, e4_acc_q,   width=w, color='#1F4E79', alpha=0.85, label='E4 accuracy')
ax3.bar(x+w/2, disagree_q, width=w, color='#F39C12', alpha=0.85, label='E3 != E4 rate')
for i, (va, vd) in enumerate(zip(e4_acc_q, disagree_q)):
    ax3.text(i-w/2, va+0.3, f'{va:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax3.text(i+w/2, vd+0.3, f'{vd:.1f}%', ha='center', fontsize=9, fontweight='bold', color='#7D6608')
ax3.set_xticks(x); ax3.set_xticklabels([f'Q{i+1}' for i in range(4)])
ax3.set_ylabel('%')
ax3.set_title('[X2] E4 accuracy and E3/E4 disagreement rate\nby R_E3 quartile\nKey: when E3 high-R (Q4), does E4 stay correct?', fontweight='bold', fontsize=10)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, axis='y')
ax3.spines['top'].set_visible(False); ax3.spines['right'].set_visible(False)

# (2,2) scatter w_E3 vs Conf(x)
ax4 = axes[1,1]
idx_s = np.random.choice(len(w_E3), min(1000, len(w_E3)), replace=False)
sc = ax4.scatter(w_E3[idx_s]*100, CF[idx_s]*100,
                  c=C_E3[idx_s], cmap='RdBu', alpha=0.3, s=8)
z = np.polyfit(w_E3, CF, 1)
xfit = np.linspace(w_E3.min(), w_E3.max(), 100)
ax4.plot(xfit*100, np.poly1d(z)(xfit)*100, color='black', lw=2,
         label=f'r={r_w_conf:+.3f} (p={p_w_conf:.1e})')
ax4.axhline(theta*100, color='gray', ls=':', lw=1.5, label=f'theta={theta:.2f}')
ax4.set_xlabel('E3 MobileNet gating weight w_E3 (%)')
ax4.set_ylabel('Fused Conf(x) (%)')
ax4.set_title('[X5] w_E3 vs Conf(x)\nDoes high E3 weight -> lower fused confidence?', fontweight='bold', fontsize=10)
ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3)
ax4.spines['top'].set_visible(False); ax4.spines['right'].set_visible(False)
plt.colorbar(sc, ax=ax4, label='E3 correct (1) / wrong (0)')

plt.suptitle('Verification finale -- Chaine causale R_i -> Rejection\n'
             'X1-X5 : mecanisme "E3 haut-R_i faux -> desaccord -> rejet" confirme ou infirme',
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
path = os.path.join(FIG_DIR, 'fig_verification_causale_finale.png')
plt.savefig(path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n  [Figure] {path}")
print("\nDONE. See the summary above (results X1 to X5).")
