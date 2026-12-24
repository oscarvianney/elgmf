"""
Extraction des statistiques nécessaires pour générer les figures 2, 4,
et complémentarité depuis les vraies prédictions.

Durée estimée : 10-20 min (pas de génération de figures)
Sortie : statistiques numériques à copier-coller pour génération externe

Usage : python run_extract_stats_figures.py
"""

import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf.config import *
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_handcrafted_for_fold
from elgmf.cnn_expert import extract_embeddings_for_fold, build_cnn, finetune_cnn
from elgmf.experts import (train_expert, calibrate_expert, predict_proba,
                                   EXPERT_DEFINITIONS)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ALL_EXP      = list(EXPERT_DEFINITIONS.keys())
CNN_EXP      = ['mobilenet_svm', 'efficientnet_svm', 'squeezenet_svm']
CNN_LABELS   = {'mobilenet_svm': 'MobileNetV2',
                'efficientnet_svm': 'EfficientNet-B0',
                'squeezenet_svm': 'SqueezeNet'}

print("=" * 65)
print("  Extraction des statistiques pour les figures 2, 4, compl.")
print("=" * 65)

all_paths, all_labels, class_names, _ = load_dataset()
folds = make_folds(all_paths, all_labels)
N_CLASSES = len(class_names)

# Accumulateurs
y_all          = []
y_pred_elgmf   = []
errors_by_exp  = {n: [] for n in ALL_EXP}

# Reliability : conf max + correct pour chaque image
rel_before = {n: {'conf': [], 'correct': []} for n in CNN_EXP}
rel_after  = {n: {'conf': [], 'correct': []} for n in CNN_EXP}

for fold_idx, fold in enumerate(folds):
    print(f"\n  Fold {fold_idx+1}/{N_FOLDS}...", end=' ', flush=True)

    splits = {
        'train':     (all_paths[fold['train']],     all_labels[fold['train']]),
        'val_calib': (all_paths[fold['val_calib']], all_labels[fold['val_calib']]),
        'test':      (all_paths[fold['test']],      all_labels[fold['test']]),
    }
    y_test = splits['test'][1]
    y_all.append(y_test)

    hc_feats = extract_handcrafted_for_fold(all_paths, fold, fold_idx)
    cnn_models, cnn_embs = {}, {}
    for bname in CNN_BACKBONES:
        mp = os.path.join(MODEL_DIR, f'{bname}_fold{fold_idx}.pt')
        if os.path.exists(mp):
            model, _, _ = build_cnn(bname, n_classes=N_CLASSES, pretrained=False)
            model.load_state_dict(torch.load(mp, map_location=DEVICE))
            model.eval()
        else:
            model, _, _ = finetune_cnn(
                bname, splits['train'][0], splits['train'][1],
                splits['val_calib'][0], splits['val_calib'][1],
                n_classes=N_CLASSES, fold_idx=fold_idx, device=DEVICE)
        cnn_models[bname] = model
        cnn_embs[bname]   = extract_embeddings_for_fold(
            bname, model, all_paths, fold, fold_idx, device=DEVICE)
        model.cpu()

    def get_feat(exp_name, split):
        k, _ = EXPERT_DEFINITIONS[exp_name]
        if k == 'lbp':  return hc_feats[split]['lbp']
        if k == 'glcm': return hc_feats[split]['glcm']
        return cnn_embs[k][split]

    pipes, calibs = {}, {}
    for exp in ALL_EXP:
        p, _ = train_expert(exp,
                            get_feat(exp, 'train'), splits['train'][1],
                            get_feat(exp, 'val_calib'), splits['val_calib'][1],
                            fold_idx=fold_idx)
        pipes[exp]  = p
        calibs[exp] = calibrate_expert(p, get_feat(exp, 'val_calib'),
                                       splits['val_calib'][1], exp, fold_idx)

    # Fusion uniforme calibrée -> confusion matrix ELGMF (proxy)
    all_p = [predict_proba(calibs[e], get_feat(e, 'test')) for e in ALL_EXP]
    P_fused = np.mean(all_p, axis=0)
    y_pred_elgmf.append(P_fused.argmax(axis=1))

    # Erreurs par expert -> complémentarité
    for exp in ALL_EXP:
        yp = predict_proba(calibs[exp], get_feat(exp, 'test')).argmax(axis=1)
        errors_by_exp[exp].append((yp != y_test).astype(float))

    # Reliability : conf + correct avant/après calibration
    for exp in CNN_EXP:
        P_b = predict_proba(pipes[exp],  get_feat(exp, 'test'))
        P_a = predict_proba(calibs[exp], get_feat(exp, 'test'))
        correct = (P_a.argmax(axis=1) == y_test).astype(float)
        rel_before[exp]['conf'].append(P_b.max(axis=1))
        rel_before[exp]['correct'].append(correct)
        rel_after[exp]['conf'].append(P_a.max(axis=1))
        rel_after[exp]['correct'].append(correct)

    print("OK")

# ?? Concaténer ????????????????????????????????????????????????????????????????
y_cat     = np.concatenate(y_all)
ypred_cat = np.concatenate(y_pred_elgmf)
for exp in ALL_EXP:
    errors_by_exp[exp] = np.concatenate(errors_by_exp[exp])
for exp in CNN_EXP:
    for key in ('conf', 'correct'):
        rel_before[exp][key] = np.concatenate(rel_before[exp][key])
        rel_after[exp][key]  = np.concatenate(rel_after[exp][key])

# ?? ECE par binning ???????????????????????????????????????????????????????????
def compute_ece_and_bins(conf, correct, n_bins=10):
    edges   = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf <= hi)
        n    = mask.sum()
        counts.append(int(n))
        if n > 0:
            centers.append(float(conf[mask].mean()))
            accs.append(float(correct[mask].mean()))
        else:
            centers.append(float((lo + hi) / 2))
            accs.append(float('nan'))
    ece = sum(c * abs(a - b) for b, a, c in zip(centers, accs, counts)
              if not (isinstance(a, float) and a != a)) / max(len(conf), 1) * 100
    return centers, accs, counts, ece

# ??????????????????????????????????????????????????????????????????????????????
print("\n\n" + "=" * 65)
print("RÉSULTATS — COPIER-COLLER TOUT CE QUI SUIT")
print("=" * 65)

# ??? 1. MATRICE DE CONFUSION ??????????????????????????????????????????????????
cm = confusion_matrix(y_cat, ypred_cat, labels=list(range(N_CLASSES)))
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

print("\n### FIGURE 2 — MATRICE DE CONFUSION (row-normalisée, %)")
print(f"Classes : {class_names}")
print("cm_pct = np.array([")
for i, row in enumerate(cm_pct):
    vals = ', '.join(f'{v:.4f}' for v in row)
    print(f"    [{vals}],   # {class_names[i]}")
print("])")
print(f"Accuracy globale = {(ypred_cat == y_cat).mean()*100:.2f}%")

# ??? 2. RELIABILITY DIAGRAMS ??????????????????????????????????????????????????
print("\n### FIGURE 4 — RELIABILITY DIAGRAMS")
for exp in CNN_EXP:
    lbl = CNN_LABELS[exp]
    cb, ab, nb, ece_b = compute_ece_and_bins(
        rel_before[exp]['conf'], rel_before[exp]['correct'])
    ca, aa, na, ece_a = compute_ece_and_bins(
        rel_after[exp]['conf'],  rel_after[exp]['correct'])
    print(f"\n  {lbl}:")
    print(f"    ECE_avant  = {ece_b:.4f}%")
    print(f"    ECE_apres  = {ece_a:.4f}%")
    print(f"    # Avant calibration (bin_center, accuracy, count)")
    print(f"    before = {list(zip([round(x,4) for x in cb], [round(x,4) if not (isinstance(x,float) and x!=x) else None for x in ab], nb))}")
    print(f"    # Après calibration (bin_center, accuracy, count)")
    print(f"    after  = {list(zip([round(x,4) for x in ca], [round(x,4) if not (isinstance(x,float) and x!=x) else None for x in aa], na))}")

# ??? 3. COMPLÉMENTARITÉ ???????????????????????????????????????????????????????
print("\n### FIGURE COMPLÉMENTARITÉ")
error_rates = np.array([errors_by_exp[e].mean() for e in ALL_EXP])
corr = np.zeros((len(ALL_EXP), len(ALL_EXP)))
for i, ei in enumerate(ALL_EXP):
    for j, ej in enumerate(ALL_EXP):
        corr[i, j] = np.corrcoef(errors_by_exp[ei], errors_by_exp[ej])[0, 1]

exp_short = ['E1 LBP', 'E2 GLCM', 'E3 MobileNet', 'E4 EfficientNet', 'E5 SqueezeNet']
print(f"\n  Taux d'erreur individuels (%) :")
for lbl, er in zip(exp_short, error_rates):
    print(f"    {lbl:20s}: {er*100:.4f}%")

print(f"\n  error_rates = np.array({[round(x,6) for x in error_rates.tolist()]})")
print(f"\n  Matrice de corrélation des erreurs :")
print("  corr_matrix = np.array([")
for i, row in enumerate(corr):
    vals = ', '.join(f'{v:.4f}' for v in row)
    print(f"      [{vals}],   # {exp_short[i]}")
print("  ])")

print("\n" + "=" * 65)
print("FIN — Copiez tout ce qui précède et envoyez-le")
print("=" * 65)
