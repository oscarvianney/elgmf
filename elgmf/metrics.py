"""
ELGMF - Module 7 : Metriques, figures de resultats et tableaux
"""

import numpy as np
import pandas as pd
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix,
    roc_auc_score, average_precision_score, classification_report
)
from scipy.stats import pointbiserialr
from elgmf.experts import compute_calibration_metrics
from elgmf.config import *


# -- Metriques de classification -----------------------------------------------

def compute_classification_metrics(y_true, probs, class_names=CLASS_NAMES):
    """Calcule toutes les metriques de classification."""
    y_pred = probs.argmax(axis=1)
    n_cls  = len(class_names)

    metrics = {
        'Accuracy':          accuracy_score(y_true, y_pred),
        'Balanced_Accuracy': balanced_accuracy_score(y_true, y_pred),
        'Macro_F1':          f1_score(y_true, y_pred, average='macro',
                                     zero_division=0),
        'Weighted_F1':       f1_score(y_true, y_pred, average='weighted',
                                     zero_division=0),
        'Macro_Precision':   precision_score(y_true, y_pred, average='macro',
                                            zero_division=0),
        'Macro_Recall':      recall_score(y_true, y_pred, average='macro',
                                         zero_division=0),
    }

    # AUC multi-classe (OvR)
    try:
        if probs.shape[1] == 2:
            metrics['Macro_AUC'] = roc_auc_score(y_true, probs[:, 1])
        else:
            metrics['Macro_AUC'] = roc_auc_score(
                y_true, probs, multi_class='ovr', average='macro')
    except Exception:
        metrics['Macro_AUC'] = np.nan

    # Calibration
    cal = compute_calibration_metrics(probs, y_true)
    metrics.update(cal)

    return metrics


# -- Metriques selectives ------------------------------------------------------

def compute_selective_metrics(y_true, probs, theta=0.5):
    """
    Calcule les metriques de prediction selective.
    Retourne dict avec coverage, selective accuracy, selective risk, AURC.
    """
    confidence = probs.max(axis=1)
    y_pred     = probs.argmax(axis=1)
    correct    = (y_pred == y_true).astype(float)

    accepted_mask = confidence >= theta
    coverage      = accepted_mask.mean()

    if accepted_mask.sum() == 0:
        return {'Coverage': coverage, 'Sel_Accuracy': np.nan,
                'Sel_Risk': np.nan, 'AURC': np.nan, 'E_AURC': np.nan}

    sel_acc  = correct[accepted_mask].mean()
    sel_risk = 1.0 - sel_acc

    # AURC - Area Under Risk-Coverage curve
    aurc, e_aurc = compute_aurc(y_true, probs)

    return {
        'Coverage':     coverage,
        'Sel_Accuracy': sel_acc,
        'Sel_Risk':     sel_risk,
        'AURC':         aurc,
        'E_AURC':       e_aurc,
    }


def _trapz(y, x):
    """Integrale trapezoidale compatible NumPy < 2.0 et >= 2.0."""
    try:
        return float(np.trapezoid(y, x))
    except AttributeError:
        return float(np.trapz(y, x))


def risk_coverage_curve(y_true, probs):
    """
    Risk-coverage curve of a classifier ranked by its confidence (largest probability): the coverages k / n and the
    risk of the k most confident images, for k = 1 .. n. Also returns the 0/1 vector of correct predictions.

    Images with exactly the same confidence have no order of their own: a sort puts them in an order that depends on
    the row order and on the sorting routine of the platform, and a method that gives the probability 1.0 to many
    images (isotonic experts) would get a curve that changes from one machine to the other. The curve therefore uses,
    at each coverage level, the expected number of correct predictions when the images of a tie come in random
    order. The risk is linear in that number, so this is exactly the expected risk over the random orders. Without
    ties it is the usual curve.
    """
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    n = len(y_true)

    order = np.argsort(-confidence, kind="stable")
    conf_sorted = confidence[order]
    cum = np.cumsum(correct[order])                       # correct predictions among the k most confident, in this order

    # ties: inside a group of equal confidence, the k-th image brings (correct in the group) / (size of the group)
    first = np.concatenate(([True], conf_sorted[1:] != conf_sorted[:-1]))
    starts = np.flatnonzero(first)
    ends = np.concatenate((starts[1:], [n]))
    group = np.cumsum(first) - 1
    before = np.where(starts > 0, cum[np.maximum(starts - 1, 0)], 0.0)
    share = (cum[ends - 1] - before) / (ends - starts)
    position = np.arange(n) - starts[group] + 1
    expected_cum = before[group] + position * share[group]

    k = np.arange(1, n + 1)
    return k / n, 1.0 - expected_cum / k, correct


def compute_aurc(y_true, probs):
    """AURC and E-AURC (area under the risk-coverage curve of risk_coverage_curve, and its excess over the optimum)."""
    coverages, risks, correct = risk_coverage_curve(y_true, probs)
    k = np.arange(1, len(correct) + 1)
    aurc = _trapz(risks, coverages)

    # E-AURC = AURC - AURC optimal (all the correct predictions first)
    correct_opt = np.sort(correct)[::-1]
    risks_opt   = 1.0 - np.cumsum(correct_opt) / k
    aurc_opt    = _trapz(risks_opt, coverages)
    e_aurc      = aurc - aurc_opt

    return float(aurc), float(e_aurc)


def compute_reject_per_class(y_true, decisions, class_names=CLASS_NAMES):
    """
    Calcule la distribution des rejets par classe.
    decisions : array int, -1 si rejete.
    """
    rows = []
    for cls_idx, cls_name in enumerate(class_names):
        mask_cls    = y_true == cls_idx
        n_cls       = mask_cls.sum()
        n_rejected  = (decisions[mask_cls] == -1).sum()
        n_correct   = ((decisions[mask_cls] != -1) &
                       (decisions[mask_cls] == cls_idx)).sum()
        n_error     = ((decisions[mask_cls] != -1) &
                       (decisions[mask_cls] != cls_idx)).sum()
        rows.append({
            'Class':       cls_name,
            'Total':       n_cls,
            'Rejected':    n_rejected,
            'Accepted_Correct': n_correct,
            'Accepted_Error':   n_error,
            'Reject_Rate': n_rejected / max(n_cls, 1),
            'Error_Rate':  n_error / max(n_cls, 1),
        })
    return pd.DataFrame(rows)


# -- RQ7 : correlation focus score / justesse ----------------------------------

def analyze_focus_correctness(focus_scores_per_expert, predictions_per_expert,
                              y_true, expert_names, class_names=CLASS_NAMES,
                              save_dir=FIG_DIR):
    """
    RQ7 : correlation point-biseriale entre R_i(x) et justesse de E_i.
    Produit Figure 9 et tableau de correlations.
    """
    os.makedirs(save_dir, exist_ok=True)
    results = []
    plot_data = {}

    for name in expert_names:
        if name not in focus_scores_per_expert:
            continue
        R = focus_scores_per_expert[name]
        preds = predictions_per_expert[name]
        correct = (preds == y_true).astype(float)

        if len(np.unique(correct)) < 2:
            corr, pval = np.nan, np.nan
        else:
            corr, pval = pointbiserialr(correct, R)

        results.append({
            'Expert':      name,
            'N':           len(y_true),
            'Correlation': round(corr, 4) if not np.isnan(corr) else np.nan,
            'P_value':     round(pval, 4) if not np.isnan(pval) else np.nan,
            'Significant': (pval < ALPHA_STAT) if not np.isnan(pval) else False,
        })
        plot_data[name] = (R, correct)

    df_corr = pd.DataFrame(results)

    # Figure 9 : boxplot R_i(x) correct vs incorrect
    cnn_experts = [n for n in expert_names
                   if n in focus_scores_per_expert]
    if cnn_experts:
        fig, axes = plt.subplots(1, len(cnn_experts),
                                 figsize=(5*len(cnn_experts), 5))
        if len(cnn_experts) == 1:
            axes = [axes]

        for ax, name in zip(axes, cnn_experts):
            R, correct = plot_data[name]
            df_plot = pd.DataFrame({'Focus Score R(x)': R,
                                    'Prediction': ['Correct' if c else 'Incorrect'
                                                   for c in correct]})
            sns.boxplot(data=df_plot, x='Prediction', y='Focus Score R(x)',
                        palette={'Correct': 'steelblue', 'Incorrect': 'tomato'},
                        ax=ax)
            r_row = df_corr[df_corr['Expert'] == name]
            if len(r_row):
                r_val = r_row['Correlation'].values[0]
                p_val = r_row['P_value'].values[0]
                ax.set_title(f"{name}\nr={r_val:.3f}, p={p_val:.3f}",
                             fontsize=9)
            ax.set_xlabel("")
            ax.grid(True, alpha=0.3)

        plt.suptitle("RQ7 - Focus Score vs Prediction Correctness",
                     fontweight='bold', fontsize=11)
        plt.tight_layout()
        path = os.path.join(save_dir, "fig9_focus_correctness.png")
        plt.savefig(path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  [Figure 9] Saved: {path}")

    return df_corr


# -- Figure 2 : Confusion Matrix -----------------------------------------------

def plot_confusion_matrix(y_true, y_pred, class_names, title="ELGMF",
                          save_dir=FIG_DIR, fname="fig2_confusion_matrix.png"):
    """
    Figure 2 : deux pannaux cote a cote - counts et normalise.
    Resolution 300 dpi, police agranie pour publication IEEE.
    """
    os.makedirs(save_dir, exist_ok=True)
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    labels = [c.capitalize() for c in class_names]

    # Panneau gauche : counts bruts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                ax=axes[0], linewidths=0.8, linecolor='gray',
                annot_kws={'size': 13, 'weight': 'bold'})
    axes[0].set_title(f"{title} - Raw Counts", fontweight='bold', fontsize=13)
    axes[0].set_xlabel("Predicted Class", fontsize=11)
    axes[0].set_ylabel("True Class", fontsize=11)
    axes[0].tick_params(labelsize=11)

    # Panneau droit : normalise (plus informatif pour le papier)
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=labels, yticklabels=labels,
                ax=axes[1], linewidths=0.8, linecolor='gray',
                vmin=0, vmax=1,
                annot_kws={'size': 13, 'weight': 'bold'})
    axes[1].set_title(f"{title} - Normalized (row-wise)", fontweight='bold', fontsize=13)
    axes[1].set_xlabel("Predicted Class", fontsize=11)
    axes[1].set_ylabel("True Class", fontsize=11)
    axes[1].tick_params(labelsize=11)

    plt.suptitle("Confusion Matrices: ELGMF (aggregated over 5 folds)",
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, fname)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 2] Saved: {path}")
    return path


# -- Figure 4 : Risk-Coverage Curve --------------------------------------------

def plot_risk_coverage_curves(methods_probs, y_true, class_names,
                              save_dir=FIG_DIR, operating_coverage=None):
    """
    Figure 4 : courbes risk-coverage.
    Axe Y resserre sur [0, 0.08] pour mieux voir les differences.
    operating_coverage : coverage of the operating point of ELGMF (fraction of accepted images), annotated on
    the curve of ELGMF; no annotation if None.
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    palette = sns.color_palette("tab10", len(methods_probs))
    lw_map = {'ELGMF': 3.0}

    for ax_idx, ax in enumerate(axes):
        for (name, probs), color in zip(methods_probs.items(), palette):
            coverages, risks, _ = risk_coverage_curve(y_true, probs)
            aurc, _    = compute_aurc(y_true, probs)
            lw         = lw_map.get(name, 1.5)
            ls         = '-' if name == 'ELGMF' else '--'
            ax.plot(coverages, risks,
                    label=f"{name} (AURC={aurc*100:.3f}%)",
                    color=color, lw=lw, linestyle=ls)

        # Annotation point clinique ELGMF
        if 'ELGMF' in methods_probs and operating_coverage is not None:
            _covs, _rsk, _ = risk_coverage_curve(y_true, methods_probs['ELGMF'])
            _n    = len(y_true)
            _target_idx = int(operating_coverage * _n) - 1
            if 0 <= _target_idx < _n:
                ax.annotate(f'ELGMF\n{operating_coverage*100:.1f}% cov\n{_rsk[_target_idx]*100:.2f}% risk',
                            xy=(_covs[_target_idx], _rsk[_target_idx]),
                            xytext=(_covs[_target_idx]-0.18,
                                    _rsk[_target_idx]+0.005*(1 if ax_idx==0 else 3)),
                            fontsize=8, color='#1F4E79', fontweight='bold',
                            arrowprops=dict(arrowstyle='->', color='#1F4E79', lw=1.2))

        ax.set_xlabel("Coverage", fontsize=12)
        ax.set_ylabel("Selective Risk (error rate on accepted)", fontsize=12)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)

    # Panneau gauche : vue complete
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Risk-Coverage Curves (full scale)",
                       fontweight='bold', fontsize=13)

    # Panneau droit : vue zoomee sur [0, 0.08] - distingue mieux les methodes
    axes[1].set_ylim(0, 0.08)
    axes[1].set_title("Risk-Coverage Curves (zoomed, risk <= 8%)",
                       fontweight='bold', fontsize=13)

    plt.suptitle("Risk-coverage curves\n"
                 "Dashed = baselines | Solid = ELGMF",
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig4_risk_coverage.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 4] Saved: {path}")
    return path


# -- Figure 5 : Distribution des poids ----------------------------------------

def plot_weight_distributions(weights_all, expert_names,
                              save_dir=FIG_DIR):
    """
    Figure 5 : violin/box plots de la distribution des poids w_i(x).
    weights_all : (n_samples, n_experts)
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    df = pd.DataFrame(weights_all, columns=expert_names)

    # Boxplot
    df.boxplot(ax=axes[0], vert=True,
               boxprops=dict(color='steelblue'),
               medianprops=dict(color='tomato', lw=2))
    axes[0].set_title("Expert Weight Distribution (Boxplot)", fontweight='bold')
    axes[0].set_ylabel("Weight w_i(x)")
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].grid(True, alpha=0.3)

    # Violin
    df_melt = df.melt(var_name='Expert', value_name='Weight')
    sns.violinplot(data=df_melt, x='Expert', y='Weight',
                   palette='Blues', ax=axes[1], inner='quartile')
    axes[1].set_title("Expert Weight Distribution (Violin)", fontweight='bold')
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "fig5_weight_distributions.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 5] Saved: {path}")
    return path


# -- Figure 7 : Ablation --------------------------------------------------------

def plot_ablation(ablation_results, save_dir=FIG_DIR):
    """
    Figure 7 : ablation study avec fleches indiquant la direction souhaitee.
    Format publication IEEE : 300 dpi, polices lisibles, labels complets.
    """
    os.makedirs(save_dir, exist_ok=True)
    configs = list(ablation_results.keys())

    # (metrique, label affiche, direction souhaitee, ylim ou None)
    metrics_cfg = [
        ('Balanced_Accuracy', 'Balanced Accuracy (higher is better up)',   'up',   (0.95, 1.00)),
        ('Macro_F1',          'Macro-F1 (higher is better up)',             'up',   (0.95, 1.00)),
        ('ECE',               'ECE % (lower is better down)',               'down', None),
        ('AURC',              'AURC % (lower is better down)',              'down', None),
    ]

    fig, axes = plt.subplots(1, len(metrics_cfg), figsize=(6*len(metrics_cfg), 6))

    palette = sns.color_palette("Blues_d", len(configs))
    # La derniere config (A6, ELGMF complet) est plus sombre
    palette[-1] = (0.12, 0.30, 0.55)

    config_labels = {
        'A1_no_calib':   'A1: No calibration',
        'A2_calib_only': 'A2: Calib. + Uniform',
        'A3_conf_only':  'A3: + Confidence gating',
        'A4_conf_focus': 'A4: + Focus gating',
        'A5_reject':     'A5: + Reject (fixed theta)',
        'A6_risk_theta': 'A6: ELGMF full',
    }
    clabels = [config_labels.get(c, c) for c in configs]

    for ax, (metric, title, direction, ylim) in zip(axes, metrics_cfg):
        vals = [ablation_results[c].get(metric, np.nan) for c in configs]
        # Convertir ECE et AURC en pourcentages pour la lisibilite
        if metric in ('ECE', 'AURC'):
            vals = [v*100 if not np.isnan(v) else np.nan for v in vals]

        bars = ax.barh(clabels, vals, color=palette, edgecolor='white', linewidth=0.5)

        # Annotation valeurs sur les barres
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_width() + max(vals)*0.01,
                        bar.get_y() + bar.get_height()/2,
                        f'{val:.3f}', va='center', fontsize=9, fontweight='bold')

        # Fleche direction
        arrow_label = 'better ->' if direction == 'up' else 'better <-'
        ax.set_title(f"{title}\n({arrow_label})",
                     fontweight='bold', fontsize=10, pad=6)
        ax.set_xlabel("Score" + (" (%)" if metric in ('ECE','AURC') else ""), fontsize=10)
        if ylim:
            ax.set_xlim(ylim[0], ylim[1] + (ylim[1]-ylim[0])*0.15)
        ax.grid(True, alpha=0.3, axis='x')
        ax.tick_params(labelsize=9)

    plt.suptitle("Ablation Study: Incremental Component Analysis",
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig7_ablation.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 7] Saved: {path}")
    return path


# -- Figure 10 : Distribution des rejets par classe ---------------------------

def plot_reject_per_class(df_reject, save_dir=FIG_DIR):
    """Figure 10 : barplot empile des rejets par classe."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Taux de rejet vs erreur
    x = np.arange(len(df_reject))
    w = 0.35
    axes[0].bar(x - w/2, df_reject['Reject_Rate'], w,
                label='Reject Rate', color='tomato', alpha=0.8)
    axes[0].bar(x + w/2, df_reject['Error_Rate'], w,
                label='Error Rate (accepted)', color='steelblue', alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_reject['Class'], rotation=15)
    axes[0].set_ylabel("Rate")
    axes[0].set_title("Reject Rate vs Error Rate per Class", fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')

    # Barplot empile
    bottom_accept = df_reject['Accepted_Correct'].values
    bottom_error  = bottom_accept + df_reject['Accepted_Error'].values
    axes[1].bar(df_reject['Class'], df_reject['Accepted_Correct'],
                label='Accepted Correct', color='steelblue', alpha=0.85)
    axes[1].bar(df_reject['Class'], df_reject['Accepted_Error'],
                bottom=bottom_accept,
                label='Accepted Error', color='orange', alpha=0.85)
    axes[1].bar(df_reject['Class'], df_reject['Rejected'],
                bottom=bottom_error,
                label='Rejected', color='tomato', alpha=0.85)
    axes[1].set_ylabel("Number of samples")
    axes[1].set_title("Decision Distribution per Class", fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].tick_params(axis='x', rotation=15)

    plt.tight_layout()
    path = os.path.join(save_dir, "fig10_reject_per_class.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 10] Saved: {path}")
    return path


# -- Sauvegarde des tableaux LaTeX --------------------------------------------

def save_results_csv(df, name, save_dir=RESULT_DIR):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}.csv")
    df.to_csv(path, index=False)
    # Aussi en LaTeX
    tex_path = os.path.join(save_dir, f"{name}.tex")
    try:
        df.to_latex(tex_path, index=False, float_format="%.4f",
                    escape=False, bold_rows=False)
    except Exception:
        pass
    print(f"  [Table] Saved: {path}")
    return path


# -- Per-class metrics ---------------------------------------------------------

def compute_per_class_metrics(y_true, probs, class_names=CLASS_NAMES):
    """
    Calcule precision, recall, F1 par classe.
    Retourne un DataFrame.
    """
    from sklearn.metrics import precision_recall_fscore_support
    y_pred = probs.argmax(axis=1)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))),
        zero_division=0)
    df = pd.DataFrame({
        'Class':     class_names,
        'Precision': np.round(prec, 4),
        'Recall':    np.round(rec,  4),
        'F1':        np.round(f1,   4),
        'Support':   support,
    })
    return df


# -- Figure comparative ELGMF vs baselines ------------------------------------

def plot_baseline_comparison(fold_metrics, save_dir=FIG_DIR):
    """
    Figure centrale : barplot ELGMF vs toutes les baselines
    sur les 4 metriques principales avec barres d'erreur (std).
    """
    os.makedirs(save_dir, exist_ok=True)

    methods_ordered = [
        'Single_LBP_KNN', 'Single_GLCM_MLP',
        'Single_MobileNet_SVM', 'Single_EfficientNet_SVM', 'Single_SqueezeNet_SVM',
        'Best_Single', 'B0_Hard_Voting',
        'B1_Uniform', 'B2_Static', 'B3_Conf_Only', 'B4_Focus_Only',
        'B6_Stacking', 'ELGMF'
    ]
    metrics_plot = ['Balanced_Accuracy', 'Macro_F1', 'ECE', 'AURC']
    metric_labels = {
        'Balanced_Accuracy': 'Balanced Accuracy (up)',
        'Macro_F1':          'Macro F1 (up)',
        'ECE':               'ECE (down)',
        'AURC':              'AURC (down)',
    }

    # Couleurs : experts = bleu, baselines = orange, ELGMF = vert
    def color_for(m):
        if m.startswith('Single'):    return '#5B9BD5'
        if m == 'Best_Single':        return '#1565C0'   # bleu fonce
        if m == 'ELGMF':              return '#70AD47'   # vert
        if m == 'B0_Hard_Voting':     return '#795548'   # marron
        return '#ED7D31'                                  # orange

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics_plot):
        means, stds, labels, colors = [], [], [], []
        for m in methods_ordered:
            vals = [v.get(metric, np.nan) for v in fold_metrics.get(m, [])]
            v    = [x for x in vals if not np.isnan(x)]
            if not v:
                continue
            means.append(np.mean(v))
            stds.append(np.std(v))
            labels.append(m.replace('Single_', '').replace('_', '\n'))
            colors.append(color_for(m))

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=stds, color=colors, alpha=0.85,
                      capsize=4, error_kw={'elinewidth': 1.2, 'ecolor': '#333'})

        # Annoter la barre ELGMF
        elgmf_idx = labels.index('ELGMF') if 'ELGMF' in labels else None
        if elgmf_idx is not None:
            ax.bar(x[elgmf_idx], means[elgmf_idx], color='#70AD47',
                   alpha=1.0, edgecolor='#2E7D32', linewidth=2)
            ax.annotate('* ELGMF',
                        xy=(x[elgmf_idx], means[elgmf_idx] + stds[elgmf_idx]),
                        xytext=(0, 6), textcoords='offset points',
                        ha='center', fontsize=8, fontweight='bold',
                        color='#2E7D32')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=30, ha='right')
        ax.set_title(metric_labels[metric], fontweight='bold', fontsize=11)
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, min(1.05, max(means) * 1.25) if means else 1)

    # Legende
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#5B9BD5', label='Single experts'),
        Patch(facecolor='#1565C0', label='Best single expert'),
        Patch(facecolor='#795548', label='Hard voting'),
        Patch(facecolor='#ED7D31', label='Soft fusion baselines'),
        Patch(facecolor='#70AD47', label='ELGMF (proposed)'),
    ]
    fig.legend(handles=legend_elements, loc='upper center',
               ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.01),
               frameon=True)

    plt.suptitle('ELGMF vs All Baselines - Main Metrics\n(mean +- std over folds)',
                 fontweight='bold', fontsize=13, y=1.04)
    plt.tight_layout()

    path = os.path.join(save_dir, "fig_elgmf_vs_baselines.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure] ELGMF vs Baselines saved: {path}")
    return path


# -- Figure radar / spider chart -----------------------------------------------

def plot_radar_comparison(fold_metrics, save_dir=FIG_DIR):
    """
    Radar chart comparant ELGMF aux meilleures baselines
    sur 5 dimensions : F1, Bal.Acc, 1-ECE, 1-AURC, Coverage.
    """
    os.makedirs(save_dir, exist_ok=True)

    methods_to_plot = {
        'Best Single Expert': 'Best_Single',
        'Hard Voting':        'B0_Hard_Voting',
        'B1 Uniform Voting':  'B1_Uniform',
        'B6 Stacking':        'B6_Stacking',
        'ELGMF (proposed)':   'ELGMF',
    }

    # Best_Single deja dans fold_metrics

    dims    = ['Macro F1', 'Balanced\nAccuracy', '1 - ECE', '1 - AURC', 'Coverage']
    n_dims  = len(dims)
    angles  = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8),
                           subplot_kw=dict(polar=True))
    colors = ['#9E9E9E', '#FF9800', '#2196F3', '#9C27B0', '#4CAF50']

    for (label, key), color in zip(methods_to_plot.items(), colors):
        if key is None or key not in fold_metrics:
            continue
        vals_list = fold_metrics[key]
        def mv(metric, transform=lambda x: x):
            v = [transform(d.get(metric, np.nan)) for d in vals_list]
            v = [x for x in v if not np.isnan(x)]
            return np.mean(v) if v else 0

        scores = [
            mv('Macro_F1'),
            mv('Balanced_Accuracy'),
            mv('ECE',  lambda x: 1 - x),
            mv('AURC', lambda x: max(0, 1 - x)),
            mv('Coverage'),
        ]
        scores += scores[:1]
        lw = 3 if key == 'ELGMF' else 1.5
        ls = '-'  if key == 'ELGMF' else '--'
        ax.plot(angles, scores, color=color, linewidth=lw, linestyle=ls,
                label=label)
        ax.fill(angles, scores, color=color,
                alpha=0.15 if key == 'ELGMF' else 0.05)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dims, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0'], fontsize=7)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.set_title('Multi-dimensional Comparison\nELGMF vs Baselines',
                 fontweight='bold', fontsize=12, pad=20)

    path = os.path.join(save_dir, "fig_radar_comparison.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure] Radar comparison saved: {path}")
    return path


# -- Figure Analyse A : R_i par statut de decision ----------------------------

def plot_ri_analysis(ri_ok, ri_err, ri_rej, save_dir=FIG_DIR):
    """
    Supplementary figure: distribution of R_i (focus score of the dominant expert) by decision
    status (accepted and correct, accepted and wrong, rejected).
    """
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    groups  = {'Accepted\n(correct)': ri_ok,
               'Accepted\n(incorrect)': ri_err,
               'Rejected': ri_rej}
    colors  = ['#2E86AB', '#E84855', '#F4A261']
    labels  = list(groups.keys())
    data    = list(groups.values())
    means   = [np.mean(d) if d else float('nan') for d in data]

    # Panneau gauche : violinplot + stripplot
    ax = axes[0]
    parts = ax.violinplot(data, showmedians=True, showmeans=False)
    for i, (pc, col) in enumerate(zip(parts['bodies'], colors)):
        pc.set_facecolor(col); pc.set_alpha(0.6)
    for median_line in [parts['cmedians'], parts['cbars'],
                        parts['cmins'], parts['cmaxes']]:
        median_line.set_edgecolor('#333333')
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("R_i(x) of dominant expert", fontsize=12)
    ax.set_title("Focus Score Distribution by Decision Status",
                 fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    for i, (mean, col) in enumerate(zip(means, colors)):
        if not np.isnan(mean):
            ax.scatter(i+1, mean, color=col, zorder=5, s=100,
                       edgecolor='black', linewidth=1.5,
                       label=f"Mean={mean:.3f}")
    ax.legend(fontsize=9, loc='upper left')

    # Panneau droit : barplot des moyennes avec erreur
    ax2 = axes[1]
    stds = [np.std(d) if d else 0 for d in data]
    x = np.arange(len(labels))
    bars = ax2.bar(x, means, yerr=stds, color=colors, alpha=0.85,
                   capsize=6, error_kw={'elinewidth':1.5, 'ecolor':'#333'},
                   edgecolor='white', linewidth=0.5)
    for bar, m in zip(bars, means):
        if not np.isnan(m):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     m + max(stds)*0.05,
                     f'{m:.3f}', ha='center', fontsize=11, fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=11)
    ax2.set_ylabel("Mean R_i(x)", fontsize=12)
    ax2.set_title("Mean Focus Score (dominant expert)\nby Decision Outcome",
                  fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.suptitle(
        "Figure: Grad-CAM Focus Score and Decision Outcome\n"
        "Higher R_i on rejected cases supports the diversity-regularizer role of R_i(x)",
        fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig_ri_analysis.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure R_i] Saved: {path}")
    return path


# -- Table : comparaison a couverture fixee (pour le papier) ------------------

def plot_matched_coverage_comparison(df_analyse_b, save_dir=FIG_DIR):
    """
    Supplementary figure: bar plot of the selective risk of each method at the same coverage.
    """
    os.makedirs(save_dir, exist_ok=True)
    if df_analyse_b is None or len(df_analyse_b) == 0:
        return None

    # Extraire les risques en float
    methods, risks = [], []
    for _, row in df_analyse_b.iterrows():
        try:
            risk_val = float(str(row['Selective_Risk']).replace('%', ''))
            methods.append(str(row['Method']))
            risks.append(risk_val)
        except Exception:
            continue

    if not risks:
        return None

    order = np.argsort(risks)[::-1]
    methods_sorted = [methods[i] for i in order]
    risks_sorted   = [risks[i]   for i in order]

    colors = ['#2E86AB' if m == 'ELGMF' else '#9E9E9E' for m in methods_sorted]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(methods_sorted, risks_sorted, color=colors, edgecolor='white')
    for bar, val in zip(bars, risks_sorted):
        ax.text(bar.get_width() + 0.02,
                bar.get_y() + bar.get_height()/2,
                f'{val:.2f}%', va='center', fontsize=10, fontweight='bold')
    cov_txt = ""
    try:
        _cov = float(df_analyse_b.loc[df_analyse_b['Method'] == 'ELGMF', 'Coverage_fixed'].iloc[0])
        cov_txt = f" {_cov * 100:.1f}%"
    except Exception:
        pass
    ax.set_xlabel(f"Selective Risk at the Coverage of ELGMF{cov_txt} (%)", fontsize=12)
    ax.set_title(f"Selective Risk Comparison at Matched Coverage{cov_txt}\n"
                 "Direct comparison on the same operating point",
                 fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#2E86AB', label='ELGMF (proposed)'),
                        Patch(facecolor='#9E9E9E', label='Baselines')],
              fontsize=10, loc='lower right')
    plt.tight_layout()
    path = os.path.join(save_dir, "fig_matched_coverage.png")
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [Figure matched coverage] Saved: {path}")
    return path
