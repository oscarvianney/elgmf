"""
ELGMF - Module 8 : Tests statistiques
"""

import numpy as np
import pandas as pd
import os
from scipy.stats import wilcoxon, friedmanchisquare
from itertools import combinations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from elgmf.config import *


# -- Wilcoxon signed-rank test -------------------------------------------------

def wilcoxon_test(scores_a, scores_b, metric_name="metric",
                  method_a="ELGMF", method_b="Baseline"):
    """
    Wilcoxon signed-rank test entre deux methodes sur K folds.
    Retourne dict avec stat, p-value, effect size (rank-biserial correlation).
    """
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)
    diff     = scores_a - scores_b

    if len(diff) < 3 or np.all(diff == 0):
        return {
            'Method_A': method_a, 'Method_B': method_b,
            'Metric': metric_name, 'W_stat': np.nan,
            'P_value': np.nan, 'Significant': False,
            'Effect_Size': np.nan, 'Direction': 'N/A'
        }

    try:
        if len(diff[diff != 0]) < 3:
            from scipy.stats import ttest_rel
            stat, pval = ttest_rel(scores_a, scores_b)
        else:
            stat, pval = wilcoxon(scores_a, scores_b, alternative='two-sided',
                                  zero_method='wilcox')
    except Exception:
        try:
            from scipy.stats import ttest_rel
            stat, pval = ttest_rel(scores_a, scores_b)
        except Exception:
            stat, pval = np.nan, np.nan

    # Rank-biserial correlation (effect size pour Wilcoxon)
    n = len(diff)
    nonzero = diff[diff != 0]
    if len(nonzero) > 0:
        ranks = np.argsort(np.abs(nonzero)) + 1
        R_plus  = ranks[nonzero > 0].sum()
        R_minus = ranks[nonzero < 0].sum()
        r_rb    = (R_plus - R_minus) / (R_plus + R_minus + 1e-10)
    else:
        r_rb = 0.0

    return {
        'Method_A':   method_a,
        'Method_B':   method_b,
        'Metric':     metric_name,
        'W_stat':     round(stat, 3) if not np.isnan(stat) else np.nan,
        'P_value':    round(pval, 4) if not np.isnan(pval) else np.nan,
        'P_corrected': np.nan,  # rempli apres Holm
        'Significant': (pval < ALPHA_STAT) if not np.isnan(pval) else False,
        'Effect_Size': round(r_rb, 4),
        'Direction':  'A > B' if np.mean(scores_a) > np.mean(scores_b) else 'A < B',
    }



def ttest_paired(scores_a, scores_b, metric_name="metric",
                 method_a="ELGMF", method_b="Baseline"):
    """
    Paired t-test entre deux methodes sur K folds.
    Complement au Wilcoxon : plus puissant si normalite approximative,
    mais suppose la normalite des differences.
    Retourne dict avec t-stat, p-value, Cohen d (effect size).
    """
    from scipy.stats import ttest_rel
    scores_a = np.array(scores_a, dtype=float)
    scores_b = np.array(scores_b, dtype=float)
    diff     = scores_a - scores_b

    if len(diff) < 3 or np.all(diff == 0):
        return {
            'Method_A': method_a, 'Method_B': method_b,
            'Metric': metric_name,
            'T_stat': np.nan, 'T_Pvalue': np.nan,
            'T_Significant': False, 'Cohens_d': np.nan,
            'T_Direction': 'N/A'
        }

    try:
        t_stat, pval = ttest_rel(scores_a, scores_b)
    except Exception:
        t_stat, pval = np.nan, np.nan

    # Cohen d pour t-test apparie = mean(diff) / std(diff)
    std_diff = np.std(diff, ddof=1)
    cohens_d = float(np.mean(diff) / std_diff) if std_diff > 1e-10 else 0.0

    return {
        'Method_A':    method_a,
        'Method_B':    method_b,
        'Metric':      metric_name,
        'T_stat':      round(t_stat, 4) if not np.isnan(t_stat) else np.nan,
        'T_Pvalue':    round(pval,   4) if not np.isnan(pval)   else np.nan,
        'T_Significant': (pval < ALPHA_STAT) if not np.isnan(pval) else False,
        'Cohens_d':    round(cohens_d, 4),
        'T_Direction': 'A > B' if np.mean(scores_a) > np.mean(scores_b) else 'A < B',
    }


def holm_correction(p_values):
    """Correction de Holm-Bonferroni pour tests multiples."""
    n     = len(p_values)
    order = np.argsort(p_values)
    corrected = np.zeros(n)
    for rank, idx in enumerate(order):
        corrected[idx] = min(p_values[idx] * (n - rank), 1.0)
    # Correction montonique
    for i in range(1, n):
        corrected[order[i]] = max(corrected[order[i]],
                                  corrected[order[i-1]])
    return corrected


def run_statistical_tests(fold_metrics, metric_keys=None):
    """
    Execute les tests statistiques : ELGMF vs chaque baseline.
    Combine Wilcoxon signed-rank (non-parametrique, robuste) et
    paired t-test (parametrique, plus puissant si normalite satisfaite).
    Les deux sont reportes; la correction de Holm est appliquee
    separement sur les p-values de chaque test.
    Retourne DataFrame Table 7 avec les deux tests cote a cote.
    """
    if metric_keys is None:
        metric_keys = ['Macro_F1', 'Balanced_Accuracy', 'ECE', 'AURC']

    elgmf_key = 'ELGMF'
    if elgmf_key not in fold_metrics:
        print("  [WARN] ELGMF metrics not found for statistical tests")
        return pd.DataFrame()

    results = []
    for method in fold_metrics:
        if method == elgmf_key:
            continue
        for metric in metric_keys:
            scores_elgmf = [m.get(metric, np.nan)
                            for m in fold_metrics[elgmf_key]]
            scores_base  = [m.get(metric, np.nan)
                            for m in fold_metrics[method]]

            # Filtrer NaN
            valid = [(a, b) for a, b in zip(scores_elgmf, scores_base)
                     if not (np.isnan(a) or np.isnan(b))]
            if len(valid) < 3:
                continue
            sa, sb = zip(*valid)

            # Wilcoxon (non-parametrique)
            row_w = wilcoxon_test(list(sa), list(sb), metric,
                                  method_a=elgmf_key, method_b=method)

            # Paired t-test (parametrique)
            row_t = ttest_paired(list(sa), list(sb), metric,
                                 method_a=elgmf_key, method_b=method)

            # Fusionner les deux resultats en une seule ligne
            row = {
                'Method_A':      row_w['Method_A'],
                'Method_B':      row_w['Method_B'],
                'Metric':        row_w['Metric'],
                # Wilcoxon
                'W_stat':        row_w['W_stat'],
                'W_Pvalue':      row_w['P_value'],
                'W_EffectSize':  row_w['Effect_Size'],
                'W_Direction':   row_w['Direction'],
                # t-test
                'T_stat':        row_t['T_stat'],
                'T_Pvalue':      row_t['T_Pvalue'],
                'Cohens_d':      row_t['Cohens_d'],
                'T_Direction':   row_t['T_Direction'],
            }
            results.append(row)

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Correction de Holm separee pour chaque test
    w_pvals = df['W_Pvalue'].fillna(1.0).values
    t_pvals = df['T_Pvalue'].fillna(1.0).values

    w_corr = holm_correction(w_pvals)
    t_corr = holm_correction(t_pvals)

    df['W_Pcorrected']   = np.round(w_corr, 4)
    df['T_Pcorrected']   = np.round(t_corr, 4)
    df['W_Sig_corrected'] = df['W_Pcorrected'] < ALPHA_STAT
    df['T_Sig_corrected'] = df['T_Pcorrected'] < ALPHA_STAT

    # Consensus : significatif si les deux tests le confirment
    df['Both_Significant'] = df['W_Sig_corrected'] & df['T_Sig_corrected']

    return df


# -- Friedman test -------------------------------------------------------------

def run_friedman_test(fold_metrics, metric='Macro_F1'):
    """
    Friedman test sur toutes les methodes pour une metrique donnee.
    """
    methods = list(fold_metrics.keys())
    data    = []
    for method in methods:
        scores = [m.get(metric, np.nan) for m in fold_metrics[method]]
        data.append(scores)

    # Filtrer lignes avec NaN
    data_arr = np.array(data)  # (n_methods, n_folds)
    valid_folds = ~np.any(np.isnan(data_arr), axis=0)
    data_clean  = data_arr[:, valid_folds]

    if data_clean.shape[1] < 3:
        return {'statistic': np.nan, 'p_value': np.nan}

    try:
        stat, pval = friedmanchisquare(*[data_clean[i] for i in
                                         range(data_clean.shape[0])])
        return {'statistic': round(stat, 4), 'p_value': round(pval, 4),
                'significant': pval < ALPHA_STAT}
    except Exception as e:
        return {'statistic': np.nan, 'p_value': np.nan, 'error': str(e)}


# -- Figure statistiques -------------------------------------------------------

def plot_statistical_summary(df_stats, save_dir=FIG_DIR):
    """
    Visualisation des resultats des deux tests statistiques.
    Pour chaque metrique : effect size Wilcoxon (rank-biserial)
    et Cohen d (t-test) cote a cote.
    """
    if df_stats is None or len(df_stats) == 0:
        return

    os.makedirs(save_dir, exist_ok=True)
    metrics = df_stats['Metric'].unique()

    # Detecter les colonnes disponibles (nouvelle vs ancienne structure)
    has_both = 'W_EffectSize' in df_stats.columns and 'Cohens_d' in df_stats.columns
    effect_col = 'W_EffectSize' if has_both else 'Effect_Size'
    sig_col    = 'W_Sig_corrected' if has_both else 'Sig_corrected'

    n_cols = len(metrics)
    n_rows = 2 if has_both else 1
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5*n_cols, 5*n_rows))
    if n_cols == 1 and n_rows == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes[np.newaxis, :]
    elif n_cols == 1:
        axes = axes[:, np.newaxis]

    for col, metric in enumerate(metrics):
        sub = df_stats[df_stats['Metric'] == metric].copy()

        # Ligne 0 : Wilcoxon effect size
        ax = axes[0, col]
        colors = ['tomato' if sig else 'steelblue'
                  for sig in sub[sig_col]]
        y_pos = np.arange(len(sub))
        ax.barh(y_pos, sub[effect_col], color=colors, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub['Method_B'], fontsize=7)
        ax.axvline(0, color='k', lw=0.8)
        ax.set_title(f"{metric} - Wilcoxon\nRank-biserial corr.\n"
                     f"(red = sig. Holm-corrected)",
                     fontsize=8, fontweight='bold')
        ax.set_xlabel("Effect size")
        ax.grid(True, alpha=0.3, axis='x')

        # Ligne 1 : t-test Cohen d
        if has_both:
            ax2 = axes[1, col]
            t_sig_col = 'T_Sig_corrected'
            colors2 = ['tomato' if sig else 'steelblue'
                       for sig in sub[t_sig_col]]
            ax2.barh(y_pos, sub['Cohens_d'], color=colors2, alpha=0.8)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(sub['Method_B'], fontsize=7)
            ax2.axvline(0, color='k', lw=0.8)
            ax2.set_title(f"{metric} - Paired t-test\nCohen d\n"
                          f"(red = sig. Holm-corrected)",
                          fontsize=8, fontweight='bold')
            ax2.set_xlabel("Cohen d")
            ax2.grid(True, alpha=0.3, axis='x')

    plt.suptitle("Statistical Tests: ELGMF vs Baselines\n"
                 "Wilcoxon (non-parametric) + Paired t-test (parametric)",
                 fontweight='bold', fontsize=11)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig_statistical_tests.png")
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  [Stats Figure] Saved: {path}")


# -- CI bootstrap --------------------------------------------------------------

def bootstrap_ci(scores, n_bootstrap=1000, ci=0.95, seed=SEED):
    """Calcule l'intervalle de confiance par bootstrap."""
    np.random.seed(seed)
    scores = np.array(scores)
    boot_means = [np.mean(np.random.choice(scores, len(scores), replace=True))
                  for _ in range(n_bootstrap)]
    alpha = (1 - ci) / 2
    lower = np.percentile(boot_means, 100 * alpha)
    upper = np.percentile(boot_means, 100 * (1 - alpha))
    return float(np.mean(scores)), float(lower), float(upper)


def compute_summary_with_ci(fold_metrics, metric_keys=None):
    """
    Resume mean +- std [95% CI] pour toutes les methodes et metriques.
    """
    if metric_keys is None:
        metric_keys = ['Macro_F1', 'Balanced_Accuracy', 'ECE',
                       'AURC', 'Brier', 'NLL']
    rows = []
    for method, fold_list in fold_metrics.items():
        row = {'Method': method}
        for metric in metric_keys:
            vals = [m.get(metric, np.nan) for m in fold_list]
            vals = [v for v in vals if not np.isnan(v)]
            if vals:
                mean, lo, hi = bootstrap_ci(vals)
                std = np.std(vals)
                row[f'{metric}_mean'] = round(mean, 4)
                row[f'{metric}_std']  = round(std, 4)
                row[f'{metric}_CI_lo'] = round(lo, 4)
                row[f'{metric}_CI_hi'] = round(hi, 4)
            else:
                row[f'{metric}_mean'] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)
