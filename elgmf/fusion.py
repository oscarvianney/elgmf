"""
ELGMF - Module 6 : Fusion adaptative et baselines
"""

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from elgmf.config import *


# -- Fusion ELGMF --------------------------------------------------------------

class ELGMFFusion:
    """
    Fusion adaptative ELGMF.
    P(c|x) = sum_i w_i(x) * P_i(c|x)
    w_i(x) = softmax(alpha * S_i(x) + beta * R_i(x))
    """

    def __init__(self, alpha=1.0, beta=1.0, r0=1.0,
                 expert_names=None, cnn_expert_names=None):
        self.alpha        = alpha
        self.beta         = beta
        self.r0           = r0
        self.expert_names = expert_names or []
        self.cnn_names    = cnn_expert_names or []

    def compute_weights(self, probs_list, focus_scores_dict=None):
        """
        Calcule les poids adaptatifs pour chaque image.
        probs_list      : liste de (n_samples, n_classes) par expert
        focus_scores_dict : dict {expert_name: array(n_samples)}
        Retourne : weights (n_samples, n_experts)
        """
        n_samples = probs_list[0].shape[0]
        n_experts = len(probs_list)
        g = np.zeros((n_samples, n_experts), dtype=np.float32)

        for i, (name, probs) in enumerate(
                zip(self.expert_names, probs_list)):
            # Confidence score
            S_i = probs.max(axis=1)                          # (n_samples,)

            # Focus score
            if name in self.cnn_names and focus_scores_dict is not None:
                R_i = focus_scores_dict.get(name,
                      np.full(n_samples, self.r0))
            else:
                R_i = np.full(n_samples, self.r0, dtype=np.float32)

            g[:, i] = self.alpha * S_i + self.beta * R_i

        # Softmax sur les experts
        weights = softmax(g, axis=1)                         # (n_samples, M)
        return weights

    def predict_proba(self, probs_list, focus_scores_dict=None):
        """
        Calcule la distribution finale fusionnee.
        Retourne P (n_samples, n_classes) et weights (n_samples, n_experts).
        """
        weights = self.compute_weights(probs_list, focus_scores_dict)
        # Mixture : sum_i w_i * P_i
        P = np.zeros_like(probs_list[0])
        for i, probs in enumerate(probs_list):
            P += weights[:, i:i+1] * probs
        # Normaliser
        P = P / P.sum(axis=1, keepdims=True)
        return P, weights

    def tune(self, probs_list_tune, labels_tune, focus_scores_tune,
             alpha_values=ALPHA_VALUES, beta_values=BETA_VALUES,
             cost_mat=None):
        """
        Selectionne alpha et beta optimaux sur val_tune.

        Critere de selection (par ordre de priorite) :
          1. Si cost_mat fournie : minimise le risque clinique attendu moyen
             L_risk = mean_x [ sum_c C(y_x, c) * P(c|x) ]
             C'est coherent avec l'objectif du papier.
          2. Sinon : maximise la balanced accuracy (fallback).

        Note : les deux criteres sont coherents - minimiser L_risk avec la
        matrice de cout fournie est strictement plus informatif que maximiser
        la balanced accuracy, qui correspond a une matrice de cout 0/1 uniforme.
        """
        # Choisir la direction d'optimisation selon le critere
        use_risk = cost_mat is not None
        best_score = np.inf if use_risk else -np.inf
        best_alpha = self.alpha
        best_beta  = self.beta

        for a in alpha_values:
            for b in beta_values:
                self.alpha = a
                self.beta  = b
                P, _ = self.predict_proba(probs_list_tune, focus_scores_tune)

                if use_risk:
                    # Risque clinique attendu : L = sum_c C(y, c) * P(c|x)
                    # cost_mat[y, c] = cout de predire c quand vrai label = y
                    n = len(labels_tune)
                    risk = float(np.mean([
                        sum(cost_mat[labels_tune[i], c] * P[i, c]
                            for c in range(P.shape[1]))
                        for i in range(n)
                    ]))
                    score = risk
                    better = score < best_score
                else:
                    score = balanced_accuracy_score(
                        labels_tune, P.argmax(axis=1))
                    better = score > best_score

                if better:
                    best_score = score
                    best_alpha = a
                    best_beta  = b

        self.alpha = best_alpha
        self.beta  = best_beta
        criterion  = f"L_risk={best_score:.4f}" if use_risk                      else f"bal_acc={best_score:.4f}"
        print(f"  ELGMF tuned: alpha={best_alpha}, beta={best_beta}, "
              f"{criterion}")
        return best_alpha, best_beta


# -- Seuil de rejet -------------------------------------------------------------

class RejectOption:
    """Mecanisme de rejet par seuil de confiance."""

    def __init__(self, theta=0.5, cost_matrix=None, class_names=CLASS_NAMES,
                 min_coverage=MIN_COVERAGE):
        self.theta         = theta
        self.cost_matrix   = cost_matrix
        self.class_names   = class_names
        self.min_coverage  = min_coverage

    def decide(self, P):
        """
        P : (n_samples, n_classes)
        Retourne : (decisions, rejected_mask, confidence)
        decisions : array int, -1 si rejete
        """
        confidence    = P.max(axis=1)
        rejected_mask = confidence < self.theta
        decisions     = P.argmax(axis=1).copy()
        decisions[rejected_mask] = -1
        return decisions, rejected_mask, confidence

    def compute_expected_risk(self, P, cost_mat):
        """
        Calcule le risque clinique attendu pour la meilleure decision.
        cost_mat : (C, C) numpy array
        """
        # Pour chaque classe candidate, risque = sum_c C(c, y_hat) * P(c|x)
        risks = P @ cost_mat.T   # (n_samples, n_classes)
        min_risk = risks.min(axis=1)  # risque optimal par image
        return min_risk

    def tune_theta(self, P_tune, y_tune, cost_mat=None,
                   theta_values=THETA_VALUES):
        """
        Selectionne theta minimisant le risque selectif sous contrainte
        de couverture minimale.
        """
        best_theta = self.theta
        best_metric = np.inf

        for theta in theta_values:
            self.theta = theta
            decisions, rejected, conf = self.decide(P_tune)
            coverage = 1.0 - rejected.mean()

            if coverage < self.min_coverage:
                continue

            accepted_mask = ~rejected
            if accepted_mask.sum() == 0:
                continue

            # Risque selectif (erreur sur acceptes)
            sel_risk = (decisions[accepted_mask] != y_tune[accepted_mask]).mean()

            # Optionnellement : risque clinique moyen
            if cost_mat is not None:
                risk_scores = self.compute_expected_risk(
                    P_tune[accepted_mask], cost_mat)
                metric = risk_scores.mean()
            else:
                metric = sel_risk

            if metric < best_metric:
                best_metric = metric
                best_theta  = theta

        self.theta = best_theta
        print(f"  Reject threshold tuned: theta={best_theta:.2f}")
        return best_theta


# -- Baselines -----------------------------------------------------------------

def uniform_soft_voting(probs_list):
    """B1 : moyenne uniforme."""
    P = np.mean(np.stack(probs_list, axis=0), axis=0)
    return P / P.sum(axis=1, keepdims=True)


def static_weighted_fusion(probs_list, weights):
    """B2 : ponderation statique (basee sur validation F1)."""
    w = np.array(weights) / np.sum(weights)
    P = sum(wi * pi for wi, pi in zip(w, probs_list))
    return P / P.sum(axis=1, keepdims=True)


def confidence_only_fusion(probs_list, alpha=1.0, r0=1.0,
                            expert_names=None, cnn_names=None):
    """B3 : gating uniquement par confiance (beta=0)."""
    fusion = ELGMFFusion(alpha=alpha, beta=0.0, r0=r0,
                         expert_names=expert_names,
                         cnn_expert_names=cnn_names)
    P, w = fusion.predict_proba(probs_list, None)
    return P


def focus_only_fusion(probs_list, focus_dict, beta=1.0, r0=1.0,
                      expert_names=None, cnn_names=None):
    """B4 : gating uniquement par focus (alpha=0)."""
    fusion = ELGMFFusion(alpha=0.0, beta=beta, r0=r0,
                         expert_names=expert_names,
                         cnn_expert_names=cnn_names)
    P, w = fusion.predict_proba(probs_list, focus_dict)
    return P


def stacking_fusion(probs_list_train, y_train,
                    probs_list_val,   y_val,
                    probs_list_test,
                    clf_type='lr'):
    """
    B6 : stacking meta-classifier.
    Entraine sur val_tune (probs_list_train), evalue sur test.
    """
    X_train = np.hstack(probs_list_train)
    X_val   = np.hstack(probs_list_val)
    X_test  = np.hstack(probs_list_test)

    if clf_type == 'lr':
        meta = Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    LogisticRegression(max_iter=500, C=1.0,
                                          class_weight='balanced',
                                          random_state=SEED))
        ])
    else:
        meta = Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    MLPClassifier(hidden_layer_sizes=(64, 32),
                                     max_iter=200, random_state=SEED))
        ])

    meta.fit(X_train, y_train)
    probs_test = meta.predict_proba(X_test).astype(np.float32)
    return probs_test, meta



def hard_voting(probs_list):
    """
    Hard voting (majority vote) : chaque expert vote pour sa classe la plus
    probable, la classe majoritaire est retenue.
    En cas d'egalite, la probabilite cumulee brise l'egalite.
    """
    # Votes de chaque expert : (n_samples,)
    votes = np.stack([p.argmax(axis=1) for p in probs_list], axis=1)
    n_samples = votes.shape[0]
    n_classes = probs_list[0].shape[1]
    # Compter les votes par classe
    vote_counts = np.zeros((n_samples, n_classes), dtype=np.float32)
    for i in range(len(probs_list)):
        for s in range(n_samples):
            vote_counts[s, votes[s, i]] += 1
    # Tie-breaking : ajouter une petite fraction des probs cumulees
    tie_break = np.mean(np.stack(probs_list, axis=0), axis=0) * 0.01
    final_scores = vote_counts + tie_break
    # Retourner des pseudo-probabilites normalisees
    P = final_scores / final_scores.sum(axis=1, keepdims=True)
    return P.astype(np.float32)


def best_single_expert(probs_dict, val_metrics_dict, metric='Macro_F1'):
    """
    Selectionne le meilleur expert individuel selon une metrique de validation.
    probs_dict       : {expert_name: probs_test (n_samples, n_classes)}
    val_metrics_dict : {expert_name: metric_value_on_val_tune}
    Retourne les probs du meilleur expert et son nom.
    """
    best_name  = max(val_metrics_dict, key=lambda k: val_metrics_dict[k])
    best_probs = probs_dict[best_name]
    return best_probs, best_name


# -- Cost matrix helpers --------------------------------------------------------

def build_cost_matrix(cost_dict=COST_MATRIX, class_names=CLASS_NAMES):
    """Construit la matrice de cout numpy depuis la config."""
    n = len(class_names)
    mat = np.zeros((n, n), dtype=np.float32)
    for i, cn in enumerate(class_names):
        if cn in cost_dict:
            for j, val in enumerate(cost_dict[cn]):
                mat[i, j] = val
    return mat


def expected_risk_loss(P, y_true, cost_mat):
    """
    Calcule la loss de risque clinique attendu.
    L_risk = sum_c C(y, c) * P(c|x)
    """
    n = len(y_true)
    risks = np.array([
        sum(cost_mat[y_true[i], c] * P[i, c]
            for c in range(P.shape[1]))
        for i in range(n)
    ])
    return risks.mean()
