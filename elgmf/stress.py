"""
ELGMF - analysis of the stress test (scripts/analyze_corruption_stress.py).

The inputs are (1) the outputs of the five experts on degraded test images, written by scripts/run_corruption_stress.py,
and (2) the clean arrays of results/predictions/fold<k>.npz. No image is read and no classifier is retrained.

Every method of the comparison is built the way a deployed system would have it: alpha, beta, theta, r0, the temperatures,
the weights of the static fusion, the stacking meta-classifier and the best single expert are all fixed with the CLEAN
Val-Tune images of the fold, then applied unchanged to the degraded test images of that fold.

Notation as in elgmf/analysis.py: M experts, N images, C classes, P (M, N, C) calibrated probabilities of the experts,
S (M, N) their confidences, R (M, N) the focus scores (the Grad-CAM focus of the CNN experts, the constant r0 of the two
handcrafted experts).

Methods
    ELGMF                the gate of the paper (focus scores of the degraded image when they were computed, otherwise
                         the mean clean focus score of each expert, see `focus_observed`)
    ELGMF+T              ELGMF followed by one temperature fitted on the clean Val-Tune images
    ELGMF (focus fixed)  the gate with the focus score of each CNN expert replaced by its clean Val-Tune mean
    B1 uniform           uniform soft voting          B1+T     uniform soft voting followed by one temperature
    B2 static            weights proportional to the Val-Tune macro-F1 of each expert
    B3 confidence only   alpha of ELGMF, beta = 0     B4 focus only   beta of ELGMF, alpha = 0 (needs the focus scores)
    B6 stacking          logistic regression on the 5 x 4 probabilities, fitted on the clean Val-Tune images
    Best single          the expert chosen on the clean Val-Tune images
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from elgmf import analysis as A
from elgmf.config import CLASS_NAMES, SEED
from elgmf.evalutils import apply_temperature, fit_temperature
from elgmf.fusion import stacking_fusion
from elgmf.metrics import compute_aurc

NC = len(CLASS_NAMES)
TARGET_COVERAGE = 0.88
METHOD_ORDER = ["ELGMF", "ELGMF+T", "ELGMF (focus fixed)", "B1 uniform", "B1+T", "B2 static", "B3 confidence only",
                "B4 focus only", "B6 stacking", "Best single"]


# -- what a deployed system has after the clean Val-Tune images -----------------------------------------------

class Kit:
    """Parameters of every method, fixed on the clean Val-Tune images of one fold (F is an analysis.Fold)."""

    def __init__(self, F):
        self.F = F
        self.T_u = fit_temperature(F.Pc_v.mean(0), F.y_v)
        self.T_el = fit_temperature(F.P_el_v, F.y_v)
        _, self.meta = stacking_fusion(list(F.Pc_v), F.y_v, list(F.Pc_v), F.y_v, list(F.Pc_v), clf_type="lr")
        f1 = np.array([f1_score(F.y_v, F.Pc_v[i].argmax(1), average="macro") for i in range(F.M)])
        self.static_w = f1 / f1.sum()
        self.ib = F.names.index(str(F.z["best_single_name"]))
        self.R_fixed = F.R_v.mean(1)                                    # (M,): clean focus score of each expert

    def focus_matrix(self, focus, n):
        """(M, n) focus matrix of a degraded set: r0 for the handcrafted experts, the Grad-CAM focus of the CNN experts
        (focus: (n_cnn, n) in the order of cnn_expert_names, or None -> the clean mean of each expert)."""
        F = self.F
        R = np.repeat(self.R_fixed[:, None], n, axis=1)
        if focus is not None:
            for j, name in enumerate(F.cnn):
                R[F.names.index(name)] = focus[j]
        return R

    def methods(self, Pc, R=None):
        """Probabilities of every method for expert outputs Pc (M, N, C) and focus matrix R (M, N) or None.
        Returns (dict, ELGMF weights (N, M))."""
        F = self.F
        S = Pc.max(2)
        R_fix = np.repeat(self.R_fixed[:, None], S.shape[1], axis=1)
        R_use = R_fix if R is None else R
        W = A.gate_weights(S, R_use, F.alpha, F.beta)
        P_el = A.mix(Pc, W)
        Pu = Pc.mean(0)
        out = {
            "ELGMF": P_el,
            "ELGMF+T": apply_temperature(P_el, self.T_el),
            "ELGMF (focus fixed)": A.mix(Pc, A.gate_weights(S, R_fix, F.alpha, F.beta)),
            "B1 uniform": Pu,
            "B1+T": apply_temperature(Pu, self.T_u),
            "B2 static": np.einsum("m,mnc->nc", self.static_w, Pc),
            "B3 confidence only": A.mix(Pc, A.gate_weights(S, R_use, F.alpha, 0.0)),
        }
        if R is not None:
            out["B4 focus only"] = A.mix(Pc, A.gate_weights(S, R, 0.0, F.beta))
        out["B6 stacking"] = self.meta.predict_proba(np.hstack(list(Pc)))
        out["Best single"] = Pc[self.ib]
        return out, W

    def deployed_thresholds(self, cv=5):
        """Confidence threshold of every method, fixed on the clean Val-Tune images. ELGMF keeps its theta of the paper; the
        other methods get the threshold that accepts the same share of the Val-Tune images as ELGMF does at its theta. The
        stacking meta-classifier is fitted on Val-Tune, so its confidences there come from a cross-validation."""
        F = self.F
        mv, _ = self.methods(F.Pc_v, F.R_v)
        skf = StratifiedKFold(cv, shuffle=True, random_state=SEED)
        mv["B6 stacking"] = cross_val_predict(clone(self.meta), np.hstack(list(F.Pc_v)), F.y_v, cv=skf, method="predict_proba")
        target = float((mv["ELGMF"].max(1) >= F.theta).mean())
        th = {}
        for m, P in mv.items():
            c = np.sort(P.max(1))[::-1]
            th[m] = float(c[max(1, int(np.ceil(target * len(c)))) - 1])
        th["ELGMF"] = float(F.theta)
        return th, target


# -- metrics -------------------------------------------------------------------------------------------------------

def per_fold_metrics(P_list, y_list):
    """Macro-F1, accuracy, ECE, Brier and AURC of every fold (fractions), as arrays over the folds."""
    rows = [A.metric_row(P, y) for P, y in zip(P_list, y_list)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def pooled_selective(P, y, target=TARGET_COVERAGE):
    """Table 12 of the paper: the pooled test images are accepted by decreasing confidence at the same coverage for every
    method (analysis.pooled_target_coverage) plus the clinical cost of the accepted errors."""
    r = A.pooled_target_coverage(P, y, target)
    pred = P.argmax(1)
    acc = P.max(1) >= r["theta"]
    r["cost_acc"] = float(A.COST[y[acc], pred[acc]].sum())
    return r


def deployed_rule(P, y, theta):
    """Accept the images with a confidence of at least theta. Returns coverage, accepted errors, selective risk,
    accepted tumour -> no tumour errors and accepted images."""
    conf, pred = P.max(1), P.argmax(1)
    acc = conf >= theta
    err = pred != y
    notumor = CLASS_NAMES.index("notumor")
    t2n = int(np.sum(acc & (y != notumor) & (pred == notumor)))
    n_acc = int(acc.sum())
    return dict(coverage=float(acc.mean()), n_accepted=n_acc, n_acc_err=int(err[acc].sum()),
                risk=float(err[acc].mean()) if n_acc else float("nan"), t2n_acc=t2n)


def aurc_of_scores(pred, y, score):
    """AURC of the predictions `pred` ranked by an arbitrary score (same handling of ties as metrics.compute_aurc)."""
    wrong = (np.asarray(pred) != np.asarray(y)).astype(int)
    return compute_aurc(wrong, np.stack([np.asarray(score, float), np.zeros(len(wrong))], 1))[0]


def risk_at_score(pred, y, score, target=TARGET_COVERAGE):
    n_acc = max(1, int(target * len(y)))
    th = np.sort(score)[::-1][n_acc - 1]
    acc = score >= th
    return float((pred[acc] != y[acc]).mean()), int((pred[acc] != y[acc]).sum())


def gate_alignment(Pc, W, y):
    """Mean over the images of  sum_i w_i c_i - (1 / M) sum_i c_i , where c_i = 1 when expert i is right: how much more
    weight the gate gives to the experts that are right than equal weights would (0 for uniform voting)."""
    c = (Pc.argmax(2) == y[None, :]).astype(float)
    return float(np.mean(np.einsum("nm,mn->n", W, c) - c.mean(0)))


# -- paired bootstrap over the pooled test images ------------------------------------------------------------------------

def bootstrap_indices(n, n_boot, seed):
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n), dtype=np.int32)


def _macro_f1_batch(y_b, pred_b):
    B = y_b.shape[0]
    flat = (np.arange(B)[:, None] * (NC * NC) + y_b * NC + pred_b).ravel()
    cm = np.bincount(flat, minlength=B * NC * NC).reshape(B, NC, NC).astype(np.float64)
    tp = np.einsum("bii->bi", cm)
    fn, fp = cm.sum(2) - tp, cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1.0), 0.0).mean(1)


def _ece_batch(conf_b, correct_b):
    B, N = conf_b.shape
    bins = np.minimum((conf_b * 10).astype(np.int64), 9)
    flat = (np.arange(B)[:, None] * 10 + bins).ravel()
    s_c = np.bincount(flat, weights=correct_b.ravel().astype(np.float64), minlength=B * 10).reshape(B, 10)
    s_p = np.bincount(flat, weights=conf_b.ravel().astype(np.float64), minlength=B * 10).reshape(B, 10)
    return np.abs(s_c - s_p).sum(1) / N


def _risk_batch(conf_b, err_b, target):
    B, N = conf_b.shape
    n_acc = max(1, int(target * N))
    thr = np.partition(conf_b, N - n_acc, axis=1)[:, N - n_acc]
    acc = conf_b >= thr[:, None]
    return (acc & err_b).sum(1) / np.maximum(acc.sum(1), 1)


def bootstrap_stats(P, y, boot_idx, target=TARGET_COVERAGE, chunk=250):
    """Macro-F1, ECE and selective risk at `target` coverage of P (N, C) on every resample (rows of boot_idx)."""
    pred, conf = P.argmax(1), P.max(1).astype(np.float64)
    correct = pred == y
    out = {"F1": [], "ECE": [], "risk": []}
    for s in range(0, boot_idx.shape[0], chunk):
        ib = boot_idx[s:s + chunk]
        out["F1"].append(_macro_f1_batch(y[ib], pred[ib]))
        out["ECE"].append(_ece_batch(conf[ib], correct[ib]))
        out["risk"].append(_risk_batch(conf[ib], ~correct[ib], target))
    return {k: np.concatenate(v) for k, v in out.items()}


def ci(d, level=95.0):
    lo, hi = np.percentile(d, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def verdict(lo, hi, higher_is_better):
    """+1 when the interval excludes 0 in favour of the first method, -1 against it, 0 otherwise."""
    if lo > 0:
        return 1 if higher_is_better else -1
    if hi < 0:
        return -1 if higher_is_better else 1
    return 0


# -- decision rule fixed before the results were seen ----------------------------------------------------------------

def decision_rule(rows, min_win_share=1 / 3, max_loss_share=0.10, min_families=3):
    """rows: one dict per condition with keys family, dF1_verdict, dRisk_verdict (ELGMF against B1 uniform; +1 better,
    -1 worse, 0 no difference). A condition is a win when ELGMF is better on macro-F1 or on the selective risk at 88 %
    coverage and worse on neither, a loss in the reverse case, mixed when it is better on one and worse on the other.
    Route A (ELGMF as a mechanism, the gate adds something under shift) needs wins in at least a third of the conditions,
    in at least three families, and losses in at most 10 % of the conditions; otherwise route B (simple fusion suffices)."""
    n = len(rows)
    wins = [r for r in rows if max(r["dF1_verdict"], r["dRisk_verdict"]) > 0 and min(r["dF1_verdict"], r["dRisk_verdict"]) >= 0]
    losses = [r for r in rows if min(r["dF1_verdict"], r["dRisk_verdict"]) < 0 and max(r["dF1_verdict"], r["dRisk_verdict"]) <= 0]
    mixed = [r for r in rows if max(r["dF1_verdict"], r["dRisk_verdict"]) > 0 and min(r["dF1_verdict"], r["dRisk_verdict"]) < 0]
    need = int(np.ceil(min_win_share * n))
    max_loss = int(round(max_loss_share * n))
    fams = sorted({r["family"] for r in wins})
    route_a = len(wins) >= need and len(fams) >= min_families and len(losses) <= max_loss
    return dict(n_conditions=n, wins=len(wins), losses=len(losses), mixed=len(mixed), ties=n - len(wins) - len(losses) - len(mixed),
                need_wins=need, max_losses=max_loss, families_with_a_win=fams, min_families=min_families,
                route="A" if route_a else "B")
