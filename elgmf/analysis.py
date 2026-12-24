"""
ELGMF - analyses that start from the per-image predictions of run_pipeline.py.

Everything here works on the files results/predictions/fold<k>.npz (calibrated probabilities of the
five experts on Val-Tune and on the test images, uncalibrated base classifiers, Grad-CAM focus scores,
alpha, beta, theta and r0 of the fold), so no classifier is retrained and no image is read.

Notation (M experts, N images, C classes)
    P  : (M, N, C) calibrated probabilities of each expert      y : (N,) true class
    S  : (M, N) confidence S_i(x) = max_c P_i(c | x)             R : (M, N) focus score R_i(x)
    The gate is w_i(x) = softmax_i(alpha S_i(x) + beta R_i(x)); the mixture is sum_i w_i(x) P_i(. | x).
    R_i is the Grad-CAM focus of the CNN experts and the constant r0 of the two handcrafted experts.

Used by scripts/run_baseline_comparison.py, run_gate_diagnostics.py, run_selective_analyses.py and
run_duplicate_sensitivity.py.
"""

import hashlib
import os

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score

from elgmf.config import ALPHA_VALUES, BETA_VALUES, CLASS_NAMES, COST_MATRIX, FEAT_DIR, MIN_COVERAGE
from elgmf.evalutils import apply_temperature, fit_temperature
from elgmf.fusion import build_cost_matrix
from elgmf.metrics import compute_aurc

EPS = 1e-12
NC = len(CLASS_NAMES)
COST = build_cost_matrix(COST_MATRIX, CLASS_NAMES).astype(np.float64)
GRID_EXT = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]      # wider grid used when S and R are rescaled


# -- one fold ---------------------------------------------------------------------------------

class Fold:
    """Arrays of one fold, read from the dict returned by evalutils.load_predictions."""

    def __init__(self, z):
        self.z = z
        self.k = int(z["fold"])
        self.names = [str(n) for n in z["expert_names"]]
        self.cnn = [str(n) for n in z["cnn_expert_names"]]
        self.M = len(self.names)
        self.cnn_idx = [self.names.index(n) for n in self.cnn]
        self.y_v = np.asarray(z["y_tune"])
        self.y_t = np.asarray(z["y_test"])
        self.r0 = float(z["r0"])
        self.alpha, self.beta, self.theta = float(z["alpha"]), float(z["beta"]), float(z["theta"])
        self.Pc_v = np.stack([z["tune_" + n] for n in self.names]).astype(np.float64)
        self.Pc_t = np.stack([z["test_" + n] for n in self.names]).astype(np.float64)
        self.S_v, self.S_t = self.Pc_v.max(2), self.Pc_t.max(2)
        self.R_v = self._focus("tune")
        self.R_t = self._focus("test")
        self.P_el_v = np.asarray(z["P_ELGMF_tune"], np.float64)
        self.P_el_t = np.asarray(z["P_ELGMF"], np.float64)
        self.cov = float((self.P_el_t.max(1) >= self.theta).mean())   # test coverage of ELGMF at theta*
        self._has_base = ("base_tune_" + self.names[0]) in z
        if self._has_base:
            self.Pb_v = np.stack([z["base_tune_" + n] for n in self.names]).astype(np.float64)
            self.Pb_t = np.stack([z["base_test_" + n] for n in self.names]).astype(np.float64)

    def _focus(self, split):
        n = len(self.y_v if split == "tune" else self.y_t)
        rows = []
        for name in self.names:
            key = f"focus_{split}_{name}"
            rows.append(np.asarray(self.z[key], np.float64) if key in self.z else np.full(n, self.r0))
        return np.stack(rows)

    def need_base(self):
        if not self._has_base:
            raise KeyError("results/predictions/fold*.npz has no base_tune_/base_test_ arrays (it was written by an "
                           "older run_pipeline.py). Run `python scripts/run_pipeline.py` again; with the caches it "
                           "takes 10 to 20 minutes.")


# -- gate -------------------------------------------------------------------------------------

def gate_weights(S, R, alpha, beta):
    """(N, M) softmax weights of the gate."""
    g = (alpha * S + beta * R).T
    g = g - g.max(1, keepdims=True)
    W = np.exp(g)
    return W / W.sum(1, keepdims=True)


def mix(P, W):
    """P : (M, N, C), W : (N, M) -> (N, C)."""
    return np.einsum("nm,mnc->nc", W, P)


def clinical_risk(P, y, cost=COST):
    """Mean expected clinical cost of the mixture, the criterion that tunes alpha and beta."""
    return float(np.mean(np.sum(cost[y] * P, 1)))


def tune_alpha_beta(P, y, S, R, alphas=None, betas=None, cost=COST):
    """Grid search of (alpha, beta) on the tuning split; same criterion and same scan order as ELGMFFusion.tune
    (strict '<', alpha in the outer loop). Returns (alpha, beta, risk)."""
    alphas = ALPHA_VALUES if alphas is None else alphas
    betas = BETA_VALUES if betas is None else betas
    best, ba, bb = np.inf, None, None
    for a in alphas:
        for b in betas:
            r = clinical_risk(mix(P, gate_weights(S, R, a, b)), y, cost)
            if r < best:
                best, ba, bb = r, a, b
    return ba, bb, best


# -- learned gate (linear gate trained by cross-entropy of the mixture) ---------------------------------

def _gate_logits(theta, F, M):
    A = theta[:M * F.shape[1]].reshape(M, F.shape[1])
    return F @ A.T + theta[M * F.shape[1]:]


def learned_gate_fit(P_val, y_val, S_val, R_val=None, l2=1e-2):
    """Linear gate trained on the tuning split. Inputs: the confidences S_j(x) of every expert (and the focus
    scores R_j(x) if given), standardised; loss: cross-entropy of the mixture plus an L2 penalty."""
    M = P_val.shape[0]
    F = S_val.T if R_val is None else np.hstack([S_val.T, R_val.T])
    mu, sd = F.mean(0), F.std(0) + 1e-8
    Fz = (F - mu) / sd
    th0 = np.zeros(M * Fz.shape[1] + M)

    def loss(th):
        g = _gate_logits(th, Fz, M)
        g = g - g.max(1, keepdims=True)
        W = np.exp(g)
        W /= W.sum(1, keepdims=True)
        Pm = mix(P_val, W)
        return -np.mean(np.log(np.clip(Pm[np.arange(len(y_val)), y_val], EPS, 1.0))) + l2 * np.sum(th ** 2)

    th = minimize(loss, th0, method="L-BFGS-B", options={"maxiter": 200}).x
    return dict(theta=th, mu=mu, sd=sd, use_R=R_val is not None, M=M)


def learned_gate_predict(model, P, S, R=None):
    F = S.T if not model["use_R"] else np.hstack([S.T, R.T])
    g = _gate_logits(model["theta"], (F - model["mu"]) / model["sd"], model["M"])
    g = g - g.max(1, keepdims=True)
    W = np.exp(g)
    W /= W.sum(1, keepdims=True)
    return mix(P, W), W


# -- metrics ------------------------------------------------------------------------------------

def metric_row(P, y):
    """Macro-F1, balanced accuracy, accuracy, ECE (10 bins, last bin closed), Brier and AURC, as fractions."""
    P = np.asarray(P, np.float64)
    pred = P.argmax(1)
    onehot = np.eye(P.shape[1])[y]
    conf = P.max(1)
    idx = np.minimum((conf * 10).astype(int), 9)
    correct = (pred == y).astype(float)
    ece = 0.0
    for b in range(10):
        m = idx == b
        if m.any():
            ece += abs(correct[m].mean() - conf[m].mean()) * m.sum() / len(conf)
    return dict(F1=float(f1_score(y, pred, average="macro")), BA=float(balanced_accuracy_score(y, pred)),
                ACC=float(correct.mean()), ECE=float(ece), Brier=float(np.mean(np.sum((P - onehot) ** 2, 1))),
                AURC=float(compute_aurc(y, P)[0]))


def with_temperature(P_fit, y_fit, P_apply):
    """One temperature fitted on (P_fit, y_fit) and applied to P_apply. Returns (probabilities, T)."""
    T = fit_temperature(P_fit, y_fit)
    return apply_temperature(P_apply, T), T


# -- selective prediction -----------------------------------------------------------------------

def deferral(P, y, coverage, seed=0):
    """Reject the (1 - coverage) least confident images (ties broken at random with a fixed seed) and describe
    what is rejected. Tumour -> no tumour means a tumour image predicted 'notumor' (cost 3 or 6 in the matrix)."""
    P = np.asarray(P, np.float64)
    n = len(y)
    k = int(round(coverage * n))
    conf = P.max(1)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), -conf))
    acc = np.zeros(n, bool)
    acc[order[:k]] = True
    pred = P.argmax(1)
    err = pred != y
    dfr = ~acc
    notumor = CLASS_NAMES.index("notumor")
    tumour = [c for c in range(NC) if c != notumor]

    def t2n(m):
        return int(np.sum(m & np.isin(y, tumour) & (pred == notumor)))

    return dict(cov=float(acc.mean()), n_def=int(dfr.sum()), n_err=int(err.sum()),
                def_prec=float(err[dfr].mean()) if dfr.any() else float("nan"),
                err_captured=float(err[dfr].sum() / max(1, err.sum())),
                sel_risk=float(err[acc].mean()) if acc.any() else float("nan"),
                n_acc_err=int(err[acc].sum()), acc_t2n=t2n(acc), all_t2n=t2n(np.ones(n, bool)),
                notumor_def=float((dfr & (y == notumor)).sum() / max(1, (y == notumor).sum())),
                n_def_notumor=int((dfr & (y == notumor)).sum()))


def pooled_target_coverage(P, y, target):
    """Pooled variant: the threshold is the confidence of the n_acc-th most confident image, n_acc = int(target * N),
    so that the pooled test images of the five folds are accepted at (about) the same coverage for every method."""
    conf = P.max(1)
    order = np.argsort(-conf)
    n_acc = max(1, int(target * len(y)))
    th = float(conf[order[n_acc - 1]])
    acc = conf >= th
    pred = P.argmax(1)
    err = pred != y
    dfr = ~acc
    notumor = CLASS_NAMES.index("notumor")
    tumour = [c for c in range(NC) if c != notumor]

    def t2n(m):
        return int(np.sum(m & np.isin(y, tumour) & (pred == notumor)))

    return dict(cov=float(acc.mean()), theta=th, n_def=int(dfr.sum()), n_err=int(err.sum()),
                risk=float(err[acc].mean()), n_acc_err=int(err[acc].sum()),
                prec=float(err[dfr].mean()) if dfr.any() else float("nan"),
                captured=float(err[dfr].sum() / max(1, err.sum())),
                t2n_acc=t2n(acc), t2n_all=t2n(np.ones(len(y), bool)),
                nt_def=int((dfr & (y == notumor)).sum()),
                nt_def_pct=float((dfr & (y == notumor)).sum() / max(1, (y == notumor).sum())))


COVERAGE_LEVELS = np.round(np.arange(0.50, 0.9901, 0.01), 2)      # 50 levels, 50 % to 99 %


def risk_coverage_expected(P, y, levels=COVERAGE_LEVELS):
    """Selective risk (in %) of a pool of images at each coverage level. The images are accepted by decreasing
    confidence, k = int(level * N) of them. When several images share the confidence of the k-th one (saturated
    classifiers give many exact ties) the order inside the tie is unknown, so the value returned is the expected
    risk if that block of images were put in a random order."""
    conf = P.max(1)
    n = len(y)
    order = np.argsort(-conf, kind="stable")
    cs = conf[order]
    err = (P.argmax(1)[order] != y[order]).astype(float)
    cum = np.concatenate([[0.0], np.cumsum(err)])
    starts = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    ends = np.r_[starts[1:], n]
    out = []
    for c in levels:
        k = int(c * n)
        b = np.searchsorted(starts, k - 1, side="right") - 1          # block of ties that holds the k-th image
        s, e = starts[b], ends[b]
        out.append(100.0 * (cum[s] + (k - s) / (e - s) * (cum[e] - cum[s])) / k)
    return np.array(out)


def theta_sweep(F, thetas):
    """Coverage, selective error, mean model risk rho and tumour -> no tumour acceptances of ELGMF at each threshold,
    on Val-Tune (v) and on the test images (t). rho is the criterion that RejectOption.tune_theta minimises."""
    rows = []
    for th in thetas:
        row = {"theta": float(th)}
        for tag, P, y in (("v", F.P_el_v, F.y_v), ("t", F.P_el_t, F.y_t)):
            conf, pred = P.max(1), P.argmax(1)
            acc = conf >= th
            row["cov_" + tag] = float(acc.mean())
            row["err_" + tag] = float((pred[acc] != y[acc]).mean()) if acc.any() else float("nan")
            row["rho_" + tag] = float(np.min(P[acc] @ COST.T, axis=1).mean()) if acc.any() else float("nan")
            row["lrisk_" + tag] = float(np.mean(np.sum(COST[y[acc]] * P[acc], 1))) if acc.any() else float("nan")
            notumor = CLASS_NAMES.index("notumor")
            row["t2n_" + tag] = int(np.sum(acc & (y != notumor) & (pred == notumor)))
        row["feasible"] = bool(row["cov_v"] >= MIN_COVERAGE)
        rows.append(row)
    return rows


# -- all the methods of the comparison ----------------------------------------------------------

def methods(F):
    """Test probabilities of every method of the comparison for fold F. Returns {name: (P_test, P_tune or None)};
    P_tune (probabilities of the same method on Val-Tune) is given when a temperature can be fitted on it.
    The methods that run_pipeline.py already computed are read from the file; the others are recomputed here."""
    z = F.z
    F.need_base()
    ib = F.names.index(str(z["best_single_name"]))
    P = lambda key: np.asarray(z[key], np.float64)
    out = {}
    out["A1 uniform (uncalibrated)"] = (F.Pb_t.mean(0), F.Pb_v.mean(0))
    out["A2 uniform (calibrated)"] = (P("P_B1_Uniform"), F.Pc_v.mean(0))
    out["Best single"] = (P("P_Best_Single"), F.Pc_v[ib])
    out["B0 hard voting"] = (P("P_B0_Hard_Voting"), None)
    out["B2 static weights"] = (P("P_B2_Static"), None)
    out["B3 confidence only (alpha of ELGMF)"] = (P("P_B3_Conf_Only"), None)
    out["B4 focus only (beta of ELGMF)"] = (P("P_B4_Focus_Only"), None)
    out["B6 stacking"] = (P("P_B6_Stacking"), None)
    out["ELGMF"] = (F.P_el_t, F.P_el_v)
    gm = learned_gate_fit(F.Pc_v, F.y_v, F.S_v)
    out["Learned gate (S)"] = (learned_gate_predict(gm, F.Pc_t, F.S_t)[0], None)
    gm2 = learned_gate_fit(F.Pc_v, F.y_v, F.S_v, F.R_v[F.cnn_idx])
    out["Learned gate (S, R of the CNNs)"] = (learned_gate_predict(gm2, F.Pc_t, F.S_t, F.R_t[F.cnn_idx])[0], None)
    return out


def parity_check(F):
    """Largest difference between the probabilities saved by run_pipeline.py and the same methods recomputed
    here with the vectorised gate (should be of the order of 1e-6)."""
    z = F.z
    d = {"ELGMF": np.abs(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, F.alpha, F.beta)) - F.P_el_t).max(),
         "B1 uniform": np.abs(F.Pc_t.mean(0) - np.asarray(z["P_B1_Uniform"])).max(),
         "B3 confidence only": np.abs(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, F.alpha, 0.0))
                                      - np.asarray(z["P_B3_Conf_Only"])).max(),
         "B4 focus only": np.abs(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, 0.0, F.beta))
                                 - np.asarray(z["P_B4_Focus_Only"])).max()}
    return {k: float(v) for k, v in d.items()}


def gate_variants(F):
    """Variants of ELGMF used in the paired tests and in the controls: alpha and beta tuned alone, the wider grid,
    and the focus replaced by its mean per expert."""
    out = {}
    a3, _, _ = tune_alpha_beta(F.Pc_v, F.y_v, F.S_v, F.R_v, ALPHA_VALUES, [0.0])
    _, b4, _ = tune_alpha_beta(F.Pc_v, F.y_v, F.S_v, F.R_v, [0.0], BETA_VALUES)
    out["B3 confidence only (alpha tuned alone)"] = mix(F.Pc_t, gate_weights(F.S_t, F.R_t, a3, 0.0))
    out["B4 focus only (beta tuned alone)"] = mix(F.Pc_t, gate_weights(F.S_t, F.R_t, 0.0, b4))
    ae, be, _ = tune_alpha_beta(F.Pc_v, F.y_v, F.S_v, F.R_v, GRID_EXT, GRID_EXT)
    out["ELGMF, wider grid (alpha, beta <= 20)"] = mix(F.Pc_t, gate_weights(F.S_t, F.R_t, ae, be))
    Rm = F.R_t.copy()
    for i in F.cnn_idx:
        Rm[i] = F.R_v[i].mean()
    out["ELGMF, focus constant per expert"] = mix(F.Pc_t, gate_weights(F.S_t, Rm, F.alpha, F.beta))
    return out, dict(alpha_B3=a3, beta_B4=b4, alpha_wide=ae, beta_wide=be)


# -- gate diagnostics ------------------------------------------------------------------------------

def gating_contributions(S, R, alpha, beta):
    """Share of the variance of g_i = alpha S_i + beta R_i due to each term, per expert, and mean distance of the
    weights to the equal weight 1/M."""
    a, b = alpha * S, beta * R
    var_a, var_b = a.var(1), b.var(1)
    cov = np.array([np.cov(a[i], b[i])[0, 1] for i in range(S.shape[0])])
    tot = var_a + var_b + 2 * cov
    W = gate_weights(S, R, alpha, beta)
    return dict(sd_alphaS=np.sqrt(var_a), sd_betaR=np.sqrt(var_b), corr_aS_bR=cov / (np.sqrt(var_a * var_b) + 1e-12),
                share_alphaS=var_a / tot, share_betaR=var_b / tot, mean_weight=W.mean(0),
                mean_abs_dev_from_fair=np.abs(W - 1.0 / S.shape[0]).mean(0))


def standardised_gate(F, grid=GRID_EXT):
    """S and R standardised per expert with the mean and standard deviation of Val-Tune (R of the handcrafted experts
    set to 0), alpha and beta tuned on a wider grid. Returns test probabilities, Val-Tune probabilities, (a, b)."""
    mu_s, sd_s = F.S_v.mean(1, keepdims=True), F.S_v.std(1, keepdims=True) + 1e-8
    Sz_v, Sz_t = (F.S_v - mu_s) / sd_s, (F.S_t - mu_s) / sd_s
    Rz_v, Rz_t = np.zeros_like(F.R_v), np.zeros_like(F.R_t)
    for i in F.cnn_idx:
        mu, sd = F.R_v[i].mean(), F.R_v[i].std() + 1e-8
        Rz_v[i], Rz_t[i] = (F.R_v[i] - mu) / sd, (F.R_t[i] - mu) / sd
    a, b, _ = tune_alpha_beta(F.Pc_v, F.y_v, Sz_v, Rz_v, grid, grid)
    return (mix(F.Pc_t, gate_weights(Sz_t, Rz_t, a, b)), mix(F.Pc_v, gate_weights(Sz_v, Rz_v, a, b)), (a, b))


def scale_only_gate(F, grid=GRID_EXT):
    """S / sd(S) and (R - r0) / sd(R), without centring (the common shift of R does not change the softmax)."""
    sdS, sdR = F.S_v.std(1, keepdims=True) + 1e-8, F.R_v.std(1, keepdims=True) + 1e-8
    Ss_v, Ss_t = F.S_v / sdS, F.S_t / sdS
    Rs_v, Rs_t = (F.R_v - F.r0) / sdR, (F.R_t - F.r0) / sdR
    for i in range(F.M):
        if i not in F.cnn_idx:
            Rs_v[i] = 0.0
            Rs_t[i] = 0.0
    a, b, _ = tune_alpha_beta(F.Pc_v, F.y_v, Ss_v, Rs_v, grid, grid)
    return mix(F.Pc_t, gate_weights(Ss_t, Rs_t, a, b)), (a, b)


def focus_controls(F, beta, n_perm=20):
    """Test metrics of the gate when the focus term is replaced: observed R (reference), beta = 0, beta < 0,
    R constant per expert (mean of Val-Tune), R permuted between images (mean of n_perm permutations)."""
    a = F.alpha
    out = {"reference (observed R)": metric_row(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, a, beta)), F.y_t),
           "beta = 0 (confidence only)": metric_row(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, a, 0.0)), F.y_t),
           "beta < 0 (-R)": metric_row(mix(F.Pc_t, gate_weights(F.S_t, F.R_t, a, -beta)), F.y_t)}
    Rm = F.R_t.copy()
    for i in F.cnn_idx:
        Rm[i] = F.R_v[i].mean()
    out["R constant per expert (mean of Val-Tune)"] = metric_row(mix(F.Pc_t, gate_weights(F.S_t, Rm, a, beta)), F.y_t)
    rng = np.random.default_rng(1000 + F.k)
    perms = []
    for _ in range(n_perm):
        Rp = F.R_t.copy()
        for i in F.cnn_idx:
            Rp[i] = F.R_t[i][rng.permutation(F.R_t.shape[1])]
        perms.append(metric_row(mix(F.Pc_t, gate_weights(F.S_t, Rp, a, beta)), F.y_t))
    row = {kk: float(np.mean([p[kk] for p in perms])) for kk in perms[0]}
    row["ECE_sd_perm"] = float(np.std([p["ECE"] for p in perms]))
    out["R permuted between images (mean of %d)" % n_perm] = row
    return out


# -- exact duplicates ------------------------------------------------------------------------------

def descriptor_keys(split, k, feat_dir=None):
    """One key per image: a hash of its LBP and GLCM descriptors (two images with the same 538 values at
    224 x 224 pixels are the same picture). Needs features/lbp_<split>_fold<k>.npy and glcm_...npy."""
    feat_dir = feat_dir or FEAT_DIR
    L = np.load(os.path.join(feat_dir, f"lbp_{split}_fold{k}.npy"), allow_pickle=False).astype(np.float64)
    G = np.load(os.path.join(feat_dir, f"glcm_{split}_fold{k}.npy"), allow_pickle=False).astype(np.float64)
    A = np.ascontiguousarray(np.hstack([L, G]))
    return [hashlib.blake2b(r.tobytes(), digest_size=16).digest() for r in A]


def pixel_fingerprint(path):
    """MD5 of the decoded grey-level pixels (and the shape) of an image file: equal for two files that decode to
    the same picture, whatever the file format or the compression."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.ascontiguousarray(np.asarray(im.convert("L")))
    return hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest()
