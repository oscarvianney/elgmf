"""
ELGMF - helpers shared by the analysis scripts that start from results/predictions/foldK.npz
(written by scripts/run_pipeline.py): metrics, temperature scaling, matched-coverage deferral,
exact McNemar test, loading of the per-fold predictions.
"""

import os

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binom

from elgmf.config import RESULT_DIR, CLASS_NAMES
from elgmf.metrics import compute_classification_metrics
from elgmf.fusion import build_cost_matrix

PRED_DIR = os.path.join(RESULT_DIR, "predictions")
NC = len(CLASS_NAMES)


def pred_path(k, pred_dir=None):
    return os.path.join(pred_dir or PRED_DIR, f"fold{k}.npz")


def load_predictions(k, pred_dir=None):
    """Per-image predictions of fold k (written by run_pipeline.py) as a plain dict."""
    p = pred_path(k, pred_dir)
    if not os.path.isfile(p):
        raise FileNotFoundError(
            f"{p} not found. Run `python scripts/run_pipeline.py` first (with the caches in features/ and "
            f"models/ it takes 10 to 20 minutes): it writes results/predictions/fold*.npz.")
    z = np.load(p, allow_pickle=False)
    return {k_: z[k_] for k_ in z.files}


def available_folds(pred_dir=None):
    return [k for k in range(20) if os.path.isfile(pred_path(k, pred_dir))]


# -- metrics -----------------------------------------------------------------------

def metrics(P, y):
    """Macro-F1, balanced accuracy, accuracy, ECE (10 bins, last bin closed), Brier, NLL, AUC."""
    return compute_classification_metrics(np.asarray(y), np.asarray(P, dtype=np.float64), CLASS_NAMES)


def recalls(P, y):
    """Per-class recall (index = class order of config.CLASS_NAMES)."""
    pred = np.asarray(P).argmax(1)
    y = np.asarray(y)
    return [float((pred[y == c] == c).mean()) if (y == c).any() else float("nan") for c in range(NC)]


# -- temperature scaling (one scalar, fitted after the fusion) -----------------------------

def fit_temperature(P, y):
    z = np.log(np.clip(np.asarray(P, np.float64), 1e-12, 1.0))

    def nll(log_t):
        s = z / np.exp(log_t)
        s = s - s.max(axis=1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def apply_temperature(P, T):
    z = np.log(np.clip(np.asarray(P, np.float64), 1e-12, 1.0)) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# -- selective prediction at a given coverage -------------------------------------------------

def selective_at_coverage(P, y, coverage, seed=0):
    """
    Keep the `coverage` fraction of images with the highest confidence (ties broken at random with a
    fixed seed) and return the accuracy on the kept images. Same rule for every method, so the
    methods are compared at the same coverage.
    """
    P = np.asarray(P, np.float64)
    y = np.asarray(y)
    n = len(y)
    k = int(round(coverage * n))
    conf = P.max(1)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(n), -conf))
    keep = np.zeros(n, bool)
    keep[order[:k]] = True
    correct = P.argmax(1) == y
    return float(correct[keep].mean()) if keep.any() else float("nan")


def selective_at_threshold(P, y, theta):
    P = np.asarray(P, np.float64)
    keep = P.max(1) >= theta
    correct = P.argmax(1) == np.asarray(y)
    return float(keep.mean()), (float(correct[keep].mean()) if keep.any() else float("nan"))


# -- paired tests ------------------------------------------------------------------------

def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test. Returns (b, c, p): b = A right and B wrong, c = A wrong and B right."""
    a = np.asarray(correct_a, bool)
    b_ = np.asarray(correct_b, bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = min(1.0, 2.0 * binom.cdf(min(b, c), n, 0.5))
    return b, c, float(p)


def mean_std(values, scale=100.0):
    v = np.asarray(values, np.float64) * scale
    return float(np.nanmean(v)), float(np.nanstd(v))


def cost_matrix():
    from elgmf.config import COST_MATRIX
    return build_cost_matrix(COST_MATRIX, CLASS_NAMES)
