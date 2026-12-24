"""
ELGMF - Module 4 : classifiers, calibration layer, probabilistic experts.

Protocol of an expert (one per fold, identical for the five experts)

  1. Fit        The classifier (StandardScaler + SVM, KNN or MLP) is fitted on Train only.
  2. Select     For the SVMs (C) and the KNN (k), every candidate of the grid is fitted on Train and scored by
                the balanced accuracy on Val-Calib. The best candidate is kept as it is: there is no refit on
                Train + Val-Calib. The MLP has no searched hyper-parameter.
  3. Calibrate  The fitted classifier is frozen. One isotonic regression per class is fitted on Val-Calib
                (on the decision-function values of the SVMs and on the predicted probabilities of the KNN and
                of the MLP) and the outputs are renormalised to sum to one. Nothing is refitted.
  4. Choose     The calibration layer of the expert is either the probabilities of the classifier itself ("own":
                Platt scaling inside the SVC, neighbour fractions of the KNN, softmax of the MLP) or the
                isotonic probabilities of step 3. The layer with the lower log-loss on Val-Tune is kept; a tie
                keeps the own probabilities. This is the only use that the expert makes of Val-Tune.

So Val-Calib never enters the training of a classifier, the isotonic calibrator is fitted once on the whole of
Val-Calib, and Val-Tune is used by no fit of the expert (it chooses the layer, and it tunes alpha, beta and
theta of the fusion). Fitted on a few hundred images, the isotonic regression of a strong classifier gives 0.999
or more to about two thirds of the images, which hides the differences of confidence between experts, and gives a
probability of exactly 0 to the true class of some errors; the choice on Val-Tune keeps the isotonic layer only
where it lowers the log-loss.

Files written in models/ (the old names expert_<name>_fold<k>.pkl and expert_<name>_calib_fold<k>.pkl belong to
the previous protocol and are never read):
    expert_<name>_base_fold<k>.pkl        the classifier fitted on Train
    expert_<name>_calibrated_fold<k>.pkl  a CalibratedExpert: the same classifier, its isotonic calibrator and
                                          the layer chosen on Val-Tune
"""

import numpy as np
import os, re, time
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score
import joblib
from joblib import Parallel, delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from elgmf.config import *


# -- Definitions des experts ----------------------------------------------------

EXPERT_DEFINITIONS = {
    # name         : (feature_key, classifier_type)
    "lbp_knn"     : ("lbp",  "knn"),
    "glcm_mlp"    : ("glcm", "mlp"),
    "mobilenet_svm"    : ("mobilenet_v2",  "svm"),
    "efficientnet_svm" : ("efficientnet_b0", "svm"),
    "squeezenet_svm"   : ("squeezenet1_0",  "svm"),
}

CNN_EXPERTS = ["mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]
HC_EXPERTS  = ["lbp_knn", "glcm_mlp"]


# -- Construction et entrainement d'un expert -----------------------------------

def build_classifier(clf_type):
    """Construit un classifieur avec pipeline StandardScaler."""
    if clf_type == "svm":
        clf = SVC(kernel=SVM_KERNEL, probability=True,
                  random_state=SEED, class_weight='balanced')
        param_grid = {'clf__C': SVM_C_VALUES}

    elif clf_type == "knn":
        clf = KNeighborsClassifier(n_jobs=-1)
        param_grid = {'clf__n_neighbors': KNN_K_VALUES}

    elif clf_type == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=MLP_HIDDEN,
                            max_iter=MLP_MAX_ITER,
                            learning_rate_init=MLP_LR,
                            early_stopping=True,
                            random_state=SEED)
        param_grid = {}

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    clf)
    ])
    return pipe, param_grid


def expert_path(expert_name, fold_idx, calibrated=False):
    """File of the classifier fitted on Train (calibrated=False) or of the calibrated expert (calibrated=True)."""
    tag = "calibrated" if calibrated else "base"
    return os.path.join(MODEL_DIR, f"expert_{expert_name}_{tag}_fold{fold_idx}.pkl")


def load_expert(expert_name, fold_idx, calibrated=True):
    """Load a saved expert. Run scripts/run_pipeline.py first if the file does not exist."""
    path = expert_path(expert_name, fold_idx, calibrated)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/run_pipeline.py` first: it trains the experts "
            f"(classifier fitted on Train, isotonic calibration on Val-Calib) and saves them in models/.")
    return joblib.load(path)


def legacy_expert_files():
    """Expert files of the previous protocol (classifier refit on Train + Val-Calib, cross-fitted calibration).
    They have another name and are never read; the list is only used to warn the user."""
    if not os.path.isdir(MODEL_DIR):
        return []
    return sorted(f for f in os.listdir(MODEL_DIR)
                  if re.match(r"^expert_[a-z0-9_]+_fold\d+\.pkl$", f)
                  and "_base_fold" not in f and "_calibrated_fold" not in f)


def warn_legacy_expert_files():
    old = legacy_expert_files()
    if old:
        print(f"  [Note] {len(old)} expert file(s) of the previous protocol are in {MODEL_DIR} "
              f"(for example {old[0]}). They are ignored; move them away or delete them.")
    return old


def _fit_candidate(pipe, params, X_train, y_train, X_val, y_val):
    """One candidate of the grid: fitted on Train, scored (balanced accuracy) on Val-Calib."""
    est = clone(pipe).set_params(**params)
    est.fit(X_train, y_train)
    return balanced_accuracy_score(y_val, est.predict(X_val)), est


def select_hyperparameters(pipe, param_grid, X_train, y_train, X_val, y_val, n_jobs=-1):
    """
    Every candidate of the grid is fitted on Train and scored by the balanced accuracy on Val-Calib.
    The best fitted candidate is returned as it is (no refit). Ties go to the first candidate of the grid,
    as in GridSearchCV.
    Returns (fitted pipeline, best parameters, balanced accuracy on Val-Calib).
    """
    grid = list(ParameterGrid(param_grid))
    fitted = Parallel(n_jobs=n_jobs)(
        delayed(_fit_candidate)(pipe, p, X_train, y_train, X_val, y_val) for p in grid)
    scores = [sc for sc, _ in fitted]
    best = int(np.argmax(scores))
    return fitted[best][1], grid[best], scores[best]


def train_expert(expert_name, X_train, y_train, X_val_calib, y_val_calib,
                 fold_idx, force=False):
    """
    Trains an expert (pipeline Scaler + classifier) on Train only.
    C (SVM) and k (KNN) are selected on Val-Calib; the selected classifier is NOT refit on Train + Val-Calib.
    Saves the model. Returns (fitted pipeline, training time).
    """
    save_path = expert_path(expert_name, fold_idx)
    if not force and os.path.exists(save_path):
        print(f"  [Cache] Expert {expert_name} fold{fold_idx}")
        return joblib.load(save_path), 0.0

    _, clf_type = EXPERT_DEFINITIONS[expert_name]
    pipe, param_grid = build_classifier(clf_type)

    t0 = time.time()
    if param_grid:
        pipe, best_params, best_score = select_hyperparameters(
            pipe, param_grid, X_train, y_train, X_val_calib, y_val_calib)
        print(f"  Best params {expert_name}: {best_params}")
        print(f"  Balanced accuracy on Val-Calib of the selected candidate: {best_score:.4f}")
    else:
        pipe.fit(X_train, y_train)

    elapsed = time.time() - t0
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipe, save_path)
    print(f"  Expert {expert_name} trained in {elapsed:.1f}s")
    return pipe, elapsed


# -- Calibration ----------------------------------------------------------------

def _frozen_calibrator(pipe, method):
    """
    CalibratedClassifierCV that calibrates an already fitted classifier and never refits it:
    one calibrator, fitted on all the calibration images.
    scikit-learn >= 1.6: FrozenEstimator. Older versions: cv="prefit".
    """
    try:
        from sklearn.frozen import FrozenEstimator
    except ImportError:
        return CalibratedClassifierCV(estimator=pipe, method=method, cv="prefit")
    return CalibratedClassifierCV(estimator=FrozenEstimator(pipe), method=method)


LAYERS = ("own", "isotonic")


class CalibratedExpert:
    """
    One expert of one fold: the classifier fitted on Train, its isotonic calibrator fitted on Val-Calib, and the
    calibration layer chosen on Val-Tune. This is the object saved in models/expert_<name>_calibrated_fold<k>.pkl.

      layer "own"        probabilities of the classifier itself
      layer "isotonic"   isotonic probabilities

    predict_proba(X) returns the chosen layer, predict_proba(X, layer="own") or (X, layer="isotonic") the other.
    """

    def __init__(self, classifier, isotonic, layer, log_loss=None, n_select=None):
        if layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, not {layer!r}")
        self.classifier = classifier              # pipeline fitted on Train
        self.isotonic = isotonic                  # CalibratedClassifierCV of the frozen classifier, fitted on Val-Calib
        self.layer = layer
        self.log_loss = dict(log_loss or {})      # {"own": ..., "isotonic": ...} on Val-Tune (empty if forced)
        self.n_select = n_select                  # number of Val-Tune images behind the choice
        self.classes_ = getattr(classifier, "classes_", None)

    @property
    def n_isotonic_calibrators(self):
        return len(self.isotonic.calibrated_classifiers_)

    def predict_proba(self, X, layer=None):
        layer = self.layer if layer is None else layer
        if layer == "own":
            return self.classifier.predict_proba(X)
        if layer == "isotonic":
            return self.isotonic.predict_proba(X)
        raise ValueError(f"layer must be one of {LAYERS}, not {layer!r}")


def choose_layer(own_log_loss, isotonic_log_loss):
    """The isotonic layer is kept only if its log-loss on Val-Tune is strictly lower; a tie keeps the own probabilities."""
    return "isotonic" if isotonic_log_loss < own_log_loss else "own"


def hyperparameter_of(pipe):
    """C of an SVM, k of a KNN, the hidden layers of an MLP, as a short string for the log."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "n_neighbors"):
        return f"k = {clf.n_neighbors}"
    if hasattr(clf, "C"):
        return f"C = {clf.C:g}"
    if hasattr(clf, "hidden_layer_sizes"):
        return f"hidden layers {tuple(clf.hidden_layer_sizes)}"
    return ""


def base_estimator_of(calibrated):
    """The fitted classifier of a calibrated expert (the one that was fitted on Train)."""
    if isinstance(calibrated, CalibratedExpert):
        return calibrated.classifier
    inner = calibrated.calibrated_classifiers_[0].estimator      # a bare CalibratedClassifierCV
    return getattr(inner, "estimator", inner)                    # FrozenEstimator keeps the classifier in .estimator


def n_training_images(pipe):
    """Number of images a fitted SVM or KNN pipeline was fitted on (None for the MLP, which does not store it)."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "shape_fit_"):                   # SVC
        return int(clf.shape_fit_[0])
    if hasattr(clf, "n_samples_fit_"):               # KNN
        return int(clf.n_samples_fit_)
    return None


def describe_expert(expert_name, pipe, calibrated, n_calib):
    """Two lines for the log: what the classifier and the isotonic calibrator were fitted on, and the layer chosen."""
    n_fit = n_training_images(pipe)
    n_fit = "Train" if n_fit is None else f"{n_fit} Train"
    hp = hyperparameter_of(pipe)
    hp = f" ({hp})" if hp else ""
    line = (f"  {expert_name}: classifier fitted on {n_fit} images{hp}, "
            f"{calibrated.n_isotonic_calibrators} isotonic calibrator fitted on {n_calib} Val-Calib images")
    if calibrated.log_loss:
        line += (f"\n  {expert_name}: log-loss on {calibrated.n_select} Val-Tune images, own probabilities "
                 f"{calibrated.log_loss['own']:.4f}, isotonic {calibrated.log_loss['isotonic']:.4f} "
                 f"-> layer kept: {calibrated.layer}")
    else:
        line += f"\n  {expert_name}: layer imposed: {calibrated.layer}"
    return line


def calibrate_expert(pipe, X_calib, y_calib, expert_name, fold_idx, *, X_select=None, y_select=None,
                     layer=None, method='isotonic', force=False):
    """
    Calibration layer of a fitted expert. The classifier is frozen (not refit); one isotonic calibrator is fitted
    on all the calibration images (Val-Calib); the layer, own probabilities or isotonic, is chosen by the
    log-loss on the selection images (Val-Tune: X_select, y_select). layer="own" or "isotonic" imposes the layer
    (used by the tests and by analyses that need one of the two). Returns a CalibratedExpert.
    """
    save_path = expert_path(expert_name, fold_idx, calibrated=True)
    if not force and os.path.exists(save_path):
        cached = joblib.load(save_path)
        if isinstance(cached, CalibratedExpert):
            print(f"  [Cache] Calibrated {expert_name} fold{fold_idx}")
            return cached
        print(f"  [Note] {os.path.basename(save_path)} has the format of the previous version (isotonic only): "
              f"it is replaced.")

    if layer is not None and layer not in LAYERS:
        raise ValueError(f"layer must be None or one of {LAYERS}, not {layer!r}")
    if layer is None and (X_select is None or y_select is None):
        raise ValueError(
            f"{expert_name} fold{fold_idx}: no calibrated expert in {MODEL_DIR} and no Val-Tune images to choose the "
            f"layer. Run `python scripts/run_pipeline.py` first (it builds the experts), or pass X_select and y_select.")

    isotonic = _frozen_calibrator(pipe, method)
    isotonic.fit(X_calib, y_calib)
    if len(isotonic.calibrated_classifiers_) != 1:
        raise RuntimeError(
            f"{expert_name}: {len(isotonic.calibrated_classifiers_)} calibrators were fitted instead of one. "
            f"This scikit-learn version does not calibrate a frozen classifier as expected; "
            f"use scikit-learn >= 1.2 and report the version.")

    scores, n_select = {}, None
    if X_select is not None and y_select is not None:
        y_select = np.asarray(y_select)
        n_select = int(len(y_select))
        for name, model in (("own", pipe), ("isotonic", isotonic)):
            scores[name] = float(compute_calibration_metrics(predict_proba(model, X_select), y_select)["NLL"])
    chosen = layer if layer is not None else choose_layer(scores["own"], scores["isotonic"])

    calibrated = CalibratedExpert(pipe, isotonic, chosen, scores, n_select)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(calibrated, save_path)
    print(f"  Calibrated {expert_name}: layer {chosen}")
    return calibrated


def compute_calibration_metrics(probs, y_true, n_bins=10):
    """
    Calcule ECE, MCE, Brier Score, NLL pour un ensemble de probabilites.
    probs : (n_samples, n_classes)
    """
    y_pred = probs.argmax(axis=1)
    n_classes = probs.shape[1]

    # Brier Score (multi-classe)
    y_onehot = np.zeros_like(probs)
    y_onehot[np.arange(len(y_true)), y_true] = 1
    brier = np.mean(np.sum((probs - y_onehot)**2, axis=1))

    # NLL
    eps = 1e-10
    nll = -np.mean(np.log(probs[np.arange(len(y_true)), y_true] + eps))

    # ECE / MCE (OvR confidence)
    conf_max = probs.max(axis=1)
    correct  = (y_pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = mce = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (conf_max >= bins[i]) & (conf_max < bins[i+1])
        else:                                          # dernier intervalle ferme : la confiance 1,0 compte
            mask = (conf_max >= bins[i]) & (conf_max <= bins[i+1])
        if mask.sum() > 0:
            acc_b  = correct[mask].mean()
            conf_b = conf_max[mask].mean()
            diff   = abs(acc_b - conf_b)
            ece   += diff * mask.sum() / len(y_true)
            mce    = max(mce, diff)

    return {'ECE': ece, 'MCE': mce, 'Brier': brier, 'NLL': nll}


def predict_proba(model, X, layer=None):
    """Prediction probabiliste securisee. layer ("own" or "isotonic") only applies to a CalibratedExpert."""
    probs = model.predict_proba(X) if layer is None else model.predict_proba(X, layer=layer)
    # Garantir la somme a 1
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs.astype(np.float32)


# -- Reliability diagram --------------------------------------------------------

def plot_reliability_diagrams(results_before, results_after,
                              expert_names, save_dir=FIG_DIR,
                              max_experts=3,
                              row_titles=("Before Calibration", "After Calibration")):
    expert_names = expert_names[:max_experts]
    """
    Figure 3 : reliability diagrams avant/apres calibration.
    results_before/after : dict {expert_name: (probs, y_true)}
    """
    os.makedirs(save_dir, exist_ok=True)
    n = len(expert_names)
    fig, axes = plt.subplots(2, n, figsize=(4*n, 7))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, name in enumerate(expert_names):
        for row, (results, title) in enumerate([
                (results_before, row_titles[0]),
                (results_after,  row_titles[1])]):

            if name not in results:
                continue
            probs, y_true = results[name]
            conf_max = probs.max(axis=1)
            correct  = (probs.argmax(axis=1) == y_true).astype(float)

            fraction_pos, mean_pred = calibration_curve(
                correct, conf_max, n_bins=10, strategy='uniform')

            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfect')
            ax.plot(mean_pred, fraction_pos, 'o-',
                    color='steelblue', lw=1.5, ms=5, label='Model')
            ax.fill_between(mean_pred, fraction_pos,
                            mean_pred, alpha=0.2, color='orange')

            metrics = compute_calibration_metrics(probs, y_true)
            ax.set_title(f"{name}\n{title}\nECE={metrics['ECE']:.3f}",
                         fontsize=9)
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Accuracy")
            ax.legend(fontsize=7)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)

    plt.suptitle(f"Reliability Diagrams - {row_titles[0]} vs {row_titles[1]}",
                 fontweight='bold', fontsize=11)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig3_reliability_diagrams.png")
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 3] Saved: {path}")
    return path


if __name__ == "__main__":
    print("=== Test classifieurs ===")
    X = np.random.randn(200, 50)
    y = np.random.randint(0, 4, 200)
    pipe, _ = build_classifier("svm")
    pipe.fit(X[:150], y[:150])
    probs = predict_proba(pipe, X[150:])
    metrics = compute_calibration_metrics(probs, y[150:])
    print("Calibration metrics:", metrics)
