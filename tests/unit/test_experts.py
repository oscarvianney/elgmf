"""
Protocol of the experts (elgmf/experts.py): the classifier is fitted on Train only, C and k are selected on
Val-Calib without any refit, the isotonic calibrator is fitted once, on all of Val-Calib, on a frozen classifier,
and the calibration layer (own probabilities or isotonic) is chosen by the log-loss on Val-Tune.
"""
import joblib
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GridSearchCV

from elgmf import experts as ex

N_TRAIN, N_CALIB, N_TUNE, N_TEST = 240, 100, 80, 120


@pytest.fixture()
def data():
    X, y = make_classification(n_samples=N_TRAIN + N_CALIB + N_TUNE + N_TEST, n_features=30, n_informative=10,
                               n_classes=4, n_clusters_per_class=1, class_sep=1.0, random_state=3)
    edges = np.cumsum([0, N_TRAIN, N_CALIB, N_TUNE, N_TEST])
    tr, vc, vt, te = (np.arange(edges[i], edges[i + 1]) for i in range(4))
    return X, y, tr, vc, vt, te


@pytest.fixture(autouse=True)
def models_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "MODEL_DIR", str(tmp_path))


def _expert(name, data, layer=None):
    X, y, tr, vc, vt, te = data
    pipe, _ = ex.train_expert(name, X[tr], y[tr], X[vc], y[vc], fold_idx=0, force=True)
    cal = ex.calibrate_expert(pipe, X[vc], y[vc], name, 0, X_select=X[vt], y_select=y[vt], layer=layer, force=True)
    return pipe, cal


@pytest.mark.parametrize("name", ["mobilenet_svm", "lbp_knn"])
def test_classifier_is_fitted_on_train_only(name, data):
    pipe, cal = _expert(name, data)
    assert ex.n_training_images(pipe) == N_TRAIN              # not N_TRAIN + N_CALIB (no refit on Val-Calib)
    assert ex.n_training_images(ex.base_estimator_of(cal)) == N_TRAIN


@pytest.mark.parametrize("name", ["mobilenet_svm", "lbp_knn", "glcm_mlp"])
def test_one_calibrator_and_the_classifier_is_not_refit(name, data):
    X, y, tr, vc, vt, te = data
    pipe, _ = ex.train_expert(name, X[tr], y[tr], X[vc], y[vc], fold_idx=0, force=True)
    before = pipe.predict_proba(X[te])
    cal = ex.calibrate_expert(pipe, X[vc], y[vc], name, 0, X_select=X[vt], y_select=y[vt], force=True)
    assert cal.n_isotonic_calibrators == 1                     # the old protocol had five refit copies
    assert len(cal.isotonic.calibrated_classifiers_) == 1
    assert cal.classifier is pipe
    assert ex.base_estimator_of(cal) is pipe
    assert np.array_equal(pipe.predict_proba(X[te]), before)   # the calibration did not touch the classifier


@pytest.mark.parametrize("name", ["mobilenet_svm", "lbp_knn", "glcm_mlp"])
def test_isotonic_layer_is_one_isotonic_regression_per_class(name, data):
    """Isotonic regression per class on the decision function (SVM) or on the probabilities (KNN, MLP)."""
    X, y, tr, vc, vt, te = data
    pipe, cal = _expert(name, data)
    score = pipe.decision_function if hasattr(pipe, "decision_function") else pipe.predict_proba
    s_cal, s_te = score(X[vc]), score(X[te])
    out = np.zeros((len(te), 4))
    for k in range(4):
        iso = IsotonicRegression(out_of_bounds="clip").fit(s_cal[:, k], (y[vc] == k).astype(float))
        out[:, k] = iso.predict(s_te[:, k])
    tot = out.sum(1, keepdims=True)
    out = np.where(tot > 0, out / np.where(tot > 0, tot, 1), 0.25)
    got = ex.predict_proba(cal, X[te], layer="isotonic")
    assert np.allclose(got, out, atol=1e-5)
    assert np.allclose(got.sum(1), 1.0, atol=1e-5)


@pytest.mark.parametrize("name", ["mobilenet_svm", "lbp_knn"])
def test_selection_equals_a_grid_search_without_refit(name, data):
    """Same candidate as GridSearchCV with the single split Train -> Val-Calib and the balanced accuracy."""
    X, y, tr, vc, vt, te = data
    _, clf_type = ex.EXPERT_DEFINITIONS[name]
    pipe, grid = ex.build_classifier(clf_type)
    gs = GridSearchCV(pipe, grid, cv=[(tr, vc)], scoring="balanced_accuracy", refit=False)
    gs.fit(X[np.concatenate([tr, vc])], y[np.concatenate([tr, vc])])
    fitted, params, score = ex.select_hyperparameters(pipe, grid, X[tr], y[tr], X[vc], y[vc], n_jobs=1)
    assert params == gs.best_params_
    assert score == pytest.approx(gs.best_score_)


# -- calibration layer chosen on Val-Tune ---------------------------------------------------------------

def test_choose_layer_keeps_isotonic_only_if_strictly_better():
    assert ex.choose_layer(own_log_loss=0.50, isotonic_log_loss=0.20) == "isotonic"
    assert ex.choose_layer(own_log_loss=0.20, isotonic_log_loss=0.50) == "own"
    assert ex.choose_layer(own_log_loss=0.30, isotonic_log_loss=0.30) == "own"      # a tie keeps the classifier's own


@pytest.mark.parametrize("name", ["mobilenet_svm", "lbp_knn", "glcm_mlp"])
def test_layer_is_the_one_with_the_lower_log_loss_on_val_tune(name, data):
    X, y, tr, vc, vt, te = data
    pipe, cal = _expert(name, data)
    ll = {layer: ex.compute_calibration_metrics(ex.predict_proba(cal, X[vt], layer=layer), y[vt])["NLL"]
          for layer in ex.LAYERS}
    assert cal.log_loss["own"] == pytest.approx(ll["own"])
    assert cal.log_loss["isotonic"] == pytest.approx(ll["isotonic"])
    assert cal.layer == ("isotonic" if ll["isotonic"] < ll["own"] else "own")
    assert cal.n_select == N_TUNE
    # the default output is the chosen layer
    assert np.array_equal(ex.predict_proba(cal, X[te]), ex.predict_proba(cal, X[te], layer=cal.layer))


@pytest.mark.parametrize("layer", ["own", "isotonic"])
def test_imposed_layer(layer, data):
    X, y, tr, vc, vt, te = data
    pipe, cal = _expert("mobilenet_svm", data, layer=layer)
    assert cal.layer == layer
    if layer == "own":
        assert np.allclose(ex.predict_proba(cal, X[te]), ex.predict_proba(pipe, X[te]))
    else:
        assert np.allclose(ex.predict_proba(cal, X[te]), ex.predict_proba(cal, X[te], layer="isotonic"))
    with pytest.raises(ValueError):
        cal.predict_proba(X[te], layer="other")
    with pytest.raises(ValueError):
        ex.calibrate_expert(pipe, X[vc], y[vc], "mobilenet_svm", 0, layer="other", force=True)


def test_the_two_layers_differ_and_both_are_probabilities(data):
    X, y, tr, vc, vt, te = data
    _, cal = _expert("mobilenet_svm", data)
    own, iso = ex.predict_proba(cal, X[te], layer="own"), ex.predict_proba(cal, X[te], layer="isotonic")
    assert not np.allclose(own, iso)
    for P in (own, iso):
        assert np.allclose(P.sum(1), 1.0, atol=1e-5) and P.min() >= 0.0


def test_choosing_the_layer_needs_val_tune(data):
    X, y, tr, vc, vt, te = data
    pipe, _ = ex.train_expert("lbp_knn", X[tr], y[tr], X[vc], y[vc], fold_idx=0, force=True)
    with pytest.raises(ValueError, match="Val-Tune"):
        ex.calibrate_expert(pipe, X[vc], y[vc], "lbp_knn", 0, force=True)


def test_saved_expert_is_reloaded_with_its_layer(data, tmp_path):
    X, y, tr, vc, vt, te = data
    pipe, cal = _expert("lbp_knn", data)
    again = ex.calibrate_expert(pipe, X[vc], y[vc], "lbp_knn", 0)                  # no selection data needed: cache
    assert isinstance(again, ex.CalibratedExpert) and again.layer == cal.layer
    assert np.array_equal(ex.predict_proba(again, X[te]), ex.predict_proba(cal, X[te]))
    loaded = ex.load_expert("lbp_knn", 0)
    assert loaded.layer == cal.layer and loaded.log_loss == cal.log_loss


def test_an_expert_file_of_the_previous_version_is_replaced(data, tmp_path):
    """models/expert_<name>_calibrated_fold<k>.pkl written by the first correction held a bare isotonic calibrator."""
    X, y, tr, vc, vt, te = data
    pipe, _ = ex.train_expert("lbp_knn", X[tr], y[tr], X[vc], y[vc], fold_idx=0, force=True)
    old = ex._frozen_calibrator(pipe, "isotonic")
    old.fit(X[vc], y[vc])
    assert isinstance(old, CalibratedClassifierCV)
    joblib.dump(old, ex.expert_path("lbp_knn", 0, calibrated=True))
    new = ex.calibrate_expert(pipe, X[vc], y[vc], "lbp_knn", 0, X_select=X[vt], y_select=y[vt])
    assert isinstance(new, ex.CalibratedExpert)
    assert isinstance(joblib.load(ex.expert_path("lbp_knn", 0, calibrated=True)), ex.CalibratedExpert)


def test_describe_expert_gives_the_hyperparameter_the_calibrators_and_the_layer(data):
    pipe, cal = _expert("lbp_knn", data)
    text = ex.describe_expert("lbp_knn", pipe, cal, N_CALIB)
    assert f"fitted on {N_TRAIN} Train images" in text and "k = " in text
    assert f"1 isotonic calibrator fitted on {N_CALIB} Val-Calib images" in text
    assert f"layer kept: {cal.layer}" in text and f"{N_TUNE} Val-Tune" in text
    X, y, tr, vc, vt, te = data
    pipe_svm, cal_svm = _expert("mobilenet_svm", data, layer="own")
    assert "C = " in ex.describe_expert("mobilenet_svm", pipe_svm, cal_svm, N_CALIB)
    # imposed layer without Val-Tune images: no log-loss is recorded and the log says so
    imposed = ex.calibrate_expert(pipe_svm, X[vc], y[vc], "mobilenet_svm", 0, layer="own", force=True)
    assert imposed.log_loss == {} and imposed.n_select is None and imposed.layer == "own"
    assert "layer imposed: own" in ex.describe_expert("mobilenet_svm", pipe_svm, imposed, N_CALIB)


def test_files_use_new_names_and_old_files_are_flagged(data, tmp_path):
    _expert("lbp_knn", data)
    assert (tmp_path / "expert_lbp_knn_base_fold0.pkl").is_file()
    assert (tmp_path / "expert_lbp_knn_calibrated_fold0.pkl").is_file()
    assert ex.legacy_expert_files() == []
    (tmp_path / "expert_lbp_knn_fold0.pkl").write_bytes(b"old")           # names of the previous protocol
    (tmp_path / "expert_lbp_knn_calib_fold0.pkl").write_bytes(b"old")
    assert ex.legacy_expert_files() == ["expert_lbp_knn_calib_fold0.pkl", "expert_lbp_knn_fold0.pkl"]
    with pytest.raises(FileNotFoundError):
        ex.load_expert("glcm_mlp", 0)


def test_cache_returns_the_saved_expert(data):
    X, y, tr, vc, vt, te = data
    pipe, _ = ex.train_expert("lbp_knn", X[tr], y[tr], X[vc], y[vc], fold_idx=0, force=True)
    again, t = ex.train_expert("lbp_knn", X[tr], y[tr], X[vc], y[vc], fold_idx=0)
    assert t == 0.0
    assert np.array_equal(again.predict(X[te]), pipe.predict(X[te]))
