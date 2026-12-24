import importlib.util
import os

import numpy as np
import pytest

from elgmf import analysis as A
from elgmf.fusion import ELGMFFusion
from elgmf.metrics import compute_classification_metrics

NAMES = ["lbp_knn", "glcm_mlp", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]
CNN = ["mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]
QUALITY = [0.9, 0.4, 1.4, 1.8, 1.2]


def synthetic_fold(k=0, n_v=300, n_t=400, seed=0):
    """A fold dictionary with the keys that run_pipeline.py writes, filled with synthetic probabilities."""
    rng = np.random.default_rng(seed + k)
    z = {"fold": np.int32(k), "expert_names": np.array(NAMES), "cnn_expert_names": np.array(CNN),
         "r0": np.float64(9.0), "alpha": np.float64(2.0), "beta": np.float64(0.5), "theta": np.float64(0.7),
         "best_single_name": "efficientnet_svm"}
    y = {"v": rng.integers(0, 4, n_v), "t": rng.integers(0, 4, n_t)}
    z["y_tune"], z["y_test"] = y["v"], y["t"]
    z["idx_test"] = np.arange(n_t) + 1000 * k

    def probs(yy, q):
        logits = rng.normal(0, 1, (len(yy), 4))
        logits[np.arange(len(yy)), yy] += q
        e = np.exp(logits)
        return e / e.sum(1, keepdims=True)

    for i, n in enumerate(NAMES):
        z["tune_" + n], z["test_" + n] = probs(y["v"], QUALITY[i]), probs(y["t"], QUALITY[i])
        z["base_tune_" + n], z["base_test_" + n] = probs(y["v"], QUALITY[i] + 0.5), probs(y["t"], QUALITY[i] + 0.5)
        if n in CNN:
            z["focus_tune_" + n] = rng.uniform(3, 15, n_v)
            z["focus_test_" + n] = rng.uniform(3, 15, n_t)
    F0 = A.Fold({**z, "P_ELGMF_tune": z["tune_" + NAMES[0]], "P_ELGMF": z["test_" + NAMES[0]]})
    Pe_t = A.mix(F0.Pc_t, A.gate_weights(F0.S_t, F0.R_t, 2.0, 0.5))
    Pe_v = A.mix(F0.Pc_v, A.gate_weights(F0.S_v, F0.R_v, 2.0, 0.5))
    z["P_ELGMF"], z["P_ELGMF_tune"] = Pe_t, Pe_v
    z["W_ELGMF"] = A.gate_weights(F0.S_t, F0.R_t, 2.0, 0.5)
    z["P_B1_Uniform"] = F0.Pc_t.mean(0)
    z["P_Best_Single"] = z["test_efficientnet_svm"]
    z["P_B0_Hard_Voting"] = F0.Pc_t.mean(0)
    z["P_B2_Static"] = F0.Pc_t.mean(0)
    z["P_B3_Conf_Only"] = A.mix(F0.Pc_t, A.gate_weights(F0.S_t, F0.R_t, 2.0, 0.0))
    z["P_B4_Focus_Only"] = A.mix(F0.Pc_t, A.gate_weights(F0.S_t, F0.R_t, 0.0, 0.5))
    z["P_B6_Stacking"] = F0.Pc_t.mean(0)
    return z


def test_gate_matches_elgmffusion():
    z = synthetic_fold()
    F = A.Fold(z)
    f = ELGMFFusion(alpha=2.0, beta=0.5, r0=9.0, expert_names=NAMES, cnn_expert_names=CNN)
    P, W = f.predict_proba([z["test_" + n] for n in NAMES], {n: z["focus_test_" + n] for n in CNN})
    ours = A.mix(F.Pc_t, A.gate_weights(F.S_t, F.R_t, 2.0, 0.5))
    assert np.abs(ours - P).max() < 1e-5
    assert np.allclose(A.gate_weights(F.S_t, F.R_t, 2.0, 0.5).sum(1), 1.0)
    assert all(v < 1e-5 for v in A.parity_check(F).values())


def test_tune_alpha_beta_matches_elgmffusion():
    z = synthetic_fold(seed=3)
    F = A.Fold(z)
    f = ELGMFFusion(alpha=1.0, beta=1.0, r0=9.0, expert_names=NAMES, cnn_expert_names=CNN)
    grid = [0.0, 0.5, 1.0, 2.0, 5.0]
    a, b = f.tune([z["tune_" + n] for n in NAMES], z["y_tune"], {n: z["focus_tune_" + n] for n in CNN},
                  grid, grid, A.COST)
    a2, b2, _ = A.tune_alpha_beta(F.Pc_v, F.y_v, F.S_v, F.R_v, grid, grid)
    assert (a, b) == (a2, b2)


def test_metric_row_matches_pipeline_metrics():
    z = synthetic_fold(seed=5)
    P, y = z["test_efficientnet_svm"], z["y_test"]
    m, ref = A.metric_row(P, y), compute_classification_metrics(y, P)
    assert m["F1"] == pytest.approx(ref["Macro_F1"])
    assert m["BA"] == pytest.approx(ref["Balanced_Accuracy"])
    assert m["ECE"] == pytest.approx(ref["ECE"], abs=1e-9)
    assert m["Brier"] == pytest.approx(ref["Brier"])


def test_learned_gate_is_a_distribution_and_beats_a_bad_uniform_vote():
    F = A.Fold(synthetic_fold(seed=7))
    gm = A.learned_gate_fit(F.Pc_v, F.y_v, F.S_v, F.R_v[F.cnn_idx])
    P, W = A.learned_gate_predict(gm, F.Pc_t, F.S_t, F.R_t[F.cnn_idx])
    assert np.allclose(P.sum(1), 1.0) and np.allclose(W.sum(1), 1.0)
    nll = lambda Q: -np.mean(np.log(Q[np.arange(len(F.y_t)), F.y_t]))
    assert nll(P) <= nll(F.Pc_t.mean(0)) + 1e-3          # it can only learn to down-weight the weak experts


def test_deferral_and_pooled_coverage():
    z = synthetic_fold(seed=9)
    P, y = z["test_efficientnet_svm"], z["y_test"]
    d = A.deferral(P, y, 0.8)
    assert d["cov"] == pytest.approx(0.8) and d["n_def"] == int(round(0.2 * len(y)))
    assert d["sel_risk"] <= (P.argmax(1) != y).mean()
    assert A.deferral(P, y, 0.8) == d                     # deterministic
    pooled = A.pooled_target_coverage(P, y, 0.8)
    assert abs(pooled["cov"] - 0.8) < 0.01 and pooled["risk"] <= (P.argmax(1) != y).mean()


def test_risk_coverage_expected_handles_ties_and_matches_the_plain_rule_without_ties():
    # 10 images of class 0; the first four share the confidence 1.0 and two of them are errors
    conf = [1, 1, 1, 1, 0.95, 0.9, 0.8, 0.7, 0.6, 0.55]
    wrong = [1, 1, 0, 0, 0, 0, 1, 0, 0, 1]
    P = np.array([[1 - c, c] if w else [c, 1 - c] for c, w in zip(conf, wrong)], dtype=float)
    y = np.zeros(10, dtype=int)
    r = A.risk_coverage_expected(P, y, levels=[0.3, 0.5, 0.7])
    assert r[0] == pytest.approx(50.0)               # 3 of the 4 tied images: expected 1.5 errors out of 3
    assert r[1] == pytest.approx(40.0)               # the 5 most confident images hold 2 errors
    assert r[2] == pytest.approx(100.0 * 3 / 7)
    # no ties: same as sorting by confidence and counting the errors of the k first images
    rng = np.random.default_rng(3)
    Q = rng.dirichlet(np.ones(4), 500)
    yy = rng.integers(0, 4, 500)
    levels = A.COVERAGE_LEVELS
    plain = []
    order = np.argsort(-Q.max(1))
    err = (Q.argmax(1) != yy)[order]
    for c in levels:
        k = int(c * 500)
        plain.append(100.0 * err[:k].mean())
    assert np.allclose(A.risk_coverage_expected(Q, yy, levels), plain)
    assert len(levels) == 50 and levels[0] == 0.5 and levels[-1] == 0.99


def test_with_temperature_fits_on_the_tuning_probabilities():
    z = synthetic_fold(seed=11)
    P_v, P_t = z["base_tune_squeezenet_svm"] ** 3, z["base_test_squeezenet_svm"] ** 3
    P_v, P_t = P_v / P_v.sum(1, keepdims=True), P_t / P_t.sum(1, keepdims=True)
    Q, T = A.with_temperature(P_v, z["y_tune"], P_t)
    assert np.allclose(Q.sum(1), 1.0) and T > 0 and T != 1.0


def test_focus_controls_and_contributions_shapes():
    F = A.Fold(synthetic_fold(seed=13))
    ctrl = A.focus_controls(F, F.beta, n_perm=3)
    assert len(ctrl) == 5 and ctrl["reference (observed R)"]["F1"] == pytest.approx(
        A.metric_row(A.mix(F.Pc_t, A.gate_weights(F.S_t, F.R_t, F.alpha, F.beta)), F.y_t)["F1"])
    c = A.gating_contributions(F.S_t, F.R_t, F.alpha, F.beta)
    assert np.all(np.isfinite(c["share_alphaS"])) and np.all(np.isfinite(c["share_betaR"]))
    assert c["mean_weight"].sum() == pytest.approx(1.0)
    P_std, P_std_v, ab = A.standardised_gate(F)
    P_sc, ab2 = A.scale_only_gate(F)
    assert np.allclose(P_std.sum(1), 1.0) and np.allclose(P_sc.sum(1), 1.0) and ab[0] in A.GRID_EXT and ab2[1] in A.GRID_EXT


def test_methods_and_variants_run():
    F = A.Fold(synthetic_fold(seed=15))
    M = A.methods(F)
    for name in ("A1 uniform (uncalibrated)", "A2 uniform (calibrated)", "Best single", "ELGMF",
                 "Learned gate (S)", "Learned gate (S, R of the CNNs)"):
        assert M[name][0].shape == (len(F.y_t), 4)
    V, info = A.gate_variants(F)
    assert len(V) == 4 and all(v.shape == (len(F.y_t), 4) for v in V.values())


def test_descriptor_keys_find_identical_images(tmp_path):
    rng = np.random.default_rng(0)
    L, G = rng.random((6, 490)), rng.random((6, 48))
    L[4], G[4] = L[1], G[1]                               # image 4 is a copy of image 1
    np.save(tmp_path / "lbp_test_fold0.npy", L.astype(np.float32))
    np.save(tmp_path / "glcm_test_fold0.npy", G.astype(np.float32))
    keys = A.descriptor_keys("test", 0, str(tmp_path))
    assert keys[1] == keys[4] and len(set(keys)) == 5


def test_holm_correction():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "run_baseline_comparison.py")
    spec = importlib.util.spec_from_file_location("run_baseline_comparison", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert np.allclose(mod.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(mod.holm([0.5, 0.9]), [1.0, 1.0])
    assert np.allclose(mod.holm([1e-8, 0.2]), [2e-8, 0.2])
