import numpy as np
import pytest

from elgmf.config import CLASS_NAMES, COST_MATRIX
from elgmf.fusion import ELGMFFusion, RejectOption, build_cost_matrix, uniform_soft_voting

NAMES = ["lbp_knn", "mobilenet_svm", "efficientnet_svm"]
CNN = ["mobilenet_svm", "efficientnet_svm"]


def _probs(n=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in NAMES:
        p = rng.random((n, 4)) + 0.05
        out.append((p / p.sum(1, keepdims=True)).astype(np.float32))
    return out


def test_weights_are_a_softmax_and_the_mixture_is_a_distribution():
    probs = _probs()
    f = ELGMFFusion(alpha=1.0, beta=1.0, r0=2.0, expert_names=NAMES, cnn_expert_names=CNN)
    focus = {e: np.linspace(1, 5, 6) for e in CNN}
    P, W = f.predict_proba(probs, focus)
    assert np.allclose(W.sum(1), 1, atol=1e-6) and np.allclose(P.sum(1), 1, atol=1e-6)
    assert (W > 0).all()


def test_alpha_beta_zero_gives_uniform_voting():
    probs = _probs()
    f = ELGMFFusion(alpha=0.0, beta=0.0, r0=2.0, expert_names=NAMES, cnn_expert_names=CNN)
    P, W = f.predict_proba(probs, {e: np.ones(6) for e in CNN})
    assert np.allclose(W, 1 / 3, atol=1e-6)
    assert np.allclose(P, uniform_soft_voting(probs), atol=1e-5)


def test_larger_focus_gives_larger_weight():
    probs = _probs()
    f = ELGMFFusion(alpha=0.0, beta=1.0, r0=2.0, expert_names=NAMES, cnn_expert_names=CNN)
    low = {"mobilenet_svm": np.full(6, 1.0), "efficientnet_svm": np.full(6, 1.0)}
    high = {"mobilenet_svm": np.full(6, 4.0), "efficientnet_svm": np.full(6, 1.0)}
    w_low = f.compute_weights(probs, low)[:, 1]
    w_high = f.compute_weights(probs, high)[:, 1]
    assert (w_high > w_low).all()


def test_handcrafted_expert_uses_the_constant_r0():
    probs = _probs()
    f = ELGMFFusion(alpha=0.0, beta=1.0, r0=3.0, expert_names=NAMES, cnn_expert_names=CNN)
    W = f.compute_weights(probs, {e: np.full(6, 3.0) for e in CNN})
    assert np.allclose(W, 1 / 3, atol=1e-6)          # R = r0 = 3 for all three experts


def test_tune_returns_values_of_the_grid():
    rng = np.random.default_rng(1)
    probs = _probs(40, seed=3)
    y = rng.integers(0, 4, 40)
    f = ELGMFFusion(alpha=1.0, beta=1.0, r0=2.0, expert_names=NAMES, cnn_expert_names=CNN)
    a, b = f.tune(probs, y, {e: rng.random(40) * 3 for e in CNN}, cost_mat=build_cost_matrix(COST_MATRIX, CLASS_NAMES))
    assert a in (0.0, 0.5, 1.0, 2.0, 5.0) and b in (0.0, 0.5, 1.0, 2.0, 5.0)


def test_reject_option():
    P = np.array([[0.9, 0.05, 0.03, 0.02], [0.4, 0.3, 0.2, 0.1]])
    r = RejectOption(theta=0.5, cost_matrix=build_cost_matrix(COST_MATRIX, CLASS_NAMES))
    decisions, rejected, conf = r.decide(P)
    assert decisions[0] == 0 and decisions[1] == -1
    assert list(rejected) == [False, True]
    assert conf[0] == pytest.approx(0.9)
