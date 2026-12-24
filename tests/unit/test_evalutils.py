import numpy as np
import pytest

from elgmf.evalutils import (apply_temperature, fit_temperature, mcnemar_exact, metrics, recalls,
                             selective_at_coverage, selective_at_threshold)


def test_ece_counts_confidence_one():
    # every image has confidence exactly 1.0: the last bin must be closed, ECE = |accuracy - 1| = 0.25
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    P = np.eye(4)[[0, 1, 2, 3, 0, 1, 3, 2]]
    assert metrics(P, y)["ECE"] == pytest.approx(0.25)


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.integers(0, 4, n)
    logits = rng.normal(0, 1, (n, 4))
    logits[np.arange(n), y] += 1.0                      # about 60 % accuracy
    P = np.exp(10 * logits)                              # very overconfident
    P /= P.sum(1, keepdims=True)
    T = fit_temperature(P, y)
    assert T > 1.5
    assert metrics(apply_temperature(P, T), y)["NLL"] < metrics(P, y)["NLL"]
    assert metrics(apply_temperature(P, T), y)["ECE"] < metrics(P, y)["ECE"]
    assert np.allclose(apply_temperature(P, T).sum(1), 1.0)


def test_mcnemar_exact():
    a = np.array([1] * 10 + [0] * 5, bool)
    b = np.array([0] * 10 + [0] * 5, bool)
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (10, 0)
    assert p == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact(a, a)[2] == 1.0


def test_selective_at_coverage_and_threshold():
    y = np.array([0, 0, 1, 1])
    P = np.array([[0.99, 0.01], [0.40, 0.60], [0.10, 0.90], [0.55, 0.45]])   # images 1 and 3 are wrong
    assert selective_at_coverage(P, y, 0.5) == 1.0                # the two most confident are right
    assert selective_at_coverage(P, y, 1.0) == 0.5
    cov, acc = selective_at_threshold(P, y, 0.8)
    assert cov == 0.5 and acc == 1.0


def test_recalls():
    y = np.array([0, 0, 1, 1])
    P = np.array([[1, 0], [0, 1], [0, 1], [0, 1]], float)
    assert recalls(P, y)[:2] == [0.5, 1.0]
