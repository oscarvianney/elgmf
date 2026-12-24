"""AURC (elgmf/metrics.py): the value must not depend on the order of the rows or on the sort of the platform
when several images have exactly the same confidence."""
import itertools

import numpy as np
import pytest

from elgmf.metrics import compute_aurc


def _naive_aurc(correct_in_order):
    """Trapezoid of the risk-coverage curve for images already in the order of ranking."""
    n = len(correct_in_order)
    k = np.arange(1, n + 1)
    risks = 1.0 - np.cumsum(correct_in_order) / k
    cov = k / n
    return float(np.sum((risks[1:] + risks[:-1]) / 2 * np.diff(cov)))


def _probs(conf, correct, n_classes=4):
    """Probabilities whose largest value is conf; the predicted class is the true class (0) when correct."""
    conf = np.asarray(conf, float)
    n = len(conf)
    P = np.zeros((n, n_classes))
    pred = np.where(np.asarray(correct, bool), 0, 1)
    rest = (1.0 - conf) / (n_classes - 1)
    P[:] = rest[:, None]
    P[np.arange(n), pred] = conf
    return P, np.zeros(n, dtype=int)


def test_no_ties_is_the_usual_curve():
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.3, 0.99, 60)
    correct = rng.random(60) < conf
    P, y = _probs(conf, correct)
    order = np.argsort(-conf)
    assert compute_aurc(y, P)[0] == pytest.approx(_naive_aurc(correct[order].astype(float)))


def test_ties_give_the_average_over_every_order_of_the_tied_images():
    conf = np.array([1.0, 1.0, 1.0, 0.8, 0.8, 0.6, 0.6, 0.6, 0.4])
    correct = np.array([1, 0, 1, 1, 0, 0, 1, 1, 0], bool)
    P, y = _probs(conf, correct)
    groups = [[0, 1, 2], [3, 4], [5, 6, 7], [8]]
    values = []
    for perms in itertools.product(*[itertools.permutations(g) for g in groups]):
        order = [i for g in perms for i in g]
        values.append(_naive_aurc(correct[order].astype(float)))
    assert compute_aurc(y, P)[0] == pytest.approx(np.mean(values))


def test_value_does_not_depend_on_the_order_of_the_rows_nor_on_the_dtype():
    rng = np.random.default_rng(2)
    conf = np.round(rng.uniform(0.5, 1.0, 400), 2)             # many ties
    conf[:150] = 1.0
    correct = rng.random(400) < 0.9
    P, y = _probs(conf, correct)
    ref = compute_aurc(y, P)
    for _ in range(5):
        perm = rng.permutation(400)
        assert compute_aurc(y[perm], P[perm]) == pytest.approx(ref, abs=1e-12)
    assert compute_aurc(y, P.astype(np.float32))[0] == pytest.approx(ref[0], abs=1e-4)


def test_perfect_and_worst_ranking_and_e_aurc():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    P, y = _probs(conf, [1, 1, 0, 0])                          # errors are the least confident: optimal ranking
    aurc, e_aurc = compute_aurc(y, P)
    assert e_aurc == pytest.approx(0.0, abs=1e-12) and aurc > 0
    P, y = _probs(conf, [0, 0, 1, 1])                          # errors are the most confident: worst ranking
    assert compute_aurc(y, P)[1] > 0.1


def test_all_correct_is_zero():
    P, y = _probs([1.0] * 10, [1] * 10)
    assert compute_aurc(y, P) == (0.0, 0.0)
