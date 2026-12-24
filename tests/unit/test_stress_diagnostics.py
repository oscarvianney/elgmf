import copy

import numpy as np
import pytest
from sklearn.metrics import f1_score

from elgmf import analysis as A
from elgmf import stress as S
from elgmf import stress_diagnostics as D
from test_analysis import synthetic_fold


@pytest.fixture(scope="module")
def folds():
    return [A.Fold(synthetic_fold(k)) for k in range(2)]


def test_focus_variance_share_at_the_extremes():
    rng = np.random.default_rng(0)
    const = np.full((3, 50), 4.0)
    varying = rng.normal(0, 2.0, (3, 50))
    share, sd_a, sd_b = D.focus_variance_share(const, varying)
    assert share == pytest.approx(1.0) and sd_a == pytest.approx(0.0) and sd_b == pytest.approx(varying.std(axis=1).mean(), rel=0.2)
    share, _, _ = D.focus_variance_share(varying, varying)
    assert share == pytest.approx(0.5)
    share, _, _ = D.focus_variance_share(varying, 3 * varying)
    assert share == pytest.approx(9 / 10)


def test_pair_concordance_counts_every_ordered_pair_and_halves_the_ties():
    correct = np.array([[1, 0, 1, 0],
                        [0, 1, 1, 0],
                        [0, 0, 0, 1]], bool)
    score = np.array([[0.9, 0.1, 0.5, 0.95],
                      [0.2, 0.8, 0.5, 0.50],
                      [0.1, 0.1, 0.5, 0.90]])
    # image 0: right {0}, wrong {1, 2}: 2 hits of 2          image 1: right {1}, wrong {0, 2}: 2 of 2
    # image 2: right {0, 1}, wrong {2}: two ties, 1 of 2     image 3: right {2}, wrong {0, 1}: 0.90 < 0.95, 0.90 > 0.50: 1 of 2
    share, n = D.pair_concordance(correct, score)
    assert n == 8
    assert share == pytest.approx((2 + 2 + 1 + 1) / 8)


def test_pair_concordance_without_any_pair():
    correct = np.ones((3, 10), bool)
    share, n = D.pair_concordance(correct, np.random.default_rng(1).random((3, 10)))
    assert n == 0 and np.isnan(share)


def test_pair_concordance_of_a_score_that_knows_the_answer_is_one():
    rng = np.random.default_rng(2)
    correct = rng.random((3, 200)) > 0.4
    share, n = D.pair_concordance(correct, correct.astype(float))
    assert n > 0 and share == pytest.approx(1.0)
    share, _ = D.pair_concordance(correct, 1.0 - correct.astype(float))
    assert share == pytest.approx(0.0)


def test_expert_behaviour_on_a_hand_made_example():
    P = np.array([[0.95, 0.03, 0.02],      # class 0, confident, right
                  [0.92, 0.04, 0.04],      # class 0, confident, wrong (label 1)
                  [0.50, 0.30, 0.20],      # class 0, not confident, right
                  [0.10, 0.85, 0.05]])     # class 1, not confident (0.85 < 0.9), right
    y = np.array([0, 1, 0, 1])
    b = D.expert_behaviour(P, y)
    assert b["top_class_share"] == pytest.approx(0.75)
    assert b["mean_conf"] == pytest.approx((0.95 + 0.92 + 0.50 + 0.85) / 4)
    assert b["share_conf_hi"] == pytest.approx(0.5) and b["n_conf_hi"] == 2
    assert b["acc_conf_hi"] == pytest.approx(0.5)
    assert b["macro_f1"] == pytest.approx(f1_score(y, P.argmax(1), average="macro"))


def test_expert_behaviour_without_a_confident_prediction_gives_nan_accuracy():
    P = np.full((5, 4), 0.25)
    b = D.expert_behaviour(P, np.zeros(5, int))
    assert b["n_conf_hi"] == 0 and np.isnan(b["acc_conf_hi"])


def test_elgmf_probabilities_reproduce_the_saved_ones(folds):
    F = folds[0]
    assert np.abs(D.elgmf_probabilities(F, F.Pc_t, F.R_t) - F.P_el_t).max() < 1e-9


def test_cnn_gate_uses_only_the_cnn_experts(folds):
    F = folds[0]
    P3 = D.cnn_gate_probabilities(F, F.Pc_t, F.R_t)
    ci = F.cnn_idx
    assert len(ci) == 3 and P3.shape == (len(F.y_t), 4) and np.allclose(P3.sum(1), 1.0)
    W = A.gate_weights(F.Pc_t.max(2)[ci], F.R_t[ci], F.alpha, F.beta)
    assert np.allclose(P3, A.mix(F.Pc_t[ci], W))
    # whatever the two handcrafted experts say, the result does not change
    Pc = F.Pc_t.copy()
    hand = [m for m in range(F.M) if m not in ci]
    Pc[hand] = 1.0 / 4
    assert np.allclose(D.cnn_gate_probabilities(F, Pc, F.R_t), P3)
    # with alpha = beta = 0 the gate is uniform over the three CNN experts
    G = copy.copy(F)
    G.alpha = G.beta = 0.0
    assert np.allclose(D.cnn_gate_probabilities(G, F.Pc_t, F.R_t), F.Pc_t[ci].mean(0))


def test_diagnose_is_consistent_with_its_parts(folds):
    data = [(F.Pc_t, F.y_t, F.R_t) for F in folds]
    n_pool = sum(len(F.y_t) for F in folds)
    boot = S.bootstrap_indices(n_pool, 60, 3)
    row, behaviour = D.diagnose(folds, data, boot)
    assert row["n_images"] == n_pool
    assert 0 < row["focus_share"] < 100 and row["pairs"] > 0
    assert all(0 <= row[k] <= 100 for k in ("conc_conf", "conc_focus", "conc_gate"))
    assert row["d_f1"] == pytest.approx(row["cnn3_f1"] - row["elgmf5_f1"])
    assert row["d_risk"] == pytest.approx(row["cnn3_risk"] - row["elgmf5_risk"])
    assert row["d_f1_lo"] <= row["d_f1_hi"] and row["d_risk_lo"] <= row["d_risk_hi"]
    assert row["d_f1_verdict"] in (-1, 0, 1) and row["d_risk_verdict"] in (-1, 0, 1)
    f1 = np.mean([100 * f1_score(F.y_t, F.P_el_t.argmax(1), average="macro") for F in folds])
    assert row["elgmf5_f1"] == pytest.approx(f1)
    assert [b["expert"] for b in behaviour] == folds[0].names
    without_boot, _ = D.diagnose(folds, data, None)
    assert "d_f1_lo" not in without_boot and without_boot["d_f1"] == pytest.approx(row["d_f1"])


@pytest.mark.parametrize("f1, risk, expected", [(1, 0, "win"), (0, 1, "win"), (1, 1, "win"), (-1, 0, "loss"), (0, -1, "loss"),
                                                  (-1, -1, "loss"), (1, -1, "mixed"), (-1, 1, "mixed"), (0, 0, "tie")])
def test_classify_condition(f1, risk, expected):
    assert D.classify_condition(f1, risk) == expected


def _rows(spec):
    return [dict(family=fam, dF1_verdict=v, dRisk_verdict=v) for fam, v in spec]


def test_focus_rule_verdicts():
    helps = _rows([("noise", 1), ("blur", 1), ("gamma", 1), ("motion", 0), ("bias", 0), ("lowres", -1), ("jpeg", 0)])
    assert D.focus_rule(helps)["verdict"] == "helps"
    hurts = _rows([("noise", 1), ("blur", -1), ("gamma", 1), ("motion", -1), ("bias", -1), ("lowres", 0), ("jpeg", 0)])
    assert D.focus_rule(hurts)["verdict"] == "hurts"
    split = _rows([("noise", 1), ("blur", -1), ("gamma", 1), ("motion", -1), ("bias", -1), ("lowres", 1), ("jpeg", 0)])
    r = D.focus_rule(split)
    assert r["verdict"] == "none" and r["wins"] == 3 and r["losses"] == 3
    one_family = _rows([("noise", 1), ("noise", 1), ("noise", 1), ("blur", 0)])
    assert D.focus_rule(one_family)["verdict"] == "none"
    res = D.focus_rule(helps)
    assert res["wins"] == 3 and res["losses"] == 1 and res["ties"] == 3 and res["families_with_a_win"] == ["blur", "gamma", "noise"]
