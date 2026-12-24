import numpy as np
import pytest
from sklearn.metrics import f1_score

from elgmf import analysis as A
from elgmf import stress as S
from test_analysis import synthetic_fold


@pytest.fixture(scope="module")
def fold_and_kit():
    F = A.Fold(synthetic_fold(0))
    return F, S.Kit(F)


def test_methods_reproduce_the_saved_probabilities(fold_and_kit):
    F, K = fold_and_kit
    out, W = K.methods(F.Pc_t, F.R_t)
    assert np.abs(out["ELGMF"] - F.P_el_t).max() < 1e-6
    assert np.abs(out["B1 uniform"] - np.asarray(F.z["P_B1_Uniform"])).max() < 1e-6
    assert np.abs(out["B3 confidence only"] - np.asarray(F.z["P_B3_Conf_Only"])).max() < 1e-6
    assert np.abs(out["B4 focus only"] - np.asarray(F.z["P_B4_Focus_Only"])).max() < 1e-6
    assert np.allclose(W.sum(1), 1.0)
    for m, P in out.items():
        assert P.shape == (len(F.y_t), 4) and np.allclose(P.sum(1), 1.0, atol=1e-6), m


def test_without_focus_scores_the_gate_uses_the_clean_mean_and_b4_is_skipped(fold_and_kit):
    F, K = fold_and_kit
    out, _ = K.methods(F.Pc_t, None)
    assert "B4 focus only" not in out
    assert np.abs(out["ELGMF"] - out["ELGMF (focus fixed)"]).max() < 1e-12


def test_focus_matrix_puts_r0_on_the_handcrafted_experts_and_the_scores_on_the_cnns(fold_and_kit):
    F, K = fold_and_kit
    foc = np.stack([F.z["focus_test_" + n] for n in F.cnn])
    R = K.focus_matrix(foc, len(F.y_t))
    assert np.allclose(R, F.R_t)


def test_temperature_does_not_change_the_decisions(fold_and_kit):
    F, K = fold_and_kit
    out, _ = K.methods(F.Pc_t, F.R_t)
    assert np.array_equal(out["B1+T"].argmax(1), out["B1 uniform"].argmax(1))
    assert np.array_equal(out["ELGMF+T"].argmax(1), out["ELGMF"].argmax(1))


def test_deployed_thresholds_keep_the_clean_coverage(fold_and_kit):
    F, K = fold_and_kit
    th, target = K.deployed_thresholds()
    assert th["ELGMF"] == F.theta
    mv, _ = K.methods(F.Pc_v, F.R_v)
    for m in ("B1 uniform", "B3 confidence only", "Best single"):
        assert (mv[m].max(1) >= th[m]).mean() >= target - 1e-9


def test_bootstrap_statistics_match_the_direct_computation():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 4, n)
    P = rng.dirichlet(np.ones(4) * 0.4, n)
    P[np.arange(n), y] += rng.uniform(0, 0.8, n)
    P /= P.sum(1, keepdims=True)
    boot = S.bootstrap_indices(n, 7, seed=3)
    st = S.bootstrap_stats(P, y, boot, target=0.88, chunk=3)
    for b in range(7):
        ib = boot[b]
        assert abs(st["F1"][b] - f1_score(y[ib], P[ib].argmax(1), average="macro")) < 1e-12
        assert abs(st["ECE"][b] - A.metric_row(P[ib], y[ib])["ECE"]) < 1e-12
        assert abs(st["risk"][b] - A.pooled_target_coverage(P[ib], y[ib], 0.88)["risk"]) < 1e-12


def test_aurc_of_the_own_confidence_is_the_aurc_of_the_paper():
    rng = np.random.default_rng(1)
    n = 500
    y = rng.integers(0, 4, n)
    P = rng.dirichlet(np.ones(4) * 0.5, n)
    P[np.arange(n), y] += rng.uniform(0, 0.5, n)
    P /= P.sum(1, keepdims=True)
    assert abs(S.aurc_of_scores(P.argmax(1), y, P.max(1)) - A.metric_row(P, y)["AURC"]) < 1e-12


def test_gate_alignment_is_zero_for_equal_weights_and_positive_when_the_gate_picks_the_right_experts():
    rng = np.random.default_rng(2)
    M, n = 5, 300
    y = rng.integers(0, 4, n)
    Pc = rng.dirichlet(np.ones(4), (M, n))
    right = (Pc.argmax(2) == y[None, :])
    assert abs(S.gate_alignment(Pc, np.full((n, M), 1 / M), y)) < 1e-12
    W = right.T.astype(float) + 1e-3
    W /= W.sum(1, keepdims=True)
    assert S.gate_alignment(Pc, W, y) > 0.1


def test_verdict_and_decision_rule():
    assert S.verdict(0.1, 0.3, True) == 1 and S.verdict(0.1, 0.3, False) == -1
    assert S.verdict(-0.3, -0.1, True) == -1 and S.verdict(-0.1, 0.2, True) == 0
    fams = ["noise", "blur", "motion", "gamma", "bias", "lowres", "jpeg"]

    def rows(win_families, n_win, n_loss=0):
        r = [dict(family=fams[i % 7], dF1_verdict=0, dRisk_verdict=0) for i in range(21)]
        for i in range(n_win):
            r[i].update(family=win_families[i % len(win_families)], dF1_verdict=1)
        for i in range(n_loss):
            r[20 - i].update(dRisk_verdict=-1)
        return r
    assert S.decision_rule(rows(["noise", "blur", "motion"], 7))["route"] == "A"
    assert S.decision_rule(rows(["noise", "blur", "motion"], 6))["route"] == "B"            # fewer than a third
    assert S.decision_rule(rows(["noise"], 9))["route"] == "B"                              # a single family
    assert S.decision_rule(rows(["noise", "blur", "motion"], 9, n_loss=3))["route"] == "B"  # too many losses
    mixed = rows(["noise", "blur", "motion"], 7)
    mixed[0]["dRisk_verdict"] = -1                                                           # better on F1, worse on risk
    d = S.decision_rule(mixed)
    assert d["mixed"] == 1 and d["wins"] == 6
