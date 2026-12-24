"""
ELGMF - exploratory diagnostics of the stress test (scripts/analyze_stress_gate.py).

These analyses were written after the results of the stress test had been seen, to read them. None of them enters the
decision rule of elgmf/stress.py, and they must be reported as exploratory.

    focus_variance_share      share of the variance of the gate logit of the CNN experts that comes from the focus term
    pair_concordance          among the pairs of experts in which one is right and the other wrong on the same image, the
                              share of pairs in which the right one has the higher score (confidence, focus or gate logit)
    expert_behaviour          share of the most predicted class, mean confidence and accuracy of the confident predictions
                              of one expert on a set of images
    cnn_gate_probabilities    mixture of the three CNN experts with the gate of ELGMF (the two handcrafted experts removed)
    diagnose                  all of the above for one condition, plus the paired comparison of ELGMF with its CNN-only version

Notation as in elgmf/analysis.py: M experts, N images, C classes, P (M, N, C) calibrated probabilities, R (M, N) focus
scores (the constant r0 for the two handcrafted experts), alpha and beta the gate parameters of the fold.
"""
import numpy as np
from sklearn.metrics import f1_score

from elgmf import analysis as A
from elgmf import stress as S


def focus_variance_share(a_s, b_r):
    """a_s, b_r: (K, N) arrays with alpha * S and beta * R of the K CNN experts on N pooled images (alpha and beta of the
    fold of each image). Variances are taken over the images and averaged over the experts; the covariance of the two terms
    is ignored, so the share is that of the summed variances. Returns (share of the focus term, std of alpha * S, std of
    beta * R)."""
    va = float(np.mean(np.var(a_s, axis=1)))
    vr = float(np.mean(np.var(b_r, axis=1)))
    return vr / (va + vr), float(np.sqrt(va)), float(np.sqrt(vr))


def pair_concordance(correct, score):
    """correct: (K, N) booleans, True when expert k is right on image n. score: (K, N) values to compare.
    Over the ordered pairs of experts (a, b) and the images where a is right and b is wrong, returns the share of cases in
    which score[a] > score[b] (a tie counts one half) and the number of cases. 0.5 means that the score does not tell the
    right expert from the wrong one."""
    correct = np.asarray(correct, bool)
    score = np.asarray(score, float)
    hits, n = 0.0, 0
    for a in range(correct.shape[0]):
        for b in range(correct.shape[0]):
            if a == b:
                continue
            sel = correct[a] & ~correct[b]
            n += int(sel.sum())
            hits += float((score[a][sel] > score[b][sel]).sum()) + 0.5 * float((score[a][sel] == score[b][sel]).sum())
    return (hits / n if n else float("nan")), n


def expert_behaviour(P, y, conf_threshold=0.9):
    """What one expert does on a set of images: P (N, C), y (N,)."""
    pred, conf = P.argmax(1), P.max(1)
    hi = conf >= conf_threshold
    return dict(top_class_share=float(np.bincount(pred, minlength=P.shape[1]).max() / len(pred)),
                mean_conf=float(conf.mean()), share_conf_hi=float(hi.mean()),
                acc_conf_hi=float((pred[hi] == y[hi]).mean()) if hi.any() else float("nan"),
                n_conf_hi=int(hi.sum()), macro_f1=float(f1_score(y, pred, average="macro")))


def cnn_gate_probabilities(F, Pc, R):
    """Mixture of the CNN experts of the fold F with the gate of ELGMF (alpha, beta of the fold), the handcrafted experts
    being removed. Pc (M, N, C) and R (M, N) hold all the experts; the gate is computed on the CNN experts only."""
    ci = F.cnn_idx
    return A.mix(Pc[ci], A.gate_weights(Pc.max(2)[ci], R[ci], F.alpha, F.beta))


def elgmf_probabilities(F, Pc, R):
    return A.mix(Pc, A.gate_weights(Pc.max(2), R, F.alpha, F.beta))


def diagnose(Fs, data, boot_idx=None, target=S.TARGET_COVERAGE):
    """Fs: the analysis.Fold of every fold. data: per fold, (Pc (M, N, C), y (N,), R (M, N)) of the condition, with the
    focus scores that were observed on the images of the condition. boot_idx: bootstrap resamples of the pooled images
    (stress.bootstrap_indices) or None.
    Returns (row, behaviour): row is a dict with the condition-level quantities, behaviour a list of dicts, one per expert."""
    names = Fs[0].names
    cnn_idx = Fs[0].cnn_idx
    y = np.concatenate([d[1] for d in data])
    Pc = np.concatenate([d[0] for d in data], axis=1)
    R = np.concatenate([d[2] for d in data], axis=1)
    alpha = np.concatenate([np.full(len(d[1]), F.alpha) for F, d in zip(Fs, data)])
    beta = np.concatenate([np.full(len(d[1]), F.beta) for F, d in zip(Fs, data)])
    Sx = Pc.max(2)

    share, std_a, std_b = focus_variance_share(alpha[None, :] * Sx[cnn_idx], beta[None, :] * R[cnn_idx])
    correct = np.stack([Pc[m].argmax(1) == y for m in cnn_idx])
    gate = alpha[None, :] * Sx[cnn_idx] + beta[None, :] * R[cnn_idx]
    conc = {k: pair_concordance(correct, v) for k, v in (("conf", Sx[cnn_idx]), ("focus", R[cnn_idx]), ("gate", gate))}
    row = dict(n_images=len(y), focus_share=100 * share, std_alphaS=std_a, std_betaR=std_b, pairs=conc["conf"][1],
               conc_conf=100 * conc["conf"][0], conc_focus=100 * conc["focus"][0], conc_gate=100 * conc["gate"][0])

    P5 = [elgmf_probabilities(F, d[0], d[2]) for F, d in zip(Fs, data)]
    P3 = [cnn_gate_probabilities(F, d[0], d[2]) for F, d in zip(Fs, data)]
    for tag, Pl in (("elgmf5", P5), ("cnn3", P3)):
        f1 = np.mean([100 * f1_score(d[1], p.argmax(1), average="macro") for p, d in zip(Pl, data)])
        risk = 100 * S.pooled_selective(np.vstack(Pl), y, target)["risk"]
        row[tag + "_f1"], row[tag + "_risk"] = float(f1), float(risk)
    row["d_f1"] = row["cnn3_f1"] - row["elgmf5_f1"]
    row["d_risk"] = row["cnn3_risk"] - row["elgmf5_risk"]
    if boot_idx is not None:
        s3, s5 = (S.bootstrap_stats(np.vstack(Pl), y, boot_idx, target) for Pl in (P3, P5))
        d1, d2 = 100 * (s3["F1"] - s5["F1"]), 100 * (s3["risk"] - s5["risk"])
        (row["d_f1_lo"], row["d_f1_hi"]), (row["d_risk_lo"], row["d_risk_hi"]) = S.ci(d1), S.ci(d2)
        row["d_f1_verdict"] = S.verdict(row["d_f1_lo"], row["d_f1_hi"], True)
        row["d_risk_verdict"] = S.verdict(row["d_risk_lo"], row["d_risk_hi"], False)

    behaviour = [dict(expert=n, **expert_behaviour(Pc[m], y)) for m, n in enumerate(names)]
    return row, behaviour


def classify_condition(f1_verdict, risk_verdict):
    """'win' when the first method is better on macro-F1 or on the selective risk and worse on neither, 'loss' in the
    reverse case, 'mixed' when it is better on one and worse on the other, 'tie' otherwise (verdicts of stress.verdict)."""
    hi, lo = max(f1_verdict, risk_verdict), min(f1_verdict, risk_verdict)
    if hi > 0 and lo >= 0:
        return "win"
    if lo < 0 and hi <= 0:
        return "loss"
    if hi > 0 and lo < 0:
        return "mixed"
    return "tie"


def focus_rule(rows):
    """Secondary rule, written before any degraded Grad-CAM focus score had been computed: does the observed focus help?
    rows: one dict per degraded condition with keys family, dF1_verdict and dRisk_verdict for ELGMF (observed focus) against
    ELGMF (focus fixed to its clean mean), verdicts as in stress.verdict.
        helps  wins in at least 3 conditions, in at least 2 families, and at most 1 loss
        hurts  losses in at least 3 conditions and more losses than wins
        none   otherwise
    Returns dict(wins, losses, mixed, ties, families_with_a_win, verdict)."""
    cls = [classify_condition(r["dF1_verdict"], r["dRisk_verdict"]) for r in rows]
    wins = [r for r, c in zip(rows, cls) if c == "win"]
    losses = cls.count("loss")
    fams = sorted({r["family"] for r in wins})
    helps = len(wins) >= 3 and len(fams) >= 2 and losses <= 1
    hurts = losses >= 3 and losses > len(wins)
    return dict(wins=len(wins), losses=losses, mixed=cls.count("mixed"), ties=cls.count("tie"), families_with_a_win=fams,
                verdict="helps" if helps else ("hurts" if hurts else "none"))
