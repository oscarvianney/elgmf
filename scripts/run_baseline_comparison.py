"""
Baselines and paired tests.

ELGMF is compared with: uniform voting of the uncalibrated classifiers (A1) and of the calibrated experts (A2, which is
B1), the best single expert, stacking, two learned gates (a linear gate trained by cross-entropy on Val-Tune from
the confidences, and from the confidences and the focus scores), and the gates that keep one term (B3: alpha
only, B4: beta only; alpha or beta of ELGMF, or tuned alone). A1, A2, the best single expert and ELGMF are also
given with one temperature fitted on Val-Tune after the fusion (rows "+ T"), which tells how much of a
calibration gain one scalar gives.

ELGMF is then tested against the baselines on the pooled test images (every image is tested once): exact McNemar
test, with the Holm correction over the six main comparisons, and fold by fold (difference of Macro-F1).

    python scripts/run_baseline_comparison.py
    python scripts/run_baseline_comparison.py --folds 0 1          # quick look

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Nothing is retrained.
Writes results/baselines/: summary.csv, per_fold.csv, mcnemar.csv, fold_differences.csv.
All values are percentages, mean and standard deviation over the folds (population standard deviation).
"The selective risk" is the error rate of the images that ELGMF would accept: every method rejects the same
fraction of images (the coverage of ELGMF at its threshold in that fold), the least confident ones.
"""
import argparse
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import analysis as A
from elgmf.config import RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions, mcnemar_exact

# comparisons of the paper's McNemar table (Holm correction over these six)
MAIN_TESTS = ["A2 uniform (calibrated)", "B3 confidence only (alpha of ELGMF)", "B6 stacking",
              "Best single", "Learned gate (S, R of the CNNs)", "A1 uniform (uncalibrated)"]
EXTRA_TESTS = ["B3 confidence only (alpha tuned alone)", "ELGMF, wider grid (alpha, beta <= 20)",
               "ELGMF, focus constant per expert", "Learned gate (S)"]


def holm(p):
    """Holm-Bonferroni step-down adjusted p-values, in the order of p."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * p[i]))
        out[i] = prev
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds to use (default: all available)")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "baselines"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)

    rows, pooled, Y = [], {}, []
    temps = []
    for k in folds:
        F = A.Fold(load_predictions(k))
        par = A.parity_check(F)
        print(f"fold {k}: best single = {F.z['best_single_name']}, alpha = {F.alpha}, beta = {F.beta}, "
              f"theta = {F.theta:.2f}, coverage of ELGMF on the test images = {100 * F.cov:.1f} %, "
              f"parity with the saved probabilities (max difference): {max(par.values()):.1e}")
        Y.append(F.y_t)
        allm = {}
        for name, (Pt, Pv) in A.methods(F).items():
            allm[name] = Pt
            if Pv is not None:
                PtT, T = A.with_temperature(Pv, F.y_v, Pt)
                allm[name + " + T"] = PtT
                temps.append(dict(fold=k, method=name, T=T))
        variants, info = A.gate_variants(F)
        allm.update(variants)
        for name, P in allm.items():
            m = A.metric_row(P, F.y_t)
            m["sel_risk"] = A.deferral(P, F.y_t, F.cov)["sel_risk"]
            rows.append(dict(fold=k, method=name, **m))
            pooled.setdefault(name, []).append(np.asarray(P))
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(args.out, "per_fold.csv"), index=False)
    pd.DataFrame(temps).to_csv(os.path.join(args.out, "temperatures.csv"), index=False)

    # -- summary
    order = list(dict.fromkeys(per_fold["method"]))
    cols = [("F1", "Macro-F1"), ("BA", "Bal. acc."), ("ECE", "ECE"), ("Brier", "Brier"), ("AURC", "AURC"),
            ("sel_risk", "Selective risk")]
    summ = []
    for name in order:
        d = per_fold[per_fold["method"] == name]
        row = {"method": name}
        for key, lab in cols:
            v = d[key].to_numpy() * 100
            row[lab + " mean"], row[lab + " sd"] = float(v.mean()), float(v.std())
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(f"\nTest images, {len(folds)} fold(s), mean +- sd in % (selective risk at the coverage of ELGMF)")
    print(f"{'method':46s} " + " ".join(f"{lab:>16s}" for _, lab in cols))
    for _, r in summ.iterrows():
        print(f"{r['method']:46s} " + " ".join(f"{r[lab + ' mean']:8.2f} +- {r[lab + ' sd']:4.2f}" for _, lab in cols))

    # -- paired tests on the pooled test images
    y = np.concatenate(Y)
    pr = {n: np.concatenate(v).argmax(1) for n, v in pooled.items()}
    ok_el = pr["ELGMF"] == y
    trows = []
    for n in MAIN_TESTS + EXTRA_TESTS:
        if n not in pr:
            continue
        b, c, p = mcnemar_exact(ok_el, pr[n] == y)
        trows.append(dict(against=n, only_ELGMF=b, only_other=c, errors_ELGMF=int((~ok_el).sum()),
                          errors_other=int((pr[n] != y).sum()), p=p, main=n in MAIN_TESTS))
    tdf = pd.DataFrame(trows)
    main_mask = tdf["main"].to_numpy()
    tdf["p_holm"] = np.nan
    tdf.loc[main_mask, "p_holm"] = holm(tdf.loc[main_mask, "p"].to_numpy())
    tdf.to_csv(os.path.join(args.out, "mcnemar.csv"), index=False)
    print(f"\nExact McNemar test, ELGMF against each method, {len(y)} pooled test images "
          f"(Holm correction over the {int(main_mask.sum())} main comparisons)")
    print(f"{'against':46s} {'only ELGMF':>10s} {'only other':>10s} {'errors EL':>10s} {'errors oth':>10s} {'p':>10s} {'p Holm':>10s}")
    for _, r in tdf.iterrows():
        ph = "" if np.isnan(r["p_holm"]) else f"{r['p_holm']:.3g}"
        print(f"{r['against']:46s} {r['only_ELGMF']:10d} {r['only_other']:10d} {r['errors_ELGMF']:10d} "
              f"{r['errors_other']:10d} {r['p']:10.3g} {ph:>10s}")

    # -- fold by fold
    el = per_fold[per_fold["method"] == "ELGMF"].set_index("fold")["F1"]
    drows = []
    for n in MAIN_TESTS + EXTRA_TESTS:
        d = per_fold[per_fold["method"] == n].set_index("fold")["F1"]
        if len(d) == 0:
            continue
        diff = (el - d) * 100
        drows.append(dict(against=n, mean_diff=float(diff.mean()),
                          **{f"fold{k}": float(v) for k, v in diff.items()}, folds_ELGMF_better=int((diff > 0).sum())))
    pd.DataFrame(drows).to_csv(os.path.join(args.out, "fold_differences.csv"), index=False)
    print("\nMacro-F1 of ELGMF minus the method, in points, per fold")
    for r in drows:
        print(f"{r['against']:46s} mean {r['mean_diff']:+5.2f} | "
              + " ".join(f"{v:+.2f}" for k, v in r.items() if k.startswith("fold") and k != "folds_ELGMF_better")
              + f" | ELGMF better in {r['folds_ELGMF_better']} of {len(folds)} folds")
    print(f"\nFiles written in {args.out}")


if __name__ == "__main__":
    main()
