"""
Compare the deep-ensemble baseline (B7) with ELGMF and the other fusion baselines, fold by fold.

Needs
    results/predictions/fold*.npz        (written by scripts/run_pipeline.py)
    results/deep_ensemble/<backbone>/fold*_member*.npz   (written by scripts/run_deep_ensemble.py)

Usage
    python scripts/analyze_deep_ensemble.py --backbone efficientnet_b0 --members 3

For each fold it reports, on the same test images:
    ELGMF, B1 (uniform voting of the five experts), A1 (no calibration), the best single expert,
    B7 with 1..M members (raw softmax average), B7 + T (one temperature fitted on Val-Tune after the
    averaging, like ELGMF + T) and ELGMF + T.
Columns: Macro-F1, balanced accuracy, ECE, Brier, NLL, and the accuracy on the accepted images when each
method keeps the same fraction of images as ELGMF does at its threshold in that fold (matched coverage).
Paired tests: per-fold paired t-test on Macro-F1 and an exact McNemar test on the pooled test images.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import ttest_rel

from elgmf.config import RESULT_DIR, CNN_BACKBONES
from elgmf.evalutils import (load_predictions, available_folds, metrics, fit_temperature, apply_temperature,
                             selective_at_coverage, mcnemar_exact, mean_std)

HEAD_DIR = os.path.join(RESULT_DIR, "head_vs_svm")
COLS = [("Macro_F1", "Macro-F1 (%)", 100), ("Balanced_Accuracy", "Bal. acc. (%)", 100), ("ECE", "ECE (%)", 100),
        ("Brier", "Brier", 1), ("NLL", "NLL", 1), ("SelAcc", "Acc. at matched coverage (%)", 100)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="efficientnet_b0")
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--dir", default=os.path.join(RESULT_DIR, "deep_ensemble"))
    a = ap.parse_args()

    folds = a.folds if a.folds is not None else available_folds()
    mdir = os.path.join(a.dir, a.backbone)
    rows, correct = defaultdict(list), defaultdict(list)
    heads_ok = all(os.path.isfile(os.path.join(HEAD_DIR, f"head_{b}_{sp}_fold{k}.npz"))
                   for k in folds for b in CNN_BACKBONES for sp in ("test", "val_tune"))
    if not heads_ok:
        print("(row '3 CNN heads averaged' skipped: run scripts/run_head_svm_agreement.py on the same folds first)")
    ref_methods = ["ELGMF", "ELGMF + T", "B1 uniform (5 experts)", "A1 no calibration", "Best single expert"]
    for k in folds:
        P = load_predictions(k)
        y, y_tune = P["y_test"], P["y_tune"]
        mem = []
        for m in range(a.members):
            f = os.path.join(mdir, f"fold{k}_member{m}.npz")
            if not os.path.isfile(f):
                raise SystemExit(f"Missing {f}. Run scripts/run_deep_ensemble.py for fold {k}, member {m}.")
            z = np.load(f)
            assert np.array_equal(z["idx_test"], P["idx_test"]), "the members and the predictions use different folds"
            mem.append(z)
        cov = float(np.mean(P["decisions"] != -1))            # coverage of ELGMF at its threshold
        meth = {"ELGMF": P["P_ELGMF"],
                "ELGMF + T": apply_temperature(P["P_ELGMF"], fit_temperature(P["P_ELGMF_tune"], y_tune)),
                "B1 uniform (5 experts)": P["P_B1_Uniform"], "A1 no calibration": P["P_A1_no_calib"],
                "Best single expert": P["P_Best_Single"]}
        # Heads of the three fine-tuned CNNs of ELGMF, averaged (no extra training): available after
        # scripts/run_head_svm_agreement.py has written results/head_vs_svm/head_*.npz
        if heads_ok:
            Ht = np.mean([np.load(os.path.join(HEAD_DIR, f"head_{b}_test_fold{k}.npz"))["probs"] for b in CNN_BACKBONES], axis=0)
            Hv = np.mean([np.load(os.path.join(HEAD_DIR, f"head_{b}_val_tune_fold{k}.npz"))["probs"] for b in CNN_BACKBONES], axis=0)
            meth["3 CNN heads averaged"] = Ht
            meth["3 CNN heads averaged + T"] = apply_temperature(Ht, fit_temperature(Hv, y_tune))
        for m_ in range(1, a.members + 1):
            Pt = np.mean([z["probs_test"] for z in mem[:m_]], axis=0)
            Pv = np.mean([z["probs_val_tune"] for z in mem[:m_]], axis=0)
            meth[f"B7 deep ensemble, M={m_}"] = Pt
            meth[f"B7 + T, M={m_}"] = apply_temperature(Pt, fit_temperature(Pv, y_tune))
        for name, Pm in meth.items():
            r = metrics(Pm, y)
            r["SelAcc"] = selective_at_coverage(Pm, y, cov)
            r["fold"] = k
            r["coverage_matched"] = cov
            rows[name].append(r)
            correct[name].append(Pm.argmax(1) == y)
        print(f"fold {k}: ELGMF F1 {rows['ELGMF'][-1]['Macro_F1']*100:.2f} | "
              f"B7 (M={a.members}) F1 {rows[f'B7 deep ensemble, M={a.members}'][-1]['Macro_F1']*100:.2f} | coverage {cov*100:.1f}%")

    names = ref_methods + [n for n in rows if n not in ref_methods]
    os.makedirs(a.dir, exist_ok=True)
    tag = f"{a.backbone}_M{a.members}"
    with open(os.path.join(a.dir, f"{tag}_per_fold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "fold"] + [c[0] for c in COLS] + ["coverage_matched"])
        for n in names:
            for r in rows[n]:
                w.writerow([n, r["fold"]] + [f"{r[c[0]]:.6f}" for c in COLS] + [f"{r['coverage_matched']:.4f}"])
    print(f"\nMean over {len(folds)} folds (± std across folds)\n")
    hdr = f"{'method':<28}" + "".join(f"{c[1]:>30}" for c in COLS)
    print(hdr)
    out_rows = []
    for n in names:
        cells, rec = [], {"method": n}
        for key, label, scale in COLS:
            mu, sd = mean_std([r[key] for r in rows[n]], scale)
            cells.append(f"{mu:.2f} ± {sd:.2f}" if scale == 100 else f"{mu:.4f} ± {sd:.4f}")
            rec[key + "_mean"], rec[key + "_std"] = mu, sd
        out_rows.append(rec)
        print(f"{n:<28}" + "".join(f"{c:>30}" for c in cells))
    with open(os.path.join(a.dir, f"{tag}_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # paired comparison ELGMF versus B7 (M = last)
    tests = {}
    b7 = f"B7 deep ensemble, M={a.members}"
    b7t = f"B7 + T, M={a.members}"
    print("\nPaired comparisons with ELGMF (positive = ELGMF higher)")
    extra = [n for n in ("3 CNN heads averaged", "3 CNN heads averaged + T") if n in rows]
    for other in (b7, b7t, *extra, "B1 uniform (5 experts)", "A1 no calibration"):
        d = np.array([r1["Macro_F1"] - r2["Macro_F1"] for r1, r2 in zip(rows["ELGMF"], rows[other])]) * 100
        p_t = float(ttest_rel([r["Macro_F1"] for r in rows["ELGMF"]], [r["Macro_F1"] for r in rows[other]]).pvalue) \
            if len(d) > 1 else float("nan")
        ca, cb = np.concatenate(correct["ELGMF"]), np.concatenate(correct[other])
        b, c, p_m = mcnemar_exact(ca, cb)
        tests[other] = dict(delta_f1_mean=float(d.mean()), folds_elgmf_higher=int((d > 0).sum()), n_folds=len(d),
                            paired_t_p=p_t, mcnemar_b_elgmf_right_other_wrong=b, mcnemar_c_elgmf_wrong_other_right=c,
                            mcnemar_p=p_m, n_images=int(len(ca)))
        print(f"  vs {other:<28} dF1 {d.mean():+.2f} pts, ELGMF higher in {int((d>0).sum())}/{len(d)} folds, "
              f"paired t p={p_t:.3g}; McNemar b={b} c={c} p={p_m:.3g} (n={len(ca)})")
    with open(os.path.join(a.dir, f"{tag}_tests.json"), "w") as f:
        json.dump(tests, f, indent=1)
    print(f"\nFiles written in {a.dir}: {tag}_summary.csv, {tag}_per_fold.csv, {tag}_tests.json")


if __name__ == "__main__":
    main()
