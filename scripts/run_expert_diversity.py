"""
Diversity of the five experts (Fig. 2 of the paper) and focus scores by outcome (Fig. 13).

On the pooled test images of the folds, with the calibrated experts that the fusion uses:

  (a) Pearson correlation between the binary error indicators of two experts.
  (b) Complementarity score of a pair: 1 - (number of images misclassified by both) / (number of errors of the
      more accurate expert of the pair), that is the share of the errors of the more accurate expert that the
      other expert does not make.
  (c) Error rate of each expert at full coverage.
  Fig. 13: for each CNN expert, the focus score R_i of the images that the expert classifies correctly and of the
      images that it misclassifies (medians, point-biserial correlation with correctness).
  (d) Agreement of the experts and rejection by ELGMF: for the images on which the five experts predict the same class,
      the images on which they do not, and the images on which the three CNN experts do not, the number of images,
      the rejection rate at theta* and the number of errors of ELGMF.

    python scripts/run_expert_diversity.py

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Nothing is retrained; it takes a few seconds.
Writes results/diversity/: error_correlation.csv, complementarity.csv, error_rates.csv, focus_by_outcome.csv,
agreement_vs_rejection.csv.
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats

from elgmf import analysis as A
from elgmf.config import RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions

SHORT = {"lbp_knn": "E1", "glcm_mlp": "E2", "mobilenet_svm": "E3", "efficientnet_svm": "E4", "squeezenet_svm": "E5"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "diversity"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)

    err, rr, names, pr, acc, el_err, conf = [], [], None, [], [], [], []
    for k in folds:
        F = A.Fold(load_predictions(k))
        names = F.names
        err.append((F.Pc_t.argmax(2) != F.y_t[None, :]).astype(int))      # (M, n_test)
        rr.append(F.R_t)
        pr.append(F.Pc_t.argmax(2))                                        # class predicted by each expert
        conf.append(F.P_el_t.max(1))
        acc.append(F.P_el_t.max(1) >= F.theta)                             # accepted by ELGMF
        el_err.append(F.P_el_t.argmax(1) != F.y_t)
    err = np.concatenate(err, axis=1)
    R = np.concatenate(rr, axis=1)
    pr = np.concatenate(pr, axis=1)
    acc, el_err, conf = np.concatenate(acc), np.concatenate(el_err), np.concatenate(conf)
    M, n = err.shape
    tags = [SHORT.get(nm, nm) for nm in names]
    print(f"{n} pooled test images, {len(folds)} fold(s); experts: " + ", ".join(f"{t} = {nm}" for t, nm in zip(tags, names)))

    # (a) error correlation, (b) complementarity
    corr = np.corrcoef(err)
    comp = np.zeros((M, M))
    for i, j in itertools.combinations(range(M), 2):
        both = int(np.sum((err[i] == 1) & (err[j] == 1)))
        comp[i, j] = comp[j, i] = 1.0 - both / max(1, min(int(err[i].sum()), int(err[j].sum())))
    pd.DataFrame(corr, index=tags, columns=tags).to_csv(os.path.join(args.out, "error_correlation.csv"))
    pd.DataFrame(comp, index=tags, columns=tags).to_csv(os.path.join(args.out, "complementarity.csv"))
    print("\n(a) Pearson correlation of the error indicators")
    print(pd.DataFrame(corr, index=tags, columns=tags).round(3).to_string())
    print("\n(b) complementarity score (share of the errors of the more accurate expert of the pair that the other does not make)")
    print(pd.DataFrame(comp, index=tags, columns=tags).round(3).to_string())

    # (c) error rates
    rates = pd.DataFrame({"expert": tags, "name": names, "errors": err.sum(1), "error_rate_percent": 100 * err.mean(1)})
    rates.to_csv(os.path.join(args.out, "error_rates.csv"), index=False)
    print("\n(c) error rate of each expert at full coverage (%)")
    print(rates.round(2).to_string(index=False))

    # Fig. 13: focus score by outcome, CNN experts only (the handcrafted experts have a constant R)
    rows = []
    cnn_idx = [names.index(nm) for nm in A.Fold(load_predictions(folds[0])).cnn]
    for i in cnn_idx:
        good, bad = R[i][err[i] == 0], R[i][err[i] == 1]
        r_pb, p = stats.pointbiserialr(1 - err[i], R[i])
        rows.append(dict(expert=tags[i], n_correct=len(good), n_incorrect=len(bad), median_R_correct=float(np.median(good)),
                         median_R_incorrect=float(np.median(bad)), r_pointbiserial=float(r_pb), p_value=float(p)))
    fo = pd.DataFrame(rows)
    fo.to_csv(os.path.join(args.out, "focus_by_outcome.csv"), index=False)
    print("\nFocus score R_i by outcome (Fig. 13); r = point-biserial correlation of R_i with correctness")
    print(fo.round(4).to_string(index=False))

    # (d) agreement of the experts and rejection by ELGMF
    cnn_pr = pr[cnn_idx]
    all_agree = (pr == pr[0][None, :]).all(0)
    cnn_agree = (cnn_pr == cnn_pr[0][None, :]).all(0)
    groups = [("all five experts predict the same class", all_agree),
              ("the five experts do not all agree", ~all_agree),
              ("the three CNN experts do not all agree", ~cnn_agree)]
    rows = []
    for lab, m in groups:
        rows.append(dict(group=lab, n_images=int(m.sum()), share_of_images_percent=100 * float(m.mean()),
                         rejected=int((~acc[m]).sum()), rejection_rate_percent=100 * float((~acc[m]).mean()),
                         mean_fused_confidence=float(conf[m].mean()), elgmf_errors=int(el_err[m].sum())))
    ag = pd.DataFrame(rows)
    ag.to_csv(os.path.join(args.out, "agreement_vs_rejection.csv"), index=False)
    n_rej = int((~acc).sum())
    print(f"\n(d) agreement of the experts and rejection by ELGMF ({n} pooled test images, {n_rej} rejected)")
    print(ag.round(3).to_string(index=False))
    print(f"    rejected images on which all five experts agree: {int((~acc & all_agree).sum())} of {n_rej} "
          f"({100 * float((~acc & all_agree).sum()) / n_rej:.1f}%)")
    print(f"\nFiles written in {args.out}")


if __name__ == "__main__":
    main()
