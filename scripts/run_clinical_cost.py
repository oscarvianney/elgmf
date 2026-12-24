"""
Clinical cost of the decisions of every method (nothing is retrained).

The cost matrix of the paper (config.COST_MATRIX: a tumour predicted 'notumor' costs 6, a 'notumor' image predicted as
a tumour costs 3, a confusion between two tumour types costs 1) is applied to the predictions saved in
results/predictions/fold*.npz.

  1. All the test images, no rejection: errors by kind (tumour -> no tumor, no tumor -> tumour, between two tumour
     types), total clinical cost, mean cost per image.
  2. Pooled test images, every method accepting the same share of the images as ELGMF does at its own thresholds (rounded
     to three decimals, or --target-coverage): the threshold of a method is the confidence of its int(coverage * N)-th most
     confident image, as in scripts/run_selective_analyses.py (section 3). For the accepted images: errors, tumour ->
     no tumor errors, total cost of the accepted decisions and mean cost per accepted image.

    python scripts/run_clinical_cost.py
    python scripts/run_clinical_cost.py --target-coverage 0.90

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Writes results/clinical_cost.csv.
"""
import argparse
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import analysis as A
from elgmf.config import CLASS_NAMES, COST_MATRIX, RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions

NOTUMOR = CLASS_NAMES.index("notumor")


def cost_matrix():
    """C[y, c]: cost of predicting class c when the true class is y (rows and columns in the order of CLASS_NAMES)."""
    return np.array([COST_MATRIX[name] for name in CLASS_NAMES], dtype=float)


def describe(P, y, C, accept=None):
    """Errors by kind and clinical cost of the decisions of P on the images selected by `accept` (all by default)."""
    if accept is None:
        accept = np.ones(len(y), bool)
    pred = P.argmax(1)
    yy, pp = y[accept], pred[accept]
    t2n = int(np.sum((yy != NOTUMOR) & (pp == NOTUMOR)))
    n2t = int(np.sum((yy == NOTUMOR) & (pp != NOTUMOR)))
    err = int(np.sum(pp != yy))
    cost = float(C[yy, pp].sum())
    return dict(n=int(accept.sum()), errors=err, tumour_to_notumor=t2n, notumor_to_tumour=n2t,
                between_tumours=err - t2n - n2t, cost=cost, cost_per_image=cost / max(1, int(accept.sum())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--target-coverage", type=float, default=None,
                    help="pooled coverage of the comparison (default: pooled coverage of ELGMF, rounded to 3 decimals)")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "clinical_cost.csv"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")

    C = cost_matrix()
    pooled, Y, n_acc_elgmf = {}, [], 0
    for k in folds:
        F = A.Fold(load_predictions(k))
        Y.append(F.y_t)
        n_acc_elgmf += int((F.P_el_t.max(1) >= F.theta).sum())
        for name, (Pt, _) in A.methods(F).items():
            pooled.setdefault(name, []).append(np.asarray(Pt))
    y = np.concatenate(Y)
    pooled_cov = n_acc_elgmf / len(y)
    target = args.target_coverage if args.target_coverage is not None else round(pooled_cov, 3)

    rows = []
    for name, v in pooled.items():
        P = np.vstack(v)
        every = describe(P, y, C)
        th = A.pooled_target_coverage(P, y, target)["theta"]
        acc = P.max(1) >= th
        kept = describe(P, y, C, acc)
        rows.append(dict(method=name,
                         errors=every["errors"], tumour_to_notumor=every["tumour_to_notumor"],
                         notumor_to_tumour=every["notumor_to_tumour"], between_tumours=every["between_tumours"],
                         cost_all=every["cost"], cost_per_image=every["cost_per_image"],
                         matched_cov=kept["n"] / len(y), accepted=kept["n"], accepted_errors=kept["errors"],
                         accepted_tumour_to_notumor=kept["tumour_to_notumor"], accepted_cost=kept["cost"],
                         cost_per_accepted=kept["cost_per_image"]))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"Clinical cost matrix (rows: true class, columns: predicted), order {list(CLASS_NAMES)}")
    print(C.astype(int))
    print(f"\nPooled test images, N = {len(y)} ({len(folds)} fold(s))\n")
    print("1. All the images, no rejection")
    print(f"  {'method':40s} {'errors':>6s} {'T->N':>5s} {'N->T':>5s} {'T<->T':>6s} {'cost':>6s} {'cost/image':>10s}")
    for _, r in df.iterrows():
        print(f"  {r['method']:40s} {r['errors']:6d} {r['tumour_to_notumor']:5d} {r['notumor_to_tumour']:5d} "
              f"{r['between_tumours']:6d} {r['cost_all']:6.0f} {r['cost_per_image']:10.5f}")
    print(f"\n2. Accepted images at the pooled coverage of ELGMF ({100 * target:.1f} %; "
          f"pooled coverage at its own thresholds {100 * pooled_cov:.2f} %)")
    print(f"  {'method':40s} {'cov':>6s} {'accepted':>8s} {'errors':>6s} {'T->N':>5s} {'cost':>6s} {'cost/accepted':>13s}")
    for _, r in df.iterrows():
        print(f"  {r['method']:40s} {r['matched_cov']:6.4f} {r['accepted']:8d} {r['accepted_errors']:6d} "
              f"{r['accepted_tumour_to_notumor']:5d} {r['accepted_cost']:6.0f} {r['cost_per_accepted']:13.5f}")
    print(f"\nWritten: {args.out}")


if __name__ == "__main__":
    main()
