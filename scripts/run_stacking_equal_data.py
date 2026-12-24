"""
Stacking (B6) fitted on the same images that tune ELGMF (nothing is retrained except the logistic regression).

B6 of the main comparison is a logistic regression fitted on the probabilities of the five experts on Val-Calib and
Val-Tune (1,124 images on average per fold). ELGMF tunes alpha, beta and theta on Val-Tune alone (562 images). This
script fits the same meta-classifier (elgmf.fusion.stacking_fusion, same settings) on Val-Tune alone, so that both
methods use the same labelled images once the experts are fitted, and compares the result with B6 of the main table
and with ELGMF: macro-F1, ECE and AURC (mean and standard deviation over the folds), number of errors, and the exact
McNemar test against ELGMF on the pooled test images.

    python scripts/run_stacking_equal_data.py

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Writes results/baselines/stacking_equal_data.csv.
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
from elgmf.fusion import stacking_fusion


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "baselines", "stacking_equal_data.csv"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")

    names = ["ELGMF", "B6 stacking (Val-Calib + Val-Tune, main table)", "B6 stacking (Val-Tune only)"]
    rows, pooled, Y = [], {n: [] for n in names}, []
    for k in folds:
        F = A.Fold(load_predictions(k))
        P_tune_only, _ = stacking_fusion([p for p in F.Pc_v], F.y_v, [p for p in F.Pc_v], F.y_v,
                                         [p for p in F.Pc_t], clf_type="lr")
        P = {names[0]: F.P_el_t, names[1]: np.asarray(F.z["P_B6_Stacking"], np.float64),
             names[2]: np.asarray(P_tune_only, np.float64)}
        Y.append(F.y_t)
        for n in names:
            m = A.metric_row(P[n], F.y_t)
            rows.append(dict(fold=k, method=n, F1=m["F1"], ECE=m["ECE"], AURC=m["AURC"]))
            pooled[n].append(P[n])
    df = pd.DataFrame(rows)
    y = np.concatenate(Y)
    ok_el = np.vstack(pooled[names[0]]).argmax(1) == y

    out = []
    print(f"Test images, {len(folds)} fold(s), mean +- sd over the folds in %; errors and McNemar on the {len(y)} pooled images")
    print(f"  {'method':48s} {'Macro-F1':>14s} {'ECE':>14s} {'AURC':>14s} {'errors':>7s} {'only ELGMF right':>17s} "
          f"{'only other right':>17s} {'McNemar p':>10s}")
    for n in names:
        d = df[df["method"] == n]
        v = {c: (100 * d[c].mean(), 100 * d[c].std(ddof=0)) for c in ("F1", "ECE", "AURC")}
        ok = np.vstack(pooled[n]).argmax(1) == y
        b, c, p = mcnemar_exact(ok_el, ok) if n != names[0] else (None, None, None)
        out.append(dict(method=n, F1_mean=v["F1"][0], F1_sd=v["F1"][1], ECE_mean=v["ECE"][0], ECE_sd=v["ECE"][1],
                        AURC_mean=v["AURC"][0], AURC_sd=v["AURC"][1], errors=int((~ok).sum()),
                        only_ELGMF_right=b, only_other_right=c, mcnemar_p=p))
        tail = "" if b is None else f"{b:17d} {c:17d} {p:10.4f}"
        print(f"  {n:48s} {v['F1'][0]:7.2f} +- {v['F1'][1]:4.2f} {v['ECE'][0]:7.2f} +- {v['ECE'][1]:4.2f} "
              f"{v['AURC'][0]:7.2f} +- {v['AURC'][1]:4.2f} {int((~ok).sum()):7d} {tail}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(out).to_csv(args.out, index=False)
    print(f"\nWritten: {args.out}")


if __name__ == "__main__":
    main()
