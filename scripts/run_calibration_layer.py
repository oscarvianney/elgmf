"""
Calibration layer of the experts: own probabilities, isotonic regression, or the layer chosen on Val-Tune.

Every expert gives ELGMF either the probabilities that its classifier gives by itself ("own": Platt scaling inside
the SVC, neighbour fractions of the KNN, softmax of the MLP) or isotonic probabilities fitted on Val-Calib. In the
experts of the paper (elgmf/experts.py) the layer is chosen, for each expert and each fold, by the log-loss on
Val-Tune. This script compares that design with the two designs it chooses between:

  selected   the layer chosen on Val-Tune for each expert (the experts of the paper)
  isotonic   isotonic regression on the five experts (the design of the first version of the paper)
  own        the probabilities of the five classifiers themselves

For every design, alpha and beta are tuned on Val-Tune by the expected clinical risk and theta by the rule of
run_pipeline.py (the same code: ELGMFFusion.tune and RejectOption.tune_theta); ELGMF and the uniform vote (B1) are
then evaluated on the test images. The three designs share the classifiers, the Grad-CAM focus scores and the
folds, so they differ by the calibration layer only.

    python scripts/run_calibration_layer.py
    python scripts/run_calibration_layer.py --folds 0 1          # quick look

Needs results/predictions/fold*.npz written by scripts/run_pipeline.py. Nothing is retrained.
Writes results/calibration_layer/
  designs.csv            ELGMF and B1 of each design: Macro-F1, ECE, AURC, coverage, selective accuracy and risk
                         (percentages, mean and population standard deviation over the folds), and the selective risk
                         at the coverage that ELGMF of the selected design has in that fold (same coverage for all)
  designs_per_fold.csv   the same, fold by fold, with alpha, beta and theta
  experts_val_tune.csv   log-loss, Brier score and ECE of each expert on Val-Tune, own against isotonic, and the
                         number of folds in which the isotonic layer was chosen
  layer_per_fold.csv     layer chosen for each expert in each fold, with the two log-losses
  saturation.csv         share of the test images for which an expert gives a probability >= 0.999, and the errors
                         it makes at that level, for each layer
"""
import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf.analysis import metric_row
from elgmf.config import ALPHA_VALUES, BETA_VALUES, CLASS_NAMES, COST_MATRIX, MIN_COVERAGE, RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions, selective_at_coverage
from elgmf.experts import compute_calibration_metrics
from elgmf.fusion import ELGMFFusion, RejectOption, build_cost_matrix, uniform_soft_voting

DESIGNS = [  # (name, prefix of the Val-Tune arrays, prefix of the test arrays)
    ("selected", "tune_", "test_"),
    ("isotonic", "iso_tune_", "iso_test_"),
    ("own", "base_tune_", "base_test_"),
]
SATURATED = 0.999


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def ece_of(P, y, n_bins=10):
    """ECE with the same definition as compute_calibration_metrics."""
    return float(compute_calibration_metrics(np.asarray(P, np.float64), np.asarray(y), n_bins)["ECE"])


def evaluate_design(P, prefix_tune, prefix_test, cost_mat):
    """ELGMF and B1 of one design in one fold, tuned on Val-Tune and evaluated on the test images."""
    names = [str(x) for x in P["expert_names"]]
    cnn = [str(x) for x in P["cnn_expert_names"]]
    r0 = float(P["r0"])
    y_tune, y_test = P["y_tune"], P["y_test"]
    pl_tune = [P[prefix_tune + n] for n in names]
    pl_test = [P[prefix_test + n] for n in names]
    f_tune = {n: P["focus_tune_" + n] for n in cnn}
    f_test = {n: P["focus_test_" + n] for n in cnn}

    gate = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0, expert_names=names, cnn_expert_names=cnn)
    alpha, beta = quiet(gate.tune, pl_tune, y_tune, f_tune, ALPHA_VALUES, BETA_VALUES, cost_mat)
    P_el, _ = gate.predict_proba(pl_test, f_test)
    P_el_tune, _ = gate.predict_proba(pl_tune, f_tune)
    reject = RejectOption(cost_matrix=cost_mat, class_names=CLASS_NAMES, min_coverage=MIN_COVERAGE)
    quiet(reject.tune_theta, P_el_tune, y_tune, cost_mat)
    decisions, rejected, _ = reject.decide(P_el)
    accepted = ~rejected
    correct = P_el.argmax(1) == y_test
    P_b1 = uniform_soft_voting(pl_test)
    return dict(alpha=alpha, beta=beta, theta=float(reject.theta), P_ELGMF=P_el, P_B1=P_b1,
                coverage=float(accepted.mean()),
                sel_acc=float(correct[accepted].mean()) if accepted.any() else float("nan"),
                y_test=y_test, decisions=decisions)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds to use (default: all available)")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "calibration_layer"))
    args = ap.parse_args()
    folds = args.folds if args.folds is not None else available_folds()
    if not folds:
        sys.exit("No results/predictions/fold*.npz: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)
    cost_mat = build_cost_matrix(COST_MATRIX, CLASS_NAMES)

    rows, expert_rows, layer_rows, sat_rows = [], [], [], []
    parity = {}
    for k in folds:
        P = load_predictions(k)
        for key in ("iso_tune_" + str(P["expert_names"][0]), "layer_" + str(P["expert_names"][0])):
            if key not in P:
                sys.exit(f"{key} is missing in results/predictions/fold{k}.npz: it was written by an older "
                         f"run_pipeline.py. Run `python scripts/run_pipeline.py` again (the experts are cached).")
        names = [str(x) for x in P["expert_names"]]
        y_tune, y_test = P["y_tune"], P["y_test"]

        # -- the experts: own against isotonic on Val-Tune, the layer chosen, the saturation on the test images
        for n in names:
            own_t, iso_t = P["base_tune_" + n].astype(np.float64), P["iso_tune_" + n].astype(np.float64)
            onehot = np.eye(own_t.shape[1])[y_tune]
            layer_rows.append(dict(fold=k, expert=n, layer=str(P["layer_" + n]),
                                   log_loss_own=float(P["ll_own_" + n]), log_loss_isotonic=float(P["ll_iso_" + n])))
            expert_rows.append(dict(
                fold=k, expert=n, chosen_isotonic=int(str(P["layer_" + n]) == "isotonic"),
                ll_own=compute_calibration_metrics(own_t, y_tune)["NLL"],
                ll_iso=compute_calibration_metrics(iso_t, y_tune)["NLL"],
                brier_own=float(np.mean(np.sum((own_t - onehot) ** 2, 1))),
                brier_iso=float(np.mean(np.sum((iso_t - onehot) ** 2, 1))),
                ece_own=ece_of(own_t, y_tune), ece_iso=ece_of(iso_t, y_tune)))
            for layer, key in (("own", "base_test_"), ("isotonic", "iso_test_")):
                Q = P[key + n].astype(np.float64)
                sat = Q.max(1) >= SATURATED
                wrong = Q.argmax(1) != y_test
                sat_rows.append(dict(fold=k, expert=n, layer=layer, n_test=len(y_test), n_saturated=int(sat.sum()),
                                     n_errors=int(wrong.sum()), n_errors_saturated=int((wrong & sat).sum()),
                                     n_true_class_zero=int((Q[np.arange(len(y_test)), y_test] < 1e-9).sum())))

        # -- the three designs
        res = {name: evaluate_design(P, pt, pe, cost_mat) for name, pt, pe in DESIGNS}
        ref = res["selected"]
        # parity with run_pipeline.py: the selected design is the ELGMF that the pipeline saved
        d = float(np.abs(ref["P_ELGMF"] - P["P_ELGMF"]).max())
        same = (ref["alpha"], ref["beta"]) == (float(P["alpha"]), float(P["beta"])) and abs(ref["theta"] - float(P["theta"])) < 1e-9
        parity[k] = bool(same and d < 1e-6)
        print(f"fold {k}: selected design, parity with the saved ELGMF: max |dP| = {d:.1e}, "
              f"alpha, beta, theta {'identical' if same else 'DIFFERENT'} "
              f"({ref['alpha']:g}, {ref['beta']:g}, {ref['theta']:.2f})")
        for name, _, _ in DESIGNS:
            r = res[name]
            for method in ("ELGMF", "B1 uniform"):
                Pm = r["P_ELGMF"] if method == "ELGMF" else r["P_B1"]
                m = metric_row(Pm, y_test)
                row = dict(fold=k, design=name, method=method,
                           F1=100 * m["F1"], ECE=100 * m["ECE"], AURC=100 * m["AURC"],
                           risk_at_ELGMF_coverage=100 * (1 - selective_at_coverage(Pm, y_test, ref["coverage"])))
                if method == "ELGMF":
                    row.update(alpha=r["alpha"], beta=r["beta"], theta=r["theta"], coverage=100 * r["coverage"],
                               sel_acc=100 * r["sel_acc"], sel_risk=100 * (1 - r["sel_acc"]))
                rows.append(row)

    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(os.path.join(args.out, "designs_per_fold.csv"), index=False)
    cols = ["F1", "ECE", "AURC", "coverage", "sel_acc", "sel_risk", "risk_at_ELGMF_coverage"]
    agg = []
    for (design, method), g in per_fold.groupby(["design", "method"], sort=False):
        row = dict(design=design, method=method, n_folds=len(g))
        for c in cols:
            if c in g and g[c].notna().any():
                row[c + " mean"] = float(g[c].mean())
                row[c + " sd"] = float(g[c].std(ddof=0))
        agg.append(row)
    summary = pd.DataFrame(agg)
    summary.to_csv(os.path.join(args.out, "designs.csv"), index=False)

    ex = pd.DataFrame(expert_rows)
    ex_sum = ex.groupby("expert", sort=False).agg(
        n_folds=("fold", "count"), folds_isotonic_chosen=("chosen_isotonic", "sum"),
        log_loss_own=("ll_own", "mean"), log_loss_isotonic=("ll_iso", "mean"),
        brier_own=("brier_own", "mean"), brier_isotonic=("brier_iso", "mean"),
        ece_own=("ece_own", "mean"), ece_isotonic=("ece_iso", "mean")).reset_index()
    ex_sum.to_csv(os.path.join(args.out, "experts_val_tune.csv"), index=False)
    pd.DataFrame(layer_rows).to_csv(os.path.join(args.out, "layer_per_fold.csv"), index=False)
    sat = pd.DataFrame(sat_rows)
    sat_sum = sat.groupby(["expert", "layer"], sort=False)[
        ["n_test", "n_saturated", "n_errors", "n_errors_saturated", "n_true_class_zero"]].sum().reset_index()
    sat_sum["share_saturated_pct"] = 100 * sat_sum["n_saturated"] / sat_sum["n_test"]
    sat_sum.to_csv(os.path.join(args.out, "saturation.csv"), index=False)

    # -- console report ------------------------------------------------------------------------------------
    print(f"\nExperts on Val-Tune, mean over {len(folds)} fold(s): log-loss, Brier score, ECE (own / isotonic)")
    print(f"{'expert':<18}{'isotonic chosen':>16}{'log-loss':>20}{'Brier':>18}{'ECE %':>16}")
    for _, r in ex_sum.iterrows():
        print(f"{r['expert']:<18}{int(r['folds_isotonic_chosen']):>10} of {int(r['n_folds']):<3}"
              f"{r['log_loss_own']:>10.4f}{r['log_loss_isotonic']:>10.4f}"
              f"{r['brier_own']:>9.4f}{r['brier_isotonic']:>9.4f}"
              f"{100 * r['ece_own']:>8.2f}{100 * r['ece_isotonic']:>8.2f}")
    print("\nTest images, pooled over the folds: probabilities >= 0.999 and the errors made at that level")
    print(f"{'expert':<18}{'layer':<10}{'saturated %':>12}{'errors':>8}{'errors at >=0.999':>19}{'true class at 0':>17}")
    for _, r in sat_sum.iterrows():
        print(f"{r['expert']:<18}{r['layer']:<10}{r['share_saturated_pct']:>12.1f}{int(r['n_errors']):>8}"
              f"{int(r['n_errors_saturated']):>19}{int(r['n_true_class_zero']):>17}")
    print("\nELGMF and B1 by design, mean +- sd over the folds (percentages)")
    print("risk (own cov.) = error rate of the accepted images at the theta of the design;")
    print("risk (same cov.) = same rate when every method keeps the coverage that ELGMF of the selected design has")
    print(f"{'design':<10}{'method':<12}{'Macro-F1':>16}{'ECE':>16}{'AURC':>16}{'coverage':>12}"
          f"{'risk (own cov.)':>18}{'risk (same cov.)':>20}")

    def ms(r, c):
        a, b = r.get(c + " mean"), r.get(c + " sd")
        return "-" if a is None or pd.isna(a) else f"{a:.2f} +- {b:.2f}"

    def mean_only(r, c):
        a = r.get(c + " mean")
        return "-" if a is None or pd.isna(a) else f"{a:.2f}"

    for _, r in summary.iterrows():
        print(f"{r['design']:<10}{r['method']:<12}{ms(r, 'F1'):>16}{ms(r, 'ECE'):>16}{ms(r, 'AURC'):>16}"
              f"{mean_only(r, 'coverage'):>12}{mean_only(r, 'sel_risk'):>18}{ms(r, 'risk_at_ELGMF_coverage'):>20}")
    bad = [k for k, ok in parity.items() if not ok]
    if bad:
        print(f"\nWARNING: in fold(s) {bad} the selected design does not reproduce the ELGMF saved by run_pipeline.py "
              f"(alpha, beta, theta or probabilities differ). Do not use this table before the cause is found.")
    else:
        print(f"\nThe selected design reproduces the ELGMF saved by run_pipeline.py in every fold.")
    print(f"Files written in {args.out}")


if __name__ == "__main__":
    main()
