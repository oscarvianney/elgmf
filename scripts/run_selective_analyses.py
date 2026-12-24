"""
Selective prediction: how the threshold behaves, and how the methods reject at equal coverage.

  1. Threshold sweep. For each threshold of the grid (14 values from 0.30 to 0.95), the coverage, the error of the
     accepted images and the mean model risk rho (the criterion of RejectOption.tune_theta) of ELGMF on Val-Tune
     and on the test images. The threshold selected in each fold, the one given by the rule recomputed here
     (smallest rho among the thresholds whose Val-Tune coverage is at least 70 %) and the largest feasible threshold.
  2. Rejection at equal coverage, fold by fold. Every method rejects the same fraction of the test images as ELGMF in
     that fold (coverage of ELGMF at its threshold), the least confident images first. For each method: number of
     rejected images, share of the rejected images that are errors, share of all the errors that are rejected, error
     rate of the accepted images, tumour images accepted as 'no tumor', no-tumor images rejected.
  3. The same on the pooled test images of the folds, at the pooled coverage of ELGMF rounded to three decimals
     (or --target-coverage): one threshold per method, taken on the pooled confidences.
  4. Selective risk of every method at 50 coverage levels (50 % to 99 %) on the pooled test images, and the
     comparison with ELGMF level by level (risk-coverage figure of the paper). When images share the same
     confidence, the value is the expected risk under a random order of those images.

    python scripts/run_selective_analyses.py
    python scripts/run_selective_analyses.py --target-coverage 0.90          # another pooled coverage

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Nothing is retrained.
Writes results/selective/: theta_sweep.csv, theta_rule.csv, equal_coverage_per_fold.csv, equal_coverage.csv,
equal_coverage_pooled.csv, risk_by_coverage.csv, and figures/risk_coverage_pooled.png and .pdf.
"""
import argparse
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import analysis as A
from elgmf.config import FIG_DIR, MIN_COVERAGE, RESULT_DIR, THETA_VALUES
from elgmf.evalutils import available_folds, load_predictions


CURVES_IN_FIGURE = [  # (method, label, colour, line style, width)
    ("ELGMF", "ELGMF", "#1b3a57", "-", 2.2),
    ("A1 uniform (uncalibrated)", "A1 (uncalibrated)", "#2a8f7f", "-", 1.3),
    ("Best single", "Best Single ($E_4$)", "#d6454f", "--", 1.3),
    ("B6 stacking", "B6 Stacking", "#8e5bb0", "--", 1.3),
    ("B3 confidence only (alpha of ELGMF)", "B3 Confidence-Only", "#e08a1e", "-.", 1.3),
    ("A2 uniform (calibrated)", "B1 Uniform", "#9aa5a6", ":", 1.6),
    ("B0 hard voting", "B0 Hard Voting", "#555555", ":", 1.6),
]


def plot_risk_coverage(curves, levels, operating_point, out_dir):
    """Two panels: the whole range, and the zoom on coverage 70 % to 100 %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8}):
        fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.75), gridspec_kw=dict(wspace=0.22))
        for ax in axes:
            for name, label, colour, style, width in CURVES_IN_FIGURE:
                if name in curves:
                    ax.plot(100 * levels, curves[name], color=colour, ls=style, lw=width, label=label)
            ax.plot([100 * operating_point[0]], [operating_point[1]], "o", color="#1b3a57", ms=5.5, mec="white", mew=0.8,
                    zorder=6)
            ax.grid(color="#dddddd", lw=0.5)
            ax.set_axisbelow(True)
            ax.set_xlabel("Coverage (%)")
            ax.set_ylabel("Selective risk (%)")
        axes[0].set_xlim(50, 100)
        axes[0].set_ylim(0, 3.6)
        axes[0].set_title("(a) Full range", fontsize=8, loc="left")
        axes[0].legend(loc="upper left", fontsize=6.3, handlelength=2.4, labelspacing=0.3)
        axes[1].set_xlim(70, 100)
        axes[1].set_ylim(0, 1.5)
        axes[1].set_title("(b) Coverage 70-100%, risk up to 1.5%", fontsize=8, loc="left")
        os.makedirs(out_dir, exist_ok=True)
        for ext, kw in (("png", dict(dpi=300)), ("pdf", {})):
            fig.savefig(os.path.join(out_dir, f"risk_coverage_pooled.{ext}"), bbox_inches="tight", **kw)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--target-coverage", type=float, default=None,
                    help="coverage of the pooled comparison (default: pooled coverage of ELGMF, rounded to 3 decimals)")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "selective"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)

    sweep, rule, eq, pooled, Y, covs = [], [], [], {}, [], []
    for k in folds:
        F = A.Fold(load_predictions(k))
        covs.append(F.cov)
        Y.append(F.y_t)

        # 1. threshold sweep
        rows = A.theta_sweep(F, THETA_VALUES)
        for r in rows:
            sweep.append(dict(fold=k, **r))
        feas = [r for r in rows if r["feasible"]]
        rule_theta = min(feas, key=lambda r: r["rho_v"])["theta"]
        mono = all(feas[i]["rho_v"] >= feas[i + 1]["rho_v"] - 1e-12 for i in range(len(feas) - 1))
        rule.append(dict(fold=k, selected=F.theta, rule_recomputed=float(rule_theta),
                         largest_feasible=float(max(r["theta"] for r in feas)), rho_decreasing_on_feasible=mono,
                         coverage_test=F.cov))

        # 2. equal coverage
        allm = {}
        for name, (Pt, Pv) in A.methods(F).items():
            allm[name] = Pt
            if Pv is not None:
                allm[name + " + T"] = A.with_temperature(Pv, F.y_v, Pt)[0]
        for name, P in allm.items():
            eq.append(dict(fold=k, method=name, **A.deferral(P, F.y_t, F.cov)))
            pooled.setdefault(name, []).append(np.asarray(P))

    sw = pd.DataFrame(sweep)
    sw.to_csv(os.path.join(args.out, "theta_sweep_per_fold.csv"), index=False)
    g = sw.groupby("theta")
    mean = g[["cov_v", "cov_t", "err_v", "err_t", "rho_v", "rho_t"]].mean()
    mean["t2n_test_sum"] = g["t2n_t"].sum()
    mean["folds_feasible"] = g["feasible"].sum()
    mean.reset_index().to_csv(os.path.join(args.out, "theta_sweep.csv"), index=False)
    pd.DataFrame(rule).to_csv(os.path.join(args.out, "theta_rule.csv"), index=False)
    print(f"1. Threshold sweep of ELGMF (mean over {len(folds)} fold(s); feasible = Val-Tune coverage >= {100 * MIN_COVERAGE:.0f} %)")
    print(f"  {'theta':>6s} {'cov Val-Tune':>12s} {'cov test':>9s} {'err Val-Tune':>12s} {'err test':>9s} {'rho Val-Tune':>12s} {'tumour->no tumor (test)':>24s}")
    for th, r in mean.iterrows():
        print(f"  {th:6.3f} {100 * r['cov_v']:11.1f}% {100 * r['cov_t']:8.1f}% {100 * r['err_v']:11.2f}% {100 * r['err_t']:8.2f}% "
              f"{r['rho_v']:12.3f} {int(r['t2n_test_sum']):10d}   feasible in {int(r['folds_feasible'])} of {len(folds)} folds")
    for r in rule:
        print(f"  fold {r['fold']}: selected theta {r['selected']:.2f} | rule recomputed {r['rule_recomputed']:.2f} | "
              f"largest feasible {r['largest_feasible']:.2f} | rho decreasing with theta on the feasible thresholds: "
              f"{r['rho_decreasing_on_feasible']} | test coverage {100 * r['coverage_test']:.1f} %")

    # 2. equal coverage, aggregated over the folds
    e = pd.DataFrame(eq)
    e.to_csv(os.path.join(args.out, "equal_coverage_per_fold.csv"), index=False)
    order = list(dict.fromkeys(e["method"]))
    out = []
    for name in order:
        d = e[e["method"] == name]
        nd, ne = int(d["n_def"].sum()), int(d["n_err"].sum())
        out.append(dict(method=name, rejected=nd, rejected_precision=float((d["n_def"] * d["def_prec"]).sum() / max(1, nd)),
                        errors_captured=float((d["err_captured"] * d["n_err"]).sum() / max(1, ne)),
                        selective_risk=float(d["sel_risk"].mean()), tumour_to_notumor_accepted=int(d["acc_t2n"].sum()),
                        tumour_to_notumor_all=int(d["all_t2n"].sum()), notumor_rejected=int(d["n_def_notumor"].sum())))
    eqs = pd.DataFrame(out)
    eqs.to_csv(os.path.join(args.out, "equal_coverage.csv"), index=False)
    print(f"\n2. Rejection at equal coverage (each fold: the coverage of ELGMF, mean {100 * np.mean(covs):.1f} %; test images of "
          f"{len(folds)} fold(s))")
    print(f"  {'method':46s} {'rejected':>8s} {'precision':>9s} {'captured':>9s} {'sel. risk':>9s} {'T->N accepted':>14s} {'no tumor rej.':>13s}")
    for _, r in eqs.iterrows():
        print(f"  {r['method']:46s} {r['rejected']:8d} {100 * r['rejected_precision']:8.1f}% {100 * r['errors_captured']:8.1f}% "
              f"{100 * r['selective_risk']:8.2f}% {r['tumour_to_notumor_accepted']:6d} of {r['tumour_to_notumor_all']:<5d} {r['notumor_rejected']:8d}")
    print("  precision: share of the rejected images that are errors; captured: share of all the errors that are rejected;")
    print("  T->N: tumour images predicted 'notumor' and accepted (of all such errors)")

    # 3. pooled
    y = np.concatenate(Y)
    n_acc_el = int(sum((p.max(1) >= th).sum() for p, th in zip(pooled["ELGMF"], [r["selected"] for r in rule])))
    pooled_cov = n_acc_el / len(y)
    target = args.target_coverage if args.target_coverage is not None else round(pooled_cov, 3)
    rows = []
    for name, v in pooled.items():
        rows.append(dict(method=name, **A.pooled_target_coverage(np.vstack(v), y, target)))
    pdf = pd.DataFrame(rows)
    pdf.to_csv(os.path.join(args.out, "equal_coverage_pooled.csv"), index=False)
    print(f"\n3. Pooled test images (N = {len(y)}), one threshold per method at coverage {100 * target:.1f} % "
          f"(pooled coverage of ELGMF at its own thresholds: {100 * pooled_cov:.2f} %)")
    print(f"  {'method':46s} {'cov':>6s} {'rejected':>8s} {'errors':>6s} {'risk':>7s} {'precision':>9s} {'captured':>9s} {'T->N acc/all':>13s} {'no tumor rej.':>14s}")
    for _, r in pdf.iterrows():
        print(f"  {r['method']:46s} {r['cov']:6.4f} {r['n_def']:8d} {r['n_err']:6d} {100 * r['risk']:6.2f}% {100 * r['prec']:8.1f}% "
              f"{100 * r['captured']:8.1f}% {r['t2n_acc']:6d}/{r['t2n_all']:<6d} {r['nt_def']:5d} ({100 * r['nt_def_pct']:.1f}%)")
    # 4. risk at 50 coverage levels, pooled test images
    levels = A.COVERAGE_LEVELS
    curves = {name: A.risk_coverage_expected(np.vstack(v), y, levels) for name, v in pooled.items()}
    pd.DataFrame({"coverage": levels, **curves}).to_csv(os.path.join(args.out, "risk_by_coverage.csv"), index=False)
    el = curves["ELGMF"]
    print(f"\n4. Selective risk (%) at 50 coverage levels, pooled test images (N = {len(y)}); expected risk under a random order of tied confidences")
    shown = [0.50, 0.60, 0.70, 0.80, 0.86, 0.90, 0.95, 0.99]
    print(f"  {'coverage':46s} " + " ".join(f"{100 * c:5.0f}%" for c in shown))
    for name, c in curves.items():
        print(f"  {name:46s} " + " ".join(f"{c[int(np.argmin(np.abs(levels - s_)))]:6.2f}" for s_ in shown))
    print(f"\n  ELGMF against each method, level by level ({len(levels)} levels)")
    print(f"  {'method':46s} {'ELGMF higher':>12s} {'equal':>6s} {'ELGMF lower':>11s} {'ELGMF lower from':>17s} {'method lower below that':>24s}")
    for name, c in curves.items():
        if name == "ELGMF":
            continue
        higher = int((el > c + 1e-9).sum())
        equal = int((np.abs(el - c) <= 1e-9).sum())
        lower = int((el < c - 1e-9).sum())
        stays = [i for i in range(len(levels)) if bool((el[i:] < c[i:] - 1e-9).all())]
        if stays:
            i0 = stays[0]
            below = f"{100 * levels[i0]:.0f}%"
            note = f"{int((el[:i0] > c[:i0] + 1e-9).sum())} of {i0} levels" if i0 else "none"
        else:
            below, note = "never", ""
        print(f"  {name:46s} {higher:12d} {equal:6d} {lower:11d} {below:>17s} {note:>24s}")
    thetas_sel = [r["selected"] for r in rule]
    n_acc = n_err = 0
    for p, th, yk in zip(pooled["ELGMF"], thetas_sel, Y):
        a = p.max(1) >= th
        n_acc += int(a.sum())
        n_err += int((p.argmax(1)[a] != yk[a]).sum())
    plot_risk_coverage(curves, levels, (n_acc / len(y), 100.0 * n_err / max(1, n_acc)), FIG_DIR)
    print(f"\n  Figure: {os.path.join(FIG_DIR, 'risk_coverage_pooled.png')} (and .pdf)")
    print(f"\nFiles written in {args.out}")


if __name__ == "__main__":
    main()
