"""
What the gate does, and what the focus term adds.

  1. Inputs of the gate: distribution of the confidence S_i and of the focus R_i of every expert on the test images.
  2. Weight of the two terms in g_i = alpha S_i + beta R_i: standard deviation of each term, their correlation,
     share of the variance, mean weight, mean distance of the weights to the equal weight 1/M, share of the images
     where each expert has the largest weight.
  3. Rescaled inputs: S and R standardised per expert with the mean and standard deviation of Val-Tune (and, in a
     second variant, divided by their standard deviation only), alpha and beta tuned on a wider grid
     {0, 0.5, 1, 2, 5, 10, 20}; the same wider grid without standardisation is the fair reference.
  4. Controls on the focus term: the observed R replaced by nothing (beta = 0), by -R, by its mean per expert, or by
     a random permutation between images (mean of 20 permutations), with the alpha of the fold and either the beta of
     the fold or beta = 0.5 in every fold.

    python scripts/run_gate_diagnostics.py

Needs results/predictions/fold*.npz (scripts/run_pipeline.py). Nothing is retrained.
Writes results/gate_diagnostics/: inputs.csv, term_contributions.csv, rescaled_inputs.csv, focus_controls.csv.
Percentages; mean and population standard deviation over the folds.
"""
import argparse
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import analysis as A
from elgmf.config import RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions


def ms(v, scale=100.0):
    v = np.asarray(v, float) * scale
    return float(v.mean()), float(v.std())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "gate_diagnostics"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)

    allS, allR, contrib, share, resc, ctrl, ab_folds = [], [], [], [], [], {}, []
    names = None
    for k in folds:
        F = A.Fold(load_predictions(k))
        names = F.names
        ab_folds.append((F.alpha, F.beta))
        allS.append(F.S_t)
        allR.append(F.R_t)
        c = A.gating_contributions(F.S_t, F.R_t, F.alpha, F.beta)
        contrib.append({kk: np.asarray(v) for kk, v in c.items()})
        share.append(np.bincount(np.asarray(F.z["W_ELGMF"]).argmax(1), minlength=F.M) / len(F.y_t))

        # rescaled inputs (all with the same criterion; wider grid)
        ref = A.metric_row(F.P_el_t, F.y_t)
        ae, be, _ = A.tune_alpha_beta(F.Pc_v, F.y_v, F.S_v, F.R_v, A.GRID_EXT, A.GRID_EXT)
        ext = A.metric_row(A.mix(F.Pc_t, A.gate_weights(F.S_t, F.R_t, ae, be)), F.y_t)
        Pz_t, _, (az, bz) = A.standardised_gate(F)
        std = A.metric_row(Pz_t, F.y_t)
        Ps_t, (as_, bs_) = A.scale_only_gate(F)
        sc = A.metric_row(Ps_t, F.y_t)
        resc.append(dict(fold=k, ref=ref, ext=ext, std=std, scale=sc, ext_ab=(ae, be), std_ab=(az, bz), sc_ab=(as_, bs_)))

        # controls on the focus term
        for tag, b in (("beta of the fold", F.beta), ("beta = 0.5 in every fold", 0.5)):
            for name, m in A.focus_controls(F, b).items():
                ctrl.setdefault(tag, {}).setdefault(name, []).append(m)

    # -- 1. distribution of the inputs
    S, R = np.concatenate(allS, 1), np.concatenate(allR, 1)
    rows = []
    for i, n in enumerate(names):
        qs, qr = np.percentile(S[i], [0, 25, 50, 75, 100]), np.percentile(R[i], [0, 25, 50, 75, 100])
        rows.append(dict(expert=n, S_min=qs[0], S_q25=qs[1], S_median=qs[2], S_q75=qs[3], S_max=qs[4],
                         S_mean=S[i].mean(), S_sd=S[i].std(), R_min=qr[0], R_q25=qr[1], R_median=qr[2], R_q75=qr[3],
                         R_max=qr[4], R_mean=R[i].mean(), R_sd=R[i].std()))
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "inputs.csv"), index=False)
    print(f"1. Inputs of the gate, test images of {len(folds)} fold(s), N = {S.shape[1]} "
          f"(R of the handcrafted experts is the constant r0)")
    for r in rows:
        print(f"  {r['expert']:17s} S: median {r['S_median']:.3f} (q25 {r['S_q25']:.3f}, q75 {r['S_q75']:.3f}) "
              f"mean {r['S_mean']:.3f} sd {r['S_sd']:.3f} | R: median {r['R_median']:.2f} mean {r['R_mean']:.2f} sd {r['R_sd']:.2f}")

    # -- 2. contribution of the two terms
    keys = ["sd_alphaS", "sd_betaR", "corr_aS_bR", "share_alphaS", "share_betaR", "mean_weight", "mean_abs_dev_from_fair"]
    rows = []
    for i, n in enumerate(names):
        r = {"expert": n}
        for kk in keys:
            r[kk] = float(np.nanmean([np.nan_to_num(c[kk][i]) for c in contrib]))
        r["share_images_largest_weight"] = float(np.mean([s[i] for s in share]))
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "term_contributions.csv"), index=False)
    print("\n2. Weight of the two terms of g_i = alpha S_i + beta R_i (test images, alpha and beta of each fold, mean over folds)")
    print(f"  {'expert':17s} {'sd(aS)':>8s} {'sd(bR)':>8s} {'corr':>6s} {'var aS':>8s} {'var bR':>8s} {'mean w':>7s} {'|w-1/M|':>8s} {'% largest':>9s}")
    for r in rows:
        print(f"  {r['expert']:17s} {r['sd_alphaS']:8.3f} {r['sd_betaR']:8.3f} {r['corr_aS_bR']:6.2f} {r['share_alphaS']:8.3f} "
              f"{r['share_betaR']:8.3f} {r['mean_weight']:7.3f} {r['mean_abs_dev_from_fair']:8.3f} "
              f"{100 * r['share_images_largest_weight']:9.1f}")
    print("  (alpha, beta) of each fold:", ab_folds)

    # -- 3. rescaled inputs
    rows = []
    for lab, key, ab in (("ELGMF as in the paper (grid 0 to 5)", "ref", None),
                         ("no rescaling, wider grid", "ext", "ext_ab"),
                         ("S and R standardised, wider grid", "std", "std_ab"),
                         ("S and R divided by their sd, wider grid", "scale", "sc_ab")):
        L = [d[key] for d in resc]
        f1, ec, au = ms([d["F1"] for d in L]), ms([d["ECE"] for d in L]), ms([d["AURC"] for d in L])
        row = dict(variant=lab, F1_mean=f1[0], F1_sd=f1[1], ECE_mean=ec[0], ECE_sd=ec[1], AURC_mean=au[0], AURC_sd=au[1])
        if ab:
            row["alpha_beta_per_fold"] = str([d[ab] for d in resc])
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "rescaled_inputs.csv"), index=False)
    print("\n3. Rescaled inputs, alpha and beta tuned on {0, 0.5, 1, 2, 5, 10, 20} (same risk criterion)")
    for r in rows:
        print(f"  {r['variant']:42s} F1 {r['F1_mean']:5.2f} +- {r['F1_sd']:4.2f}  ECE {r['ECE_mean']:5.2f} +- {r['ECE_sd']:4.2f}  "
              f"AURC {r['AURC_mean']:4.2f} +- {r['AURC_sd']:4.2f}  {r.get('alpha_beta_per_fold', '')}")

    # -- 4. controls on the focus term
    rows = []
    for tag, d in ctrl.items():
        ref = d["reference (observed R)"]
        for name, L in d.items():
            f1, ec = ms([x["F1"] for x in L]), ms([x["ECE"] for x in L])
            dF = np.array([x["F1"] - r["F1"] for x, r in zip(L, ref)]) * 100
            dE = np.array([x["ECE"] - r["ECE"] for x, r in zip(L, ref)]) * 100
            rows.append(dict(setting=tag, control=name, F1_mean=f1[0], F1_sd=f1[1], ECE_mean=ec[0], ECE_sd=ec[1],
                             dF1_mean=float(dF.mean()), dF1_per_fold=" ".join(f"{v:+.2f}" for v in dF),
                             folds_dF1_positive=int((dF > 0).sum()), dECE_mean=float(dE.mean()),
                             ECE_sd_between_permutations=float(100 * np.mean([x.get("ECE_sd_perm", np.nan) for x in L]))
                             if "ECE_sd_perm" in L[0] else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "focus_controls.csv"), index=False)
    print("\n4. Controls on the focus term (test; F1 and ECE in %; delta = difference with the observed R, in points)")
    last = None
    for r in rows:
        if r["setting"] != last:
            print(f"  -- {r['setting']}")
            last = r["setting"]
        print(f"    {r['control']:44s} F1 {r['F1_mean']:5.2f} +- {r['F1_sd']:4.2f}  ECE {r['ECE_mean']:5.2f} +- {r['ECE_sd']:4.2f} "
              f"| dF1 {r['dF1_mean']:+5.2f} ({r['dF1_per_fold']}) dECE {r['dECE_mean']:+5.2f}")
    print(f"\nFiles written in {args.out}")


if __name__ == "__main__":
    main()
