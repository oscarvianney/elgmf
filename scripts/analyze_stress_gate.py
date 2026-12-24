"""
Exploratory diagnostics of the stress test (scripts/run_corruption_stress.py). No image is read and nothing is retrained.

These analyses were written after the results of the stress test had been seen, to read them. They are not part of the
decision rule of elgmf/stress.py and the paper reports them as exploratory (Table S12). Only the conditions whose Grad-CAM
focus was computed on the degraded images (python scripts/run_corruption_stress.py, without --no-focus) can be analysed.

For the clean test images and for every such condition:
    1. the share of the variance of the gate logit alpha * S + beta * R of the three CNN experts that comes from the focus
       term beta * R (variances over the pooled test images, averaged over the experts);
    2. among the pairs of CNN experts in which one is right and the other wrong on the same image, the share of pairs in
       which the right one has the higher confidence, the higher focus score and the higher gate logit;
    3. what each expert does: macro-F1, share of the images given to its most predicted class, mean confidence, share of the
       images with a confidence of at least 0.9 and accuracy on them;
    4. ELGMF with its five experts against the same gate on the three CNN experts only (the two handcrafted experts
       removed): macro-F1, selective risk at 88 % coverage and the paired bootstrap interval of the difference.

Usage
    python scripts/analyze_stress_gate.py
    python scripts/analyze_stress_gate.py --boot 200                 # quick test

Output (results/stress_analysis/): stress_gate_diagnostics.csv, stress_expert_behaviour.csv, stress_gate_digest.txt
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import analysis as A
from elgmf import corruptions as C
from elgmf import stress as S
from elgmf import stress_diagnostics as D
from elgmf.config import RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions

SHORT = {"lbp_knn": "LBP + KNN", "glcm_mlp": "GLCM + MLP", "mobilenet_svm": "MobileNetV2", "efficientnet_svm": "EfficientNet-B0",
         "squeezenet_svm": "SqueezeNet"}


def clean_data(Fs):
    return [(F.Pc_t, F.y_t, F.R_t) for F in Fs]


def stress_data(stress_dir, cond, Fs, kits):
    """Per fold (Pc, y, R) of a degraded condition, or None when the focus scores were not computed."""
    out = []
    for F, K in zip(Fs, kits):
        z = np.load(os.path.join(stress_dir, cond, f"fold{F.k}.npz"), allow_pickle=False)
        if not bool(z["focus_available"]):
            return None
        if [str(n) for n in z["expert_names"]] != F.names or [str(n) for n in z["cnn_expert_names"]] != F.cnn:
            raise SystemExit(f"{cond} fold {F.k}: the experts of the stress file are not those of the predictions file.")
        y = np.asarray(z["y_test"])
        if not np.array_equal(y, F.y_t):
            raise SystemExit(f"{cond} fold {F.k}: the labels of the stress file do not match results/predictions/fold{F.k}.npz.")
        Pc = np.asarray(z["P_experts"], np.float64)
        out.append((Pc, y, K.focus_matrix(np.asarray(z["focus"], np.float64), Pc.shape[1])))
    return out


def rng_text(vals):
    return f"{np.min(vals):.0f} to {np.max(vals):.0f} %"


def build_digest(rows, beh, order):
    df, bh = pd.DataFrame(rows).set_index("condition"), pd.DataFrame(beh)
    deg = [c for c in order if c != "clean"]
    L = ["Exploratory diagnostics of the stress test (written after the results were seen; not part of the decision rule)",
         "conditions: " + ", ".join(order), ""]
    L.append("1. Focus term in the gate logit of the three CNN experts: share of the summed variance of alpha*S and beta*R")
    L.append("   " + " | ".join(f"{c} {df.loc[c, 'focus_share']:.0f} %" for c in order))
    L.append(f"   over the degraded conditions {rng_text(df.loc[deg, 'focus_share'])}; clean {df.loc['clean', 'focus_share']:.0f} %")
    L += ["", "2. Pairs of CNN experts (one right, one wrong on the same image): share of pairs in which the right one has the HIGHER score",
          f"   {'':<10}{'pairs':>8}{'confidence':>13}{'focus':>9}{'gate logit':>13}"]
    for c in order:
        r = df.loc[c]
        L.append(f"   {c:<10}{int(r.pairs):8d}{r.conc_conf:12.1f} %{r.conc_focus:7.1f} %{r.conc_gate:11.1f} %")
    lo, hi = df["conc_focus"].idxmin(), df["conc_focus"].idxmax()
    L.append(f"   confidence: {rng_text(df['conc_conf'])} over all the conditions; focus: clean {df.loc['clean', 'conc_focus']:.0f} %, "
             f"{df.loc[lo, 'conc_focus']:.0f} % ({lo}) to {df.loc[hi, 'conc_focus']:.0f} % ({hi})")
    L += ["", "3. Handcrafted experts: macro-F1 | share of the most predicted class | mean confidence | share with confidence >= 0.9 | accuracy there"]
    for e in ("lbp_knn", "glcm_mlp"):
        for c in order:
            r = bh[(bh.condition == c) & (bh.expert == e)].iloc[0]
            L.append(f"   {SHORT[e]:<11}{c:<10}{100 * r.macro_f1:6.1f} | {100 * r.top_class_share:3.0f} % | {r.mean_conf:.2f} | "
                     f"{100 * r.share_conf_hi:3.0f} % | {100 * r.acc_conf_hi:3.0f} %")
    L += ["", "4. ELGMF with the five experts against the same gate on the three CNN experts (handcrafted experts removed)",
          "   macro-F1 % (mean over the folds) / selective risk % at 88 % coverage (pooled images); difference = three CNNs minus five experts"]
    for c in order:
        r = df.loc[c]
        extra = ""
        if "d_f1_lo" in df.columns and not np.isnan(r.get("d_f1_lo", np.nan)):
            extra = (f"   macro-F1 {r.d_f1:+.2f} [{r.d_f1_lo:+.2f}, {r.d_f1_hi:+.2f}]   risk {r.d_risk:+.2f} [{r.d_risk_lo:+.2f}, {r.d_risk_hi:+.2f}]")
        L.append(f"   {c:<10}five experts {r.elgmf5_f1:5.1f} / {r.elgmf5_risk:5.2f}   three CNNs {r.cnn3_f1:5.1f} / {r.cnn3_risk:5.2f}{extra}")
    n = len(deg)
    L.append(f"   over the {n} degraded conditions: risk lower without the handcrafted experts in {int((df.loc[deg, 'd_risk'] < 0).sum())}, "
             f"macro-F1 higher in {int((df.loc[deg, 'd_f1'] > 0).sum())}")
    if "d_risk_verdict" in df.columns:
        L.append(f"   with a 95 % interval that excludes 0: risk lower in {int((df.loc[deg, 'd_risk_verdict'] > 0).sum())}, "
                 f"macro-F1 higher in {int((df.loc[deg, 'd_f1_verdict'] > 0).sum())}, macro-F1 lower in {int((df.loc[deg, 'd_f1_verdict'] < 0).sum())}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stress-dir", default=os.path.join(RESULT_DIR, "stress"))
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "stress_analysis"))
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of the pooled test images (0 = none)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    folds = args.folds or available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold<k>.npz found: run scripts/run_pipeline.py first.")
    Fs = [A.Fold(load_predictions(k)) for k in folds]
    kits = [S.Kit(F) for F in Fs]
    n_pool = sum(len(F.y_t) for F in Fs)
    boot_idx = S.bootstrap_indices(n_pool, args.boot, args.seed) if args.boot > 0 else None

    conds = ["clean"]
    skipped = []
    for c in C.CONDITIONS:
        if all(os.path.isfile(os.path.join(args.stress_dir, c, f"fold{k}.npz")) for k in folds):
            conds.append(c)
    rows, beh, order = [], [], []
    for c in conds:
        data = clean_data(Fs) if c == "clean" else stress_data(args.stress_dir, c, Fs, kits)
        if data is None:
            skipped.append(c)
            continue
        row, bh = D.diagnose(Fs, data, boot_idx)
        fam, lv = ("clean", 0) if c == "clean" else C.parse_condition(c)
        rows.append(dict(condition=c, family=fam, level=lv, **row))
        beh += [dict(condition=c, family=fam, level=lv, **b) for b in bh]
        order.append(c)
        print(f"  {c:<10} done")
    if len(order) < 2:
        raise SystemExit("No condition with Grad-CAM focus scores found in " + args.stress_dir)
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "stress_gate_diagnostics.csv"), index=False)
    pd.DataFrame(beh).to_csv(os.path.join(args.out, "stress_expert_behaviour.csv"), index=False)
    digest = build_digest(rows, beh, order)
    if skipped:
        digest += "\nSkipped (no focus scores computed on the degraded images): " + ", ".join(skipped) + "\n"
    with open(os.path.join(args.out, "stress_gate_digest.txt"), "w", encoding="utf-8") as f:
        f.write(digest)
    print(digest)
    print("written to", args.out)


if __name__ == "__main__":
    main()
