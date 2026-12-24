"""
Head versus SVM: how often does the class used by Grad-CAM differ from the class
decided by the expert, and does it matter?

In ELGMF the Grad-CAM map of a CNN expert is computed for the class predicted by the softmax HEAD of the
fine-tuned CNN, whereas the decision of the expert is the (calibrated) SVM trained on the CNN embeddings.
When the two disagree, R_i describes the map of a class that the expert did not output. This script
measures, in every fold and for each of the three CNN experts:

  1. the disagreement rate between the head and the expert on Val-Calib, Val-Tune and test images,
     and who is right when they disagree;
  2. the focus score recomputed for the class of the expert (only the disagreeing images need a new
     Grad-CAM pass; for the others the two classes are the same and the cached value is used);
  3. ELGMF re-run with these focus scores (alpha, beta and theta re-tuned on Val-Tune with the same grids):
     Macro-F1, ECE, coverage and accuracy on the accepted images, against the paper's ELGMF.

Needs: the dataset, features/ (embeddings and focus scores), models/ (cnn_*.pth, expert_*_calibrated_*.pkl) and
results/predictions/fold*.npz, i.e. the folders left by scripts/run_pipeline.py.

Usage
    python scripts/run_head_svm_agreement.py                 # 5 folds, about 30 to 60 minutes on a CPU
    python scripts/run_head_svm_agreement.py --folds 0       # quick look at fold 0

Output (results/head_vs_svm/): agreement_per_fold.csv, elgmf_variant_per_fold.csv, summary.json
"""
import argparse
import contextlib
import csv
import io
import json
import os
import sys
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scipy.stats import spearmanr

from elgmf.config import *                                           # noqa
from elgmf.dataset import load_dataset, make_folds
from elgmf.cnn_expert import build_cnn, predict_head_proba
from elgmf.experts import EXPERT_DEFINITIONS, predict_proba, load_expert
from elgmf.gradcam import compute_focus_scores_batch
from elgmf.fusion import ELGMFFusion, RejectOption, build_cost_matrix
from elgmf.evalutils import load_predictions, available_folds, metrics, selective_at_threshold

OUT = os.path.join(RESULT_DIR, "head_vs_svm")


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def feat(name, split, k):
    return np.load(os.path.join(FEAT_DIR, name.format(split=split, k=k)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--device", default=os.environ.get("ELGMF_DEVICE", "auto"), choices=["auto", "cpu", "cuda"])
    ap.add_argument("--check-samples", type=int, default=12,
                    help="images recomputed with the head class to check the cached focus scores")
    a = ap.parse_args()
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    os.makedirs(OUT, exist_ok=True)

    paths, labels, class_names, _ = load_dataset()
    folds = make_folds(paths, labels)
    cost_mat = build_cost_matrix(COST_MATRIX, class_names)
    todo = a.folds if a.folds is not None else available_folds()
    agree_rows, var_rows = [], []

    for k in todo:
        t0 = time.time()
        P = load_predictions(k)
        fold = folds[k]
        exp_names = [str(x) for x in P["expert_names"]]
        cnn_names = [str(x) for x in P["cnn_expert_names"]]
        y_tune, y_test = P["y_tune"], P["y_test"]
        y = {"val_calib": labels[fold["val_calib"]], "val_tune": y_tune, "test": y_test}
        R_h, R_s = {"val_calib": {}, "val_tune": {}, "test": {}}, {"val_calib": {}, "val_tune": {}, "test": {}}
        print(f"\n=== fold {k} ===")
        for e in cnn_names:
            b = EXPERT_DEFINITIONS[e][0]                      # backbone of this expert
            model, _ = build_cnn(b, len(class_names), pretrained=False)
            model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"cnn_{b}_fold{k}.pth"), map_location=device))
            model = model.to(device).eval()
            calib = load_expert(e, k)
            for split in ("val_calib", "val_tune", "test"):
                p_split = paths[fold[split]]
                cache = os.path.join(OUT, f"head_{b}_{split}_fold{k}.npz")
                if os.path.isfile(cache):
                    head_probs = np.load(cache)["probs"]
                else:
                    head_probs, _ = predict_head_proba(model, b, p_split, device=device)
                    np.savez_compressed(cache, probs=head_probs)
                head_cls = head_probs.argmax(1)
                if split == "test":
                    exp_probs = P["test_" + e]
                elif split == "val_tune":
                    exp_probs = P["tune_" + e]
                else:
                    exp_probs = predict_proba(calib, feat(f"emb_{b}_{{split}}_fold{{k}}.npy", split, k))
                exp_cls = exp_probs.argmax(1)
                yy = y[split]
                dis = head_cls != exp_cls
                row = dict(fold=k, expert=e, split=split, n=len(yy), n_disagree=int(dis.sum()),
                           disagree_rate=float(dis.mean()),
                           head_acc=float((head_cls == yy).mean()), expert_acc=float((exp_cls == yy).mean()),
                           expert_right_when_disagree=float((exp_cls[dis] == yy[dis]).mean()) if dis.any() else float("nan"),
                           head_right_when_disagree=float((head_cls[dis] == yy[dis]).mean()) if dis.any() else float("nan"),
                           both_wrong_when_disagree=float(((exp_cls[dis] != yy[dis]) & (head_cls[dis] != yy[dis])).mean())
                           if dis.any() else float("nan"))
                # focus score of the class of the head (cached) and of the class of the expert
                rh = feat(f"focus_{b}_gradcam_{{split}}_fold{{k}}.npy", split, k).astype(np.float64)
                rs = rh.copy()
                if dis.any():
                    new, _ = compute_focus_scores_batch(model, b, p_split[dis], device=device,
                                                        class_indices=exp_cls[dis], return_pred=True)
                    rs[dis] = new
                R_h[split][e], R_s[split][e] = rh, rs
                row["focus_mean_abs_change_on_disagreeing"] = float(np.mean(np.abs(rs[dis] - rh[dis]))) if dis.any() else 0.0
                row["focus_spearman_all_images"] = float(spearmanr(rh, rs).correlation) if dis.any() else 1.0
                agree_rows.append(row)
                print(f"  {e:<17} {split:<9} disagree {row['disagree_rate']*100:5.2f}% "
                      f"({row['n_disagree']}/{row['n']}); expert right in {row['expert_right_when_disagree']*100 if dis.any() else float('nan'):.0f}% "
                      f"of the disagreements")
            # self-check of the cached focus scores (same class as the paper: the head class)
            if a.check_samples > 0:
                rng = np.random.RandomState(k)
                pick = rng.choice(len(fold["test"]), size=min(a.check_samples, len(fold["test"])), replace=False)
                again = compute_focus_scores_batch(model, b, paths[fold["test"]][pick], device=device)
                rel = np.abs(again - R_h["test"][e][pick]) / np.maximum(R_h["test"][e][pick], 1e-6)
                flag = "OK" if rel.max() < 0.02 else "WARNING: differs from the cache (library versions?)"
                print(f"  check {e}: {len(pick)} test images recomputed with the head class, max relative difference "
                      f"{rel.max():.2e}  {flag}")
            model.cpu()
            del model

        # r0 with the paper's rule: mean of the CNN focus scores on Val-Calib
        def r0_of(R):
            return float(np.mean(np.concatenate([R["val_calib"][e] for e in cnn_names])))
        r0_h, r0_s = r0_of(R_h), r0_of(R_s)
        print(f"  r0 from the cache {r0_h:.4f} (paper run: {float(P['r0']):.4f}); r0 with the expert class {r0_s:.4f}")

        # ELGMF with the focus of the expert class
        probs_tune = [P["tune_" + n] for n in exp_names]
        probs_test = [P["test_" + n] for n in exp_names]
        out = {}
        for tag, R, r0 in (("head class (paper)", R_h, r0_h), ("expert class", R_s, r0_s)):
            f_tune = {e: R["val_tune"][e] for e in cnn_names}
            f_test = {e: R["test"][e] for e in cnn_names}
            g = ELGMFFusion(alpha=1.0, beta=1.0, r0=r0, expert_names=exp_names, cnn_expert_names=cnn_names)
            al, be = quiet(g.tune, probs_tune, y_tune, f_tune, ALPHA_VALUES, BETA_VALUES, cost_mat)
            P_te, W = g.predict_proba(probs_test, f_test)
            P_tu, _ = g.predict_proba(probs_tune, f_tune)
            rej = RejectOption(cost_matrix=cost_mat, class_names=class_names, min_coverage=MIN_COVERAGE)
            th = quiet(rej.tune_theta, P_tu, y_tune, cost_mat)
            m = metrics(P_te, y_test)
            cov, sacc = selective_at_threshold(P_te, y_test, th)
            if tag.startswith("head"):
                same = (al == float(P["alpha"]) and be == float(P["beta"]) and abs(float(th) - float(P["theta"])) < 1e-9)
                print(f"  parity: alpha, beta, theta re-tuned with the head-class focus = values of the paper run: "
                      f"{'OK' if same else 'DIFFERENT (check the library versions and the caches)'}")
            out[tag] = P_te
            var_rows.append(dict(fold=k, focus=tag, alpha=al, beta=be, theta=float(th), macro_f1=m["Macro_F1"],
                                 ece=m["ECE"], coverage=cov, selective_accuracy=sacc,
                                 mean_abs_prob_change_vs_paper=float("nan")))
        d = np.abs(out["expert class"] - out["head class (paper)"]).mean()
        var_rows[-1]["mean_abs_prob_change_vs_paper"] = float(d)
        print(f"  ELGMF macro-F1: head class {var_rows[-2]['macro_f1']*100:.2f} | expert class {var_rows[-1]['macro_f1']*100:.2f}; "
              f"alpha,beta {var_rows[-2]['alpha']},{var_rows[-2]['beta']} -> {var_rows[-1]['alpha']},{var_rows[-1]['beta']}  "
              f"({time.time()-t0:.0f}s)")

    for name, rows in (("agreement_per_fold.csv", agree_rows), ("elgmf_variant_per_fold.csv", var_rows)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # summary
    summ = {"disagreement_test": {}, "elgmf": {}}
    for e in sorted({r["expert"] for r in agree_rows}):
        t = [r for r in agree_rows if r["expert"] == e and r["split"] == "test"]
        n, d = sum(r["n"] for r in t), sum(r["n_disagree"] for r in t)
        summ["disagreement_test"][e] = dict(n=n, n_disagree=d, rate=d / n,
                                            rate_min_fold=min(r["disagree_rate"] for r in t),
                                            rate_max_fold=max(r["disagree_rate"] for r in t),
                                            expert_right_when_disagree=float(np.nanmean([r["expert_right_when_disagree"] for r in t])))
    for tag in ("head class (paper)", "expert class"):
        v = [r for r in var_rows if r["focus"] == tag]
        summ["elgmf"][tag] = {k_: float(np.mean([r[k_] for r in v])) for k_ in ("macro_f1", "ece", "coverage", "selective_accuracy")}
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print("\n=== summary (test images, all folds) ===")
    for e, s in summ["disagreement_test"].items():
        print(f"  {e:<17} head and expert disagree on {s['rate']*100:.2f}% of the images "
              f"({s['n_disagree']}/{s['n']}; per fold {s['rate_min_fold']*100:.2f} to {s['rate_max_fold']*100:.2f}%)")
    for tag, s in summ["elgmf"].items():
        print(f"  ELGMF, focus of the {tag:<20} F1 {s['macro_f1']*100:.2f}  ECE {s['ece']*100:.2f}  "
              f"coverage {s['coverage']*100:.1f}  accuracy on accepted {s['selective_accuracy']*100:.2f}")
    print(f"\nFiles written in {OUT}.")


if __name__ == "__main__":
    main()
