"""
Sensitivity of the handcrafted experts (E1 LBP + KNN, E2 GLCM + MLP) to the input size
(question: how does resizing the images to 224 x 224 pixels affect the handcrafted features?).

Every image is resized to S x S pixels (S = 224 in the paper) before the LBP and GLCM descriptors are
computed. For each S in --sizes, the descriptors, the two experts and ELGMF are recomputed in the five folds of
the paper. The experts follow the protocol of run_pipeline.py (classifier fitted on Train, k selected on
Val-Calib, isotonic calibration fitted on Val-Calib, calibration layer chosen by the log-loss on Val-Tune);
alpha and beta are re-tuned on Val-Tune and E3 to E5 are unchanged. LBP keeps a 7 x 7 grid of blocks whatever
S (block = S // 7 pixels; 32 pixels for S = 224, so the descriptor always has 490 values); the GLCM distances
stay at 1 and 2 pixels, so they cover a different physical scale when S changes.

Needs: the dataset, results/predictions/fold*.npz and features/ (for the check at S = 224).
Does not touch features/ or models/: the new descriptors are cached in features_size/.

Usage
    python scripts/run_input_size_sensitivity.py                      # sizes 128 224 336 512, 5 folds
    python scripts/run_input_size_sensitivity.py --sizes 112 224 --folds 0 1     # quick test

Time: the descriptors of the 7,023 images take a few minutes per size on a multi-core CPU (512 is the slowest);
training the experts takes seconds.
Output (results/input_size/): summary.csv, per_fold.csv, summary.json
"""
import argparse
import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np

import elgmf.experts as ex
from elgmf.config import *                                           # noqa
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_lbp_batch, extract_glcm_batch
from elgmf.fusion import ELGMFFusion, uniform_soft_voting, build_cost_matrix
from elgmf.evalutils import load_predictions, available_folds, metrics, mean_std

OUT = os.path.join(RESULT_DIR, "input_size")
CACHE = os.path.join(ROOT, "features_size")


def quiet(fn, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


def descriptors(paths, size):
    """LBP (7 x 7 blocks) and GLCM of all images at size x size, cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    f_l, f_g = os.path.join(CACHE, f"lbp_S{size}.npy"), os.path.join(CACHE, f"glcm_S{size}.npy")
    if os.path.isfile(f_l) and os.path.isfile(f_g):
        return np.load(f_l), np.load(f_g)
    block = size // 7
    print(f"  S = {size}: LBP block {block} px, {len(paths)} images ...")
    lbp = extract_lbp_batch(paths, block_size=block, img_size=size)
    glcm = extract_glcm_batch(paths, img_size=size)
    np.save(f_l, lbp)
    np.save(f_g, glcm)
    return lbp, glcm


def check_parity(paths, fold, k, n=12):
    """The descriptors of the paper run (features/lbp_*, glcm_*) must be reproduced by the same code."""
    f_l = os.path.join(FEAT_DIR, f"lbp_test_fold{k}.npy")
    f_g = os.path.join(FEAT_DIR, f"glcm_test_fold{k}.npy")
    if not (os.path.isfile(f_l) and os.path.isfile(f_g)):
        print("  (no cached descriptors in features/: parity check skipped)")
        return
    sub = paths[fold["test"][:n]]
    ok_l = np.allclose(extract_lbp_batch(sub), np.load(f_l)[:n], atol=1e-5)
    ok_g = np.allclose(extract_glcm_batch(sub), np.load(f_g)[:n], atol=1e-4)
    print(f"  parity with the descriptors of the paper run (default {IMG_SIZE} px): LBP {ok_l}, GLCM {ok_g}")
    if not (ok_l and ok_g):
        print("  WARNING: the cached descriptors differ from a fresh extraction. Check the dataset folder and the "
              "library versions before trusting the comparison between sizes.")


def fit_expert(name, Xtr, ytr, Xvc, yvc, Xvt, yvt, Xte_list, tmp_models):
    """Same training and calibration as run_pipeline.py (layer chosen on Val-Tune), without touching models/."""
    ex.MODEL_DIR = tmp_models                      # train_expert / calibrate_expert write their pickles here
    pipe, _ = quiet(ex.train_expert, name, Xtr, ytr, Xvc, yvc, fold_idx=0, force=True)
    cal = quiet(ex.calibrate_expert, pipe, Xvc, yvc, name, 0, X_select=Xvt, y_select=yvt, force=True)
    return [ex.predict_proba(cal, X) for X in Xte_list]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[128, 224, 336, 512])
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    paths, labels, class_names, _ = load_dataset()
    folds = make_folds(paths, labels)
    todo = a.folds if a.folds is not None else available_folds()
    cost_mat = build_cost_matrix(COST_MATRIX, class_names)
    tmp_models = tempfile.mkdtemp(prefix="elgmf_size_")
    rows = []
    check_parity(paths, folds[todo[0]], todo[0])
    try:
        for S in a.sizes:
            t0 = time.time()
            lbp, glcm = descriptors(paths, S)
            for k in todo:
                P = load_predictions(k)
                fold = folds[k]
                names = [str(x) for x in P["expert_names"]]
                cnn = [str(x) for x in P["cnn_expert_names"]]
                y = {s: labels[fold[s]] for s in ("train", "val_calib", "val_tune", "test")}
                tune = {n: P["tune_" + n] for n in names}
                test = {n: P["test_" + n] for n in names}
                for e, X in (("lbp_knn", lbp), ("glcm_mlp", glcm)):
                    pt, pe = fit_expert(e, X[fold["train"]], y["train"], X[fold["val_calib"]], y["val_calib"],
                                        X[fold["val_tune"]], y["val_tune"],
                                        [X[fold["val_tune"]], X[fold["test"]]], tmp_models)
                    tune[e], test[e] = pt, pe
                if S == IMG_SIZE and IMG_SIZE // LBP_BLOCK_SIZE == 7:      # the paper's own setting: must give the same experts
                    for e in ("lbp_knn", "glcm_mlp"):
                        d = abs(metrics(test[e], y["test"])["Macro_F1"] - metrics(P["test_" + e], y["test"])["Macro_F1"])
                        print(f"    parity with the paper run ({S} px, fold {k}, {e}): |difference of macro-F1| = {d:.2e}")
                pl_tune, pl_test = [tune[n] for n in names], [test[n] for n in names]
                f_tune = {e: P["focus_tune_" + e] for e in cnn}
                f_test = {e: P["focus_test_" + e] for e in cnn}
                g = ELGMFFusion(alpha=1.0, beta=1.0, r0=float(P["r0"]), expert_names=names, cnn_expert_names=cnn)
                al, be = quiet(g.tune, pl_tune, y["val_tune"], f_tune, ALPHA_VALUES, BETA_VALUES, cost_mat)
                P_el, _ = g.predict_proba(pl_test, f_test)
                rows.append(dict(size=S, fold=k, alpha=al, beta=be,
                                 E1_f1=metrics(test["lbp_knn"], y["test"])["Macro_F1"],
                                 E2_f1=metrics(test["glcm_mlp"], y["test"])["Macro_F1"],
                                 E1_ece=metrics(test["lbp_knn"], y["test"])["ECE"],
                                 E2_ece=metrics(test["glcm_mlp"], y["test"])["ECE"],
                                 B1_f1=metrics(uniform_soft_voting(pl_test), y["test"])["Macro_F1"],
                                 ELGMF_f1=metrics(P_el, y["test"])["Macro_F1"],
                                 ELGMF_ece=metrics(P_el, y["test"])["ECE"]))
            print(f"  S = {S}: done in {time.time()-t0:.0f}s")
    finally:
        shutil.rmtree(tmp_models, ignore_errors=True)

    with open(os.path.join(OUT, "per_fold.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ("E1_f1", "E2_f1", "B1_f1", "ELGMF_f1", "ELGMF_ece")
    summ = []
    print("\nMean ± std over folds (%)")
    print(f"{'size':>6} {'E1 LBP+KNN F1':>16} {'E2 GLCM+MLP F1':>16} {'B1 F1':>14} {'ELGMF F1':>14} {'ELGMF ECE':>14}")
    for S in a.sizes:
        r = [x for x in rows if x["size"] == S]
        rec = {"size": S, "n_folds": len(r)}
        cells = []
        for key in keys:
            mu, sd = mean_std([x[key] for x in r])
            rec[key + "_mean"], rec[key + "_std"] = mu, sd
            cells.append(f"{mu:.2f} ± {sd:.2f}")
        summ.append(rec)
        print(f"{S:>6} " + " ".join(f"{c:>16}" for c in cells))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(f"\nFiles written in {OUT}.")


if __name__ == "__main__":
    main()
