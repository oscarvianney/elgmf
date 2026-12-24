"""
Exact duplicates in the dataset, and how much they matter.

The folds separate images, not patients, and the dataset contains exact copies of some images. A test image that
has a copy in Train or in Val-Calib (the two splits on which the classifiers are fitted) is not independent of the
training data. This script

  1. finds the groups of identical images in the whole dataset (every image is a test image in exactly one fold);
  2. counts, in each fold, the test images that have a copy in Train or Val-Calib (the 'leak'), the ones that have a
     copy only in Val-Tune, and the ones without any copy;
  3. gives, for the main methods, the Macro-F1 on all the test images and on the test images without a copy in
     Train or Val-Calib, the error rate on each group, and the difference with ELGMF (per fold, and exact McNemar test
     on the pooled test images without a copy).

Two images are the same picture when their LBP (490 values) and GLCM (48 values) descriptors, computed at
224 x 224 pixels, are identical (hash of the 538 values of features/lbp_*.npy and glcm_*.npy). With --check-pixels the
script also reads the images, fingerprints the decoded grey-level pixels, and prints whether the groups of identical
descriptors and the groups of identical pixels are the same partition of the dataset.

    python scripts/run_duplicate_sensitivity.py
    python scripts/run_duplicate_sensitivity.py --check-pixels      # needs the dataset (ELGMF_DATA_DIR)

Needs results/predictions/fold*.npz and features/. Writes results/duplicates/: per_fold.csv, summary.csv,
paired.csv, dataset_groups.json. Percentages; Macro-F1 is the mean over the folds.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from elgmf import analysis as A
from elgmf.config import CLASS_NAMES, RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions, mcnemar_exact

METHODS = ["A1 uniform (uncalibrated)", "A2 uniform (calibrated)", "Best single",
           "B3 confidence only (alpha of ELGMF)", "B6 stacking", "Learned gate (S, R of the CNNs)", "ELGMF"]
SPLITS = ("train", "val_calib", "val_tune", "test")


def pixel_partition_check(desc_key_by_index, args_out):
    """Fingerprint the decoded pixels of every image and compare the groups with the groups of descriptors."""
    from elgmf.dataset import load_dataset
    paths, _, _, _ = load_dataset()
    print(f"\nFingerprints of the {len(paths)} images (decoded grey-level pixels) ...")
    fp = [A.pixel_fingerprint(p) for p in paths]
    idx = sorted(desc_key_by_index)
    pairs = {(desc_key_by_index[i], fp[i]) for i in idx}
    n_desc = len({desc_key_by_index[i] for i in idx})
    n_pix = len({fp[i] for i in idx})
    same = (len(pairs) == n_desc == n_pix)
    groups_pix = {}
    for i in idx:
        groups_pix.setdefault(fp[i], []).append(i)
    multi = [g for g in groups_pix.values() if len(g) > 1]
    print(f"  distinct descriptors: {n_desc}, distinct pixel fingerprints: {n_pix}, distinct pairs: {len(pairs)}")
    print(f"  groups of identical pixels: {len(multi)} ({sum(len(g) for g in multi)} images)")
    print("  the two partitions of the dataset are " + ("IDENTICAL" if same else "DIFFERENT (read the numbers above)"))
    return dict(n_descriptor_groups=n_desc, n_pixel_groups=n_pix, n_pairs=len(pairs), identical_partition=bool(same),
                pixel_groups_with_copies=len(multi), pixel_images_in_groups=int(sum(len(g) for g in multi)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--check-pixels", action="store_true", help="also compare with the identity of the decoded pixels")
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "duplicates"))
    args = ap.parse_args()
    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    os.makedirs(args.out, exist_ok=True)

    rows, per_fold_f1, preds, flags, Y = [], {m: {"all": [], "clean": [], "clean2": [], "dup": []} for m in METHODS}, \
        {m: [] for m in METHODS}, {"fit": [], "vt": []}, []
    key_by_index, label_by_index = {}, {}
    for k in folds:
        F = A.Fold(load_predictions(k))
        keys = {s: A.descriptor_keys(s, k) for s in SPLITS}
        yt = F.y_t
        fit = set(keys["train"]) | set(keys["val_calib"])
        vt = set(keys["val_tune"])
        kte = keys["test"]
        leak_fit = np.array([x in fit for x in kte])
        leak_vt = np.array([(x in vt) and (x not in fit) for x in kte])
        cnt = {}
        for x in kte:
            cnt[x] = cnt.get(x, 0) + 1
        rows.append(dict(fold=k, n_test=len(kte), copy_in_train_or_valcalib=int(leak_fit.sum()),
                         copy_only_in_valtune=int(leak_vt.sum()), no_copy=int((~leak_fit & ~leak_vt).sum()),
                         test_images_with_a_copy_in_test=int(sum(1 for x in kte if cnt[x] > 1)),
                         extra_copies_inside_train=int(len(keys["train"]) - len(set(keys["train"]))),
                         **{f"copy_in_train_or_valcalib_{CLASS_NAMES[c]}": int(np.sum(leak_fit & (yt == c)))
                            for c in range(len(CLASS_NAMES))}))
        for i, x, c in zip(np.asarray(F.z["idx_test"]), kte, yt):
            key_by_index[int(i)] = x
            label_by_index[int(i)] = int(c)
        allm = {n: p[0] for n, p in A.methods(F).items()}
        clean, clean2 = ~leak_fit, ~leak_fit & ~leak_vt
        for n in METHODS:
            pr = allm[n].argmax(1)
            preds[n].append(pr)

            def f1(m):
                return float(f1_score(yt[m], pr[m], average="macro")) * 100

            per_fold_f1[n]["all"].append(f1(np.ones(len(yt), bool)))
            per_fold_f1[n]["clean"].append(f1(clean))
            per_fold_f1[n]["clean2"].append(f1(clean2))
            per_fold_f1[n]["dup"].append(f1(leak_fit) if leak_fit.sum() > 20 else float("nan"))
        Y.append(yt)
        flags["fit"].append(leak_fit)
        flags["vt"].append(leak_vt)

    pf = pd.DataFrame(rows)
    pf.to_csv(os.path.join(args.out, "per_fold.csv"), index=False)
    tot = pf.drop(columns=["fold"]).sum()
    print(f"Test images with a copy in Train or Val-Calib, per fold: {pf['copy_in_train_or_valcalib'].tolist()} "
          f"(total {int(tot['copy_in_train_or_valcalib'])} of {int(tot['n_test'])}, "
          f"{100 * tot['copy_in_train_or_valcalib'] / tot['n_test']:.1f} %)")
    print(f"  with a copy only in Val-Tune: {int(tot['copy_only_in_valtune'])}; without any copy: {int(tot['no_copy'])}")
    print("  by class (with a copy in Train or Val-Calib):",
          {c: int(tot[f'copy_in_train_or_valcalib_{c}']) for c in CLASS_NAMES})

    # -- groups in the whole dataset
    groups = {}
    for i, x in key_by_index.items():
        groups.setdefault(x, []).append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    conflicts = sum(1 for g in multi if len({label_by_index[i] for i in g}) > 1)
    info = dict(n_images=len(key_by_index), n_groups_with_copies=len(multi), n_images_in_groups=int(sum(len(g) for g in multi)),
                groups_with_different_labels=conflicts, folds_used=list(folds))
    from elgmf.splits import IMAGE_LIST
    if os.path.isfile(IMAGE_LIST):
        import csv
        with open(IMAGE_LIST, newline="", encoding="utf-8") as f:
            rel = [r["relative_path"] for r in csv.DictReader(f)]
        part = lambda i: "Training" if rel[i].startswith("Training") else ("Testing" if rel[i].startswith("Testing") else "?")
        info["groups_across_Training_and_Testing"] = int(sum(1 for g in multi if len({part(i) for i in g}) > 1))
    print(f"\nDataset: {info['n_images']} images, {info['n_groups_with_copies']} groups of exact copies "
          f"({info['n_images_in_groups']} images in total), {conflicts} group(s) with different labels"
          + (f", {info['groups_across_Training_and_Testing']} group(s) across the original Training and Testing folders"
             if "groups_across_Training_and_Testing" in info else ""))
    if args.check_pixels:
        info["pixel_check"] = pixel_partition_check({i: x for i, x in key_by_index.items()}, args.out)
    with open(os.path.join(args.out, "dataset_groups.json"), "w") as f:
        json.dump(info, f, indent=1)

    # -- effect on the methods
    y = np.concatenate(Y)
    lf, lv = np.concatenate(flags["fit"]), np.concatenate(flags["vt"])
    pr = {n: np.concatenate(v) for n, v in preds.items()}
    srows = []
    print("\nError rate (%) on the pooled test images, and Macro-F1 (%, mean over the folds)")
    print(f"  {'method':40s} {'err all':>8s} {'err with copy':>14s} {'err no copy':>12s} {'F1 all':>14s} {'F1 no copy':>16s} {'F1 delta':>9s}")
    for n in METHODS:
        e = pr[n] != y
        a, c, c2 = (np.array(per_fold_f1[n][t]) for t in ("all", "clean", "clean2"))
        srows.append(dict(method=n, error_all=100 * e.mean(), error_with_copy=100 * e[lf].mean(), error_no_copy=100 * e[~lf].mean(),
                          F1_all_mean=a.mean(), F1_all_sd=a.std(), F1_no_copy_mean=c.mean(), F1_no_copy_sd=c.std(),
                          F1_no_copy_at_all_mean=c2.mean(), F1_delta=float((c - a).mean())))
        r = srows[-1]
        print(f"  {n:40s} {r['error_all']:8.2f} {r['error_with_copy']:14.2f} {r['error_no_copy']:12.2f} "
              f"{a.mean():7.2f} +- {a.std():4.2f} {c.mean():9.2f} +- {c.std():4.2f} {r['F1_delta']:+9.2f}")
    pd.DataFrame(srows).to_csv(os.path.join(args.out, "summary.csv"), index=False)

    el = np.array(per_fold_f1["ELGMF"]["clean"])
    pe = pr["ELGMF"]
    prow = []
    print("\nELGMF against each method on the test images without a copy in Train or Val-Calib "
          "(difference of Macro-F1 per fold, exact McNemar test on the pooled images)")
    for n in METHODS[:-1]:
        d = el - np.array(per_fold_f1[n]["clean"])
        b, c, p = mcnemar_exact((pe == y)[~lf], (pr[n] == y)[~lf])
        prow.append(dict(against=n, mean_diff=float(d.mean()), per_fold=" ".join(f"{v:+.2f}" for v in d), only_ELGMF=b,
                         only_other=c, p=p))
        print(f"  {n:40s} {' '.join(f'{v:+.2f}' for v in d)} | mean {d.mean():+5.2f} | only ELGMF right {b}, only the other right {c}, p = {p:.2g}")
    pd.DataFrame(prow).to_csv(os.path.join(args.out, "paired.csv"), index=False)
    print(f"\nFiles written in {args.out}")


if __name__ == "__main__":
    main()
