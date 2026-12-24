"""
Write splits/image_list.csv and splits/folds.json (the exact folds of the paper), and check that the
cached features (features/*.npy) still match the folds.

Run it once, on the machine that produced the features, before publishing the repository:

    python scripts/export_splits.py            # scan the dataset, write splits/, verify the caches
    python scripts/export_splits.py --no-verify

What it does
  1. scans Training/ and Testing/ exactly like run_pipeline.py (file-system order),
  2. builds the five folds (StratifiedKFold, seed 42),
  3. writes splits/image_list.csv and splits/folds.json,
  4. if features/ exists: checks the number of rows of every cached array against the folds, and
     recomputes the GLCM vector of a few random training images to prove that the cached rows belong
     to the images at the same position (so the folds and the caches are aligned).
Nothing in features/ or models/ is modified.
"""
import argparse
import os
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
os.environ["ELGMF_USE_SAVED_SPLITS"] = "0"      # this script must scan the folders

import numpy as np

from elgmf.config import *                      # noqa
from elgmf.dataset import load_dataset, make_folds
from elgmf.features_handcrafted import extract_glcm_single
from elgmf.splits import export_splits, relative_paths, checksum


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-verify", action="store_true", help="do not compare with features/")
    ap.add_argument("--samples", type=int, default=4, help="images recomputed per fold for the alignment check")
    args = ap.parse_args()

    paths, labels, class_names, _ = load_dataset()
    folds = make_folds(paths, labels)
    rel = relative_paths(paths, DATASET_ROOT)

    # The order in which the folders are scanned depends on the file system; it is saved so that every
    # other machine (Linux, Kaggle, Colab) builds the same folds.
    print(f"\n{len(paths)} images scanned in the order of this machine.")

    csv_path, json_path = export_splits(paths, labels, folds, DATASET_ROOT)
    print(f"\nWritten: {csv_path}\n         {json_path}")
    print(f"image_list sha256: {checksum(rel, labels)}")

    if args.no_verify:
        return
    if not os.path.isdir(FEAT_DIR) or not any(f.endswith(".npy") for f in os.listdir(FEAT_DIR)):
        print("\nNo cached features found: alignment check skipped.")
        return

    print("\nChecking the cached features against the folds ...")
    bad = 0
    rng = np.random.RandomState(0)
    for k, fold in enumerate(folds):
        for split in ("train", "val_calib", "val_tune", "test"):
            for name in ("lbp", "glcm"):
                f = os.path.join(FEAT_DIR, f"{name}_{split}_fold{k}.npy")
                if not os.path.isfile(f):
                    continue
                n = np.load(f, mmap_mode="r").shape[0]
                if n != len(fold[split]):
                    print(f"  MISMATCH fold {k} {split} {name}: {n} cached rows, {len(fold[split])} images in the fold")
                    bad += 1
        f = os.path.join(FEAT_DIR, f"glcm_train_fold{k}.npy")
        if os.path.isfile(f):
            cached = np.load(f, mmap_mode="r")
            pick = rng.choice(len(fold["train"]), size=min(args.samples, len(fold["train"])), replace=False)
            for j in pick:
                v = extract_glcm_single(paths[fold["train"][j]])
                if not np.allclose(v, cached[j], rtol=1e-4, atol=1e-5):
                    print(f"  MISMATCH fold {k}: GLCM of {rel[fold['train'][j]]} differs from cached row {j}")
                    bad += 1
    if bad == 0:
        print("  OK: the cached features are aligned with the folds (row counts and recomputed GLCM vectors).")
    else:
        print(f"  {bad} problem(s): do NOT publish splits/ yet. The scan order of this machine is probably not the one "
              f"that produced features/. Check the dataset folder before going further.")
        sys.exit(1)


if __name__ == "__main__":
    main()
