"""
ELGMF - fixed image list and fold indices.

The folds of the paper are generated with StratifiedKFold (seed 42) from the list of images in
the order in which the folders are scanned. That order depends on the file system, so the exact
list is saved once in splits/image_list.csv (scripts/export_splits.py) and read back by
dataset.load_dataset(). The fold indices are saved in splits/folds.json.

image_list.csv   index, relative_path, label, class      (relative to the dataset root, '/' separators)
folds.json       {"seed", "n_folds", "n_images", "image_list_sha256", "folds": [{"train": [...], ...}]}
"""

import csv
import hashlib
import json
import os

import numpy as np

from elgmf.config import SPLIT_DIR, SEED, N_FOLDS, CLASS_NAMES

IMAGE_LIST = os.path.join(SPLIT_DIR, "image_list.csv")
FOLDS_JSON = os.path.join(SPLIT_DIR, "folds.json")
ROLES = ("train", "val_calib", "val_tune", "test")


def relative_paths(paths, dataset_root):
    """Paths relative to the dataset root, with '/' separators."""
    root = os.path.abspath(dataset_root)
    return [os.path.relpath(os.path.abspath(p), root).replace(os.sep, "/") for p in paths]


def checksum(rel_paths, labels):
    h = hashlib.sha256()
    for r, l in zip(rel_paths, labels):
        h.update(f"{r}\t{int(l)}\n".encode("utf-8"))
    return h.hexdigest()


def export_splits(paths, labels, folds, dataset_root, out_dir=SPLIT_DIR, class_names=CLASS_NAMES):
    """Write image_list.csv and folds.json. Returns the two paths."""
    os.makedirs(out_dir, exist_ok=True)
    rel = relative_paths(paths, dataset_root)
    csv_path = os.path.join(out_dir, "image_list.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["index", "relative_path", "label", "class"])
        for i, (r, l) in enumerate(zip(rel, labels)):
            w.writerow([i, r, int(l), class_names[int(l)]])
    meta = {
        "seed": SEED, "n_folds": len(folds), "n_images": int(len(labels)),
        "image_list_sha256": checksum(rel, labels),
        "folds": [{r: [int(i) for i in fold[r]] for r in ROLES} for fold in folds],
    }
    json_path = os.path.join(out_dir, "folds.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return csv_path, json_path


def load_saved_image_list(dataset_root, class_names=CLASS_NAMES, csv_path=None):
    """
    Read splits/image_list.csv. Returns (paths, labels) with absolute paths under dataset_root,
    or None when the file does not exist. Raises FileNotFoundError when images are missing.
    """
    csv_path = csv_path or IMAGE_LIST
    if not os.path.isfile(csv_path):
        return None
    rel, labels = [], []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rel.append(row["relative_path"])
            labels.append(int(row["label"]))
    paths = [os.path.join(dataset_root, *r.split("/")) for r in rel]
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of the {len(paths)} images listed in {csv_path} were not found under "
            f"{dataset_root} (first: {missing[0]}).\n"
            f"Check the dataset folder (ELGMF_DATA_DIR) or set ELGMF_USE_SAVED_SPLITS=0 to scan the folders.")
    return np.array(paths), np.array(labels, dtype=np.int64)


def load_saved_folds(n_images, n_folds=N_FOLDS, json_path=None):
    """Read splits/folds.json. Returns a list of dicts of numpy arrays, or None."""
    json_path = json_path or FOLDS_JSON
    if not os.path.isfile(json_path):
        return None
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("n_images") != n_images or meta.get("n_folds") != n_folds:
        return None
    return [{r: np.array(fold[r], dtype=np.int64) for r in ROLES} for fold in meta["folds"]]
