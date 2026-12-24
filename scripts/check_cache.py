"""
List which caches of the paper run are present: features/, models/, splits/, results/predictions/.

    python scripts/check_cache.py

With every cache present, run_pipeline.py does not fine-tune or extract anything: it loads the files and
recomputes the fusion, the tables and the figures (typically 15 to 40 minutes). A missing file is rebuilt
by the pipeline. The CNN files (cnn_*.pth) are slow to rebuild on a CPU (hours); the expert files
(expert_*_base_*.pkl and expert_*_calibrated_*.pkl) are rebuilt in minutes from the cached embeddings.
Nothing is modified.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elgmf.config import *                                      # noqa
from elgmf.experts import EXPERT_DEFINITIONS, expert_path, legacy_expert_files

SPLITS = ("train", "val_calib", "val_tune", "test")


def expected():
    feats, cnns, experts = [], [], []
    for k in range(N_FOLDS):
        for s in SPLITS:
            feats += [f"lbp_{s}_fold{k}.npy", f"glcm_{s}_fold{k}.npy"]
            feats += [f"emb_{b}_{s}_fold{k}.npy" for b in CNN_BACKBONES]
            if s != "train":
                feats += [f"focus_{b}_gradcam_{s}_fold{k}.npy" for b in CNN_BACKBONES]
        cnns += [f"cnn_{b}_fold{k}.pth" for b in CNN_BACKBONES]
        for e in EXPERT_DEFINITIONS:
            experts += [os.path.basename(expert_path(e, k)), os.path.basename(expert_path(e, k, calibrated=True))]
    preds = [f"fold{k}.npz" for k in range(N_FOLDS)]
    return feats, cnns, experts, preds


def report(title, folder, names, hint):
    present = [n for n in names if os.path.isfile(os.path.join(folder, n))]
    missing = [n for n in names if n not in present]
    mark = "OK     " if not missing else "MISSING"
    print(f"  [{mark}] {title:<22} {len(present):>3} / {len(names):<3}  {folder}")
    if missing:
        print(f"            first missing: {missing[0]}  ({hint})")
    return not missing


def main():
    feats, cnns, experts, preds = expected()
    print(f"\nProject root: {ROOT}\n")
    ok = [
        report("splits", SPLIT_DIR, ["image_list.csv", "folds.json"], "python scripts/export_splits.py"),
        report("features", FEAT_DIR, feats, "rebuilt by run_pipeline.py"),
        report("CNN models", MODEL_DIR, cnns, "rebuilt by run_pipeline.py; CNN fine-tuning is slow on a CPU"),
        report("expert models", MODEL_DIR, experts, "rebuilt by run_pipeline.py in a few minutes"),
        report("per-image predictions", os.path.join(RESULT_DIR, "predictions"), preds, "written by run_pipeline.py"),
    ]
    old = legacy_expert_files()
    if old:
        print(f"\n  [Note] {len(old)} expert file(s) of the previous protocol are in {MODEL_DIR} (for example {old[0]}).")
        print("         They are ignored. Move them away or delete them.")
    print()
    if all(ok):
        print("Everything is in place: run_pipeline.py only recomputes the fusion, the tables and the figures.")
    elif all(ok[:3]):
        print("The features, the splits and the CNN models are in place: run_pipeline.py trains the missing experts "
              "and recomputes the fusion, the tables and the figures.")
    else:
        print("Some files are missing (see above). Copy them from the folder of the paper run, or let the pipeline rebuild them.")


if __name__ == "__main__":
    main()
