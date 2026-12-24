"""
Deep-ensemble baseline (B7) for ELGMF  (Lakshminarayanan, Pritzel and Blundell, NeurIPS 2017).

In every fold, M copies of the same CNN are fine-tuned INDEPENDENTLY, with the recipe of the ELGMF CNN
experts (same Train / Val-Calib split, same optimiser, epochs, early stopping on Val-Calib). The members
differ by the random initialisation of the classification head, the order of the mini-batches and the
random augmentation (seed = SEED_BASE * (fold + 1) + member). Their softmax outputs are stored; the
ensemble is the average of the members. scripts/analyze_deep_ensemble.py builds the comparison with ELGMF.

Usage
    python scripts/run_deep_ensemble.py                       # EfficientNet-B0, 3 members, 5 folds (15 fine-tunings)
    python scripts/run_deep_ensemble.py --folds 0 --members 1 # time one fine-tuning first
    python scripts/run_deep_ensemble.py --device cuda         # GPU (Kaggle / Colab): 5 to 15 minutes per member

The script is resumable: a member whose file results/deep_ensemble/<backbone>/fold<k>_member<m>.npz exists is
skipped, so it can be stopped and restarted at any time. Nothing of the ELGMF run is touched (the members
are saved in models/deep_ensemble/).

Cost: on our CPU-only workstation the 15 fine-tunings of EfficientNet-B0 took 24.10 hours in total, with a median of
57.8 minutes per member; on a free Kaggle / Colab GPU one member takes a few minutes.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import elgmf.cnn_expert as ce
from elgmf.config import *                                   # noqa
from elgmf.dataset import load_dataset, make_folds
from elgmf.cnn_expert import finetune_cnn, predict_head_proba

SEED_BASE = 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="efficientnet_b0", choices=CNN_BACKBONES)
    ap.add_argument("--members", type=int, default=3, help="members per fold (M)")
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--epochs", type=int, default=FINETUNE_EPOCHS,
                    help=f"maximum number of epochs (paper recipe: {FINETUNE_EPOCHS}, early stopping on Val-Calib)")
    ap.add_argument("--device", default=os.environ.get("ELGMF_DEVICE", "auto"), choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "deep_ensemble"))
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    a = ap.parse_args()

    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    ce.FINETUNE_EPOCHS = a.epochs                          # the training loop reads this module-level value
    out_dir = os.path.join(a.out, a.backbone)
    model_dir = os.path.join(MODEL_DIR, "deep_ensemble")
    os.makedirs(out_dir, exist_ok=True)

    paths, labels, class_names, _ = load_dataset()
    folds = make_folds(paths, labels)
    todo = [(k, m) for k in a.folds for m in range(a.members)
            if not os.path.isfile(os.path.join(out_dir, f"fold{k}_member{m}.npz"))]
    print(f"\nDeep ensemble: {a.backbone}, {a.members} members, folds {a.folds}, device {device}, "
          f"max {a.epochs} epochs")
    print(f"{len(todo)} fine-tuning(s) to run, {len(a.folds) * a.members - len(todo)} already done.")

    t_start, done = time.time(), 0
    for k, m in todo:
        fold = folds[k]
        seed = a.seed_base * (k + 1) + m
        fn = os.path.join(out_dir, f"fold{k}_member{m}.npz")
        print(f"\n--- fold {k}, member {m} (seed {seed}) ---")
        t0 = time.time()
        model, _, hist = finetune_cnn(
            a.backbone, paths[fold["train"]], labels[fold["train"]],
            paths[fold["val_calib"]], labels[fold["val_calib"]],
            n_classes=len(class_names), fold_idx=k, device=device,
            tag=f"_de{m}", seed=seed, save_dir=model_dir)
        train_time = time.time() - t0
        out = dict(backbone=a.backbone, fold=np.int32(k), member=np.int32(m), seed=np.int64(seed),
                   train_time=np.float64(hist.get("train_time", train_time)),
                   best_val_acc=np.float64(hist.get("best_val_acc", np.nan)))
        for split in ("val_calib", "val_tune", "test"):
            probs, _ = predict_head_proba(model, a.backbone, paths[fold[split]], device=device)
            out["probs_" + split] = probs.astype(np.float32)
            out["idx_" + split] = fold[split]
            out["y_" + split] = labels[fold[split]]
        np.savez_compressed(fn, **out)
        acc = float((out["probs_test"].argmax(1) == out["y_test"]).mean())
        done += 1
        el = time.time() - t_start
        eta = el / done * (len(todo) - done)
        print(f"  member saved: test accuracy {acc:.4f}; elapsed {el/3600:.2f} h, remaining about {eta/3600:.2f} h")
        model.cpu()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nAll requested members are done. Next: python scripts/analyze_deep_ensemble.py "
          f"--backbone {a.backbone} --members {a.members}")


if __name__ == "__main__":
    main()
