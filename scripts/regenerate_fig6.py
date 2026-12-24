#!/usr/bin/env python3
"""Qualitative Grad-CAM figure of the manuscript (Fig. 12, file fig6_gradcam_fold0.pdf).

    python scripts/regenerate_fig6.py                 # fold 0, writes figures/fig6_gradcam_fold0.pdf and .png
    python scripts/regenerate_fig6.py --fold 0 --out figures/manuscript

What it needs: results/predictions/fold0.npz (written by scripts/run_pipeline.py), the three fine-tuned CNNs of the
fold (models/cnn_<backbone>_fold0.pth) and the images (splits/image_list.csv + the dataset folder). Nothing is
retrained and no feature is extracted: the decision, the fused confidence, the theta of the fold, the class and
probability of each expert and the focus scores R_i are the saved values of the final run, so that the numbers
printed in the figure and quoted in its caption are those of the tables.

The three images are the middle one, in test order, of each category: accepted and correct, accepted and incorrect,
rejected. They are not chosen by hand. The heat map is the Grad-CAM map of the fine-tuned network for the class that
its softmax head predicts (the same maps as the focus scores of the cache); the class printed under it is the
prediction of the expert built on that network (the SVM fitted on its features). The script recomputes R_i from the
network and compares it with the saved value, so that a mismatch between the figure and the tables is reported.

The figure is drawn at the size at which it is printed (5.73 in wide, 0.82 of the text width of the journal class), so
that LaTeX does not scale it and the text keeps its size (7.5 to 8 pt).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from elgmf import figcommon as C
from elgmf.cnn_expert import build_cnn
from elgmf.config import CLASS_NAMES, DATASET_ROOT, FIG_DIR, IMG_SIZE, MODEL_DIR, RESULT_DIR, SPLIT_DIR
from elgmf.dataset import get_val_transform
from elgmf.gradcam import GradCAM, compute_focus_score

EXPERTS = [("mobilenet_svm", "mobilenet_v2", "E3", "MobileNetV2"),
           ("efficientnet_svm", "efficientnet_b0", "E4", "EfficientNet-B0"),
           ("squeezenet_svm", "squeezenet1_0", "E5", "SqueezeNet")]
HANDCRAFTED = ["lbp_knn", "glcm_mlp"]
NICE = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumor", "pituitary": "Pituitary"}
GREEN, RED, BLUE = "#1E7B3A", "#C0392B", "#1B3A57"
FIG_W = 0.82 * 6.9894          # inches: 0.82 of the text width of the journal class


def image_paths():
    """Absolute path of every image, in the order of splits/image_list.csv (the order of the saved indices)."""
    csv_path = os.path.join(SPLIT_DIR, "image_list.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} not found: run scripts/export_splits.py or copy the splits/ folder.")
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [os.path.join(DATASET_ROOT, *r["relative_path"].split("/")) for r in rows]


def pick_cases(z):
    """Middle case, in test order, of each category (as in the previous version of the figure)."""
    dec = np.asarray(z["decisions"])
    pred = np.asarray(z["P_ELGMF"]).argmax(1)
    y = np.asarray(z["y_test"])
    accepted = dec != -1
    cats = [("Accepted, correct", accepted & (pred == y)),
            ("Accepted, incorrect", accepted & (pred != y)),
            ("Rejected", ~accepted)]
    out = []
    for name, m in cats:
        pos = np.where(m)[0]
        if len(pos) == 0:
            print(f"  [{name}] no case in this fold")
            continue
        out.append((name, int(pos[len(pos) // 2]), int(len(pos))))
    return out


def load_cnn(backbone, fold, device):
    path = os.path.join(MODEL_DIR, f"cnn_{backbone}_fold{fold}.pth")
    if not os.path.exists(path):
        raise SystemExit(f"Model not found: {path}")
    model, _ = build_cnn(backbone, n_classes=len(CLASS_NAMES), pretrained=False)
    try:
        state = torch.load(path, map_location=device, weights_only=True)      # tensors only, no code is run
    except TypeError:                                                         # PyTorch older than 1.13
        state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default=FIG_DIR)
    ap.add_argument("--tol", type=float, default=0.05, help="largest accepted gap between the recomputed R_i and the saved one")
    args = ap.parse_args()

    npz = os.path.join(RESULT_DIR, "predictions", f"fold{args.fold}.npz")
    if not os.path.exists(npz):
        raise SystemExit(f"{npz} not found: run scripts/run_pipeline.py first.")
    z = np.load(npz, allow_pickle=True)
    theta = float(z["theta"])
    paths = image_paths()
    cases = pick_cases(z)
    device = torch.device("cpu")
    transform = get_val_transform()
    models = {bb: load_cnn(bb, args.fold, device) for _, bb, _, _ in EXPERTS}

    print(f"Fold {args.fold}: theta* = {theta:.3f}; {len(z['y_test'])} test images")
    rows, worst = [], 0.0
    for cname, pos, n_cat in cases:
        ds_idx = int(z["idx_test"][pos])
        img = Image.open(paths[ds_idx]).convert("RGB")
        shown = np.asarray(img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float64) / 255.0
        tensor = transform(img).unsqueeze(0).to(device)
        y = int(z["y_test"][pos])
        dec = int(z["decisions"][pos])
        pe = int(np.asarray(z["P_ELGMF"])[pos].argmax())
        conf = float(z["confidence"][pos])
        row = dict(name=cname, pos=pos, ds_idx=ds_idx, path=paths[ds_idx], y=y, dec=dec, pred=pe, conf=conf,
                   img=shown, panels=[])
        print(f"\n[{cname}] position {pos} of {n_cat} such images (test order), dataset index {ds_idx}, "
              f"{os.path.relpath(paths[ds_idx], DATASET_ROOT)}")
        print(f"   true class {CLASS_NAMES[y]}; ELGMF {'REJECTED' if dec == -1 else CLASS_NAMES[dec]}; Conf(x) = {conf:.3f}"
              f" ({'<' if dec == -1 else '>'} theta* = {theta:.3f})")
        for hc in HANDCRAFTED:
            pr = np.asarray(z["test_" + hc])[pos]
            print(f"   {hc:<17} predicts {CLASS_NAMES[int(pr.argmax())]:<10} with probability {pr.max():.3f}")
        for ename, bb, tag, nice in EXPERTS:
            pr = np.asarray(z["test_" + ename])[pos]
            saved_r = float(np.asarray(z["focus_test_" + ename])[pos])
            cam_obj = GradCAM(models[bb], bb)
            try:
                cam, head_cls = cam_obj.generate(tensor.clone())
            finally:
                cam_obj.remove()
            r_new = compute_focus_score(cam)
            worst = max(worst, abs(r_new - saved_r))
            flag = "" if abs(r_new - saved_r) <= args.tol else "   <-- differs from the saved focus score"
            print(f"   {ename:<17} predicts {CLASS_NAMES[int(pr.argmax())]:<10} with probability {pr.max():.3f}; "
                  f"R_i saved {saved_r:.2f}, recomputed {r_new:.2f}; softmax head of the network: {CLASS_NAMES[head_cls]}{flag}")
            row["panels"].append(dict(tag=tag, nice=nice, cam=cam, pred=int(pr.argmax()), prob=float(pr.max()), r=saved_r))
        rows.append(row)
    print(f"\nLargest gap between recomputed and saved R_i: {worst:.3f}")

    # -- figure, drawn at its printed size ------------------------------------------------------------------
    font = C.apply_style()
    plt.rcParams["font.family"] = [font, "DejaVu Sans"]       # DejaVu Sans only supplies the check mark
    pw = 1.17                                                                     # side of a panel (in)
    gx, left = 0.075, 0.27
    title_h, text_h, gy = 0.21, 0.285, 0.055
    W = left + 4 * pw + 3 * gx + 0.03
    H = title_h + len(rows) * (pw + text_h + gy)
    fig = plt.figure(figsize=(W, H))
    fx = lambda x: x / W
    fy = lambda y: y / H

    def axes_at(col, row):
        x = left + col * (pw + gx)
        top = H - title_h - row * (pw + text_h + gy)
        return fig.add_axes([fx(x), fy(top - pw), fx(pw), fy(pw)]), x, top - pw

    titles = ["Input image"] + [f"{p[3]} ({p[2]})" for p in EXPERTS]
    for col, t in enumerate(titles):
        x = left + col * (pw + gx)
        fig.text(fx(x + pw / 2), fy(H - 0.015), t, ha="center", va="top", fontsize=7.8, fontweight="bold", color=C.INK)

    for r, row in enumerate(rows):
        ax, x0, ybot = axes_at(0, r)
        ax.imshow(row["img"])
        ax.axis("off")
        fig.text(fx(0.105), fy(ybot + pw / 2), row["name"], rotation=90, ha="center", va="center", fontsize=7.6,
                 fontweight="bold", color=C.INK)
        fig.text(fx(0.215), fy(ybot + pw / 2), f"true class: {NICE[CLASS_NAMES[row['y']]]}", rotation=90, ha="center",
                 va="center", fontsize=7.5, color=C.INK2)
        if row["dec"] == -1:
            l1, c1 = "ELGMF: rejected", RED
            l2 = f"Conf {row['conf']:.3f} < \u03b8* = {theta:.3f}"
        else:
            ok = row["dec"] == row["y"]
            mark = "\u2713" if ok else "\u00d7"
            l1 = f"ELGMF: {mark} {NICE[CLASS_NAMES[row['dec']]]}"
            c1 = GREEN if ok else RED
            l2 = f"Conf {row['conf']:.3f} > \u03b8* = {theta:.3f}"
        fig.text(fx(x0 + pw / 2), fy(ybot - 0.025), l1, ha="center", va="top", fontsize=7.5, fontweight="bold", color=c1)
        fig.text(fx(x0 + pw / 2), fy(ybot - 0.025 - 0.125), l2, ha="center", va="top", fontsize=7.5, color=C.INK2)
        for c, p in enumerate(row["panels"], start=1):
            ax, x0, ybot = axes_at(c, r)
            heat = cm.jet(p["cam"])[:, :, :3]
            ax.imshow(np.clip(0.5 * row["img"] + 0.5 * heat, 0, 1))
            ax.axis("off")
            ok = p["pred"] == row["y"]
            mark = "\u2713" if ok else "\u00d7"
            fig.text(fx(x0 + pw / 2), fy(ybot - 0.025),
                     f"{mark} {NICE[CLASS_NAMES[p['pred']]]}", ha="center", va="top",
                     fontsize=7.5, fontweight="bold", color=GREEN if ok else RED)
            fig.text(fx(x0 + pw / 2), fy(ybot - 0.025 - 0.125), f"$R_i$ = {p['r']:.2f}", ha="center", va="top",
                     fontsize=7.5, color=C.INK2)

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"fig6_gradcam_fold{args.fold}")
    fig.savefig(stem + ".pdf", facecolor="white")
    fig.savefig(stem + ".png", dpi=400, facecolor="white")
    print(f"\nFigure size {W:.3f} x {H:.3f} in. Written: {stem}.pdf and {stem}.png")
    print("Copy the PDF to the figures/ folder of the manuscript (Overleaf).")


if __name__ == "__main__":
    main()
