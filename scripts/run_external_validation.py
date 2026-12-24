"""
External validation of ELGMF on an independent cohort.

The five fold models trained on the primary dataset (CNN fine-tuning, SVM / KNN / MLP experts, isotonic
calibration, alpha, beta, r0 and theta tuned on the primary Val-Tune) are applied WITHOUT any retraining or
re-tuning to the images of another dataset, and the methods are compared on those images:
the five experts alone, uniform soft voting (B1), ELGMF, and the temperature-scaled versions.

The cohort is expected to have the same four classes (glioma, meningioma, no tumor, pituitary). The script
accepts any folder layout, either  <root>/<split>/<class>/*.jpg  or  <root>/<class>/*.jpg , and prints
how every folder was understood, so check that table before reading the results.

Before any model is run, every external image is compared with the 7,023 images of the primary dataset
(MD5 fingerprint of the decoded grey-level pixels, same size). Exact duplicates are counted, and the results
are given both on all the images and without the duplicates.

Usage
    python scripts/run_external_validation.py --data D:/datasets/BDNeuro-MRI
    python scripts/run_external_validation.py --data D:/datasets/BDNeuro-MRI --splits all          # all images
    python scripts/run_external_validation.py --data ... --class-map "No Tumor=notumor"          # unusual folder names
    python scripts/run_external_validation.py --data ... --max-images 40 --folds 0               # quick test
    python scripts/run_external_validation.py --self-test                                        # check on the primary data

--self-test applies the same code to the test images of fold 0 of the PRIMARY dataset and compares the
probabilities with the ones saved by run_pipeline.py (results/predictions/fold0.npz). The differences must be
of the order of 1e-6: it proves that this script reproduces the pipeline of the paper (image reading, CNN
embeddings, calibrated experts, Grad-CAM focus, fusion) before it is trusted on another cohort. Run it first.

Time (CPU): about 40 ms per image and fold for the descriptors and the experts, about 100 ms per image and
backbone for Grad-CAM. For the validation and test partitions of BDNeuro-MRI (1,781 images) count about 1 hour,
about 3 hours with --splits all. The embeddings and focus scores are cached in features_external/, so a stopped
run restarts where it stopped.

Output (results/external/<name>/): summary.json, per_fold.csv, overlap.json, fold<k>_predictions.npz
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from elgmf.config import *                                           # noqa
from elgmf.cnn_expert import build_cnn, extract_embeddings
from elgmf.dataset import load_dataset, make_folds
from elgmf.experts import EXPERT_DEFINITIONS, predict_proba, load_expert
from elgmf.features_handcrafted import extract_lbp_batch, extract_glcm_batch
from elgmf.fusion import ELGMFFusion, uniform_soft_voting
from elgmf.gradcam import compute_focus_scores_batch
from elgmf.evalutils import (load_predictions, available_folds, metrics, recalls, fit_temperature,
                             apply_temperature, selective_at_coverage, selective_at_threshold, mean_std)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLIT_WORDS = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
               "test": "test", "testing": "test"}
NOTUMOR_NAMES = {"notumor", "notumour", "notumors", "nontumor", "nontumour", "normal", "healthy", "control",
                 "controls", "nofinding", "nofindings", "negative"}


def norm(s):
    return re.sub(r"[^a-z]", "", s.lower())


def class_of(folder, override):
    if folder in override:
        return override[folder]
    n = norm(folder)
    if "glioma" in n:
        return "glioma"
    if "mening" in n:
        return "meningioma"
    if "pituit" in n:
        return "pituitary"
    if n in NOTUMOR_NAMES:
        return "notumor"
    return None


def discover(root, override):
    """Images of the external cohort with their class and the partition they belong to (if any)."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"{root} is not a folder.")
    rows, seen, unknown = [], {}, set()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        parts = p.relative_to(root).parts[:-1]
        cls, split = None, "all"
        for part in parts:
            c = class_of(part, override)
            if c and cls is None:
                cls, seen[part] = c, c
            w = SPLIT_WORDS.get(norm(part))
            if w and split == "all":
                split = w
        if cls is None:
            unknown.add(parts[0] if parts else "(root)")
            continue
        rows.append((str(p), CLASS_NAMES.index(cls), split))
    if unknown:
        print(f"  Folders ignored (class not recognised): {sorted(unknown)}. Use --class-map if one of them is a class.")
    return rows, seen


def fingerprint(path):
    with Image.open(path) as im:
        a = np.ascontiguousarray(np.asarray(im.convert("L")))
    return hashlib.md5(a.tobytes() + str(a.shape).encode()).hexdigest()


def primary_fingerprints(cache_csv):
    paths, _, _, _ = load_dataset()
    if os.path.isfile(cache_csv):
        with open(cache_csv, newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) == len(paths):
            return [r[1] for r in rows]
    print(f"  Fingerprints of the {len(paths)} primary images (once, about 1 to 2 minutes) ...")
    fps = [fingerprint(p) for p in paths]
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    with open(cache_csv, "w", newline="") as f:
        w = csv.writer(f)
        for p, h in zip(paths, fps):
            w.writerow([os.path.basename(p), h])
    return fps


def cached(path, fn):
    if os.path.isfile(path):
        return np.load(path)
    out = fn()
    np.save(path, out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="folder of the external cohort")
    ap.add_argument("--self-test", action="store_true",
                    help="reproduce fold 0 of the primary dataset with this script and compare with run_pipeline.py")
    ap.add_argument("--name", default="bdneuro", help="short name used for the output folders")
    ap.add_argument("--splits", nargs="+", default=["val", "test"],
                    help="partitions to evaluate (train val test) or 'all' for every image; "
                         "used only when the cohort has such sub-folders")
    ap.add_argument("--class-map", default="", help='extra folder-name to class pairs, e.g. "No Tumor=notumor;Pit=pituitary"')
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--device", default=os.environ.get("ELGMF_DEVICE", "auto"), choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-images", type=int, default=0, help="keep only this many images per class (quick test)")
    a = ap.parse_args()
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    override = dict(kv.split("=", 1) for kv in a.class_map.split(";") if "=" in kv)

    # -- 1. the images ------------------------------------------------------------------------
    if a.self_test:
        a.name, a.folds = "selftest", [a.folds[0] if a.folds else 0]
        all_paths, all_labels, _, _ = load_dataset()
        fold0 = make_folds(all_paths, all_labels)[a.folds[0]]
        paths, y = np.array(all_paths[fold0["test"]]), np.array(all_labels[fold0["test"]], dtype=np.int64)
        rows, base = [(p, int(c), "test") for p, c in zip(paths, y)], DATASET_ROOT
        print(f"\nSelf-test: the {len(paths)} test images of fold {a.folds[0]} of the primary dataset")
    else:
        if not a.data:
            raise SystemExit("Give the folder of the cohort with --data (or use --self-test).")
        base = a.data
        print(f"\nExternal cohort: {a.data}")
        rows, seen = discover(a.data, override)
        if not rows:
            raise SystemExit("No image found.")
        print("  Folder -> class: " + ", ".join(f"'{k}' -> {v}" for k, v in sorted(seen.items())))
        have_splits = {r[2] for r in rows} - {"all"}
        if have_splits and "all" not in a.splits:
            rows = [r for r in rows if r[2] in set(a.splits)]
        print(f"  Partitions found: {sorted({r[2] for r in rows})}")
        if a.max_images:
            keep, cnt = [], {}
            for r in rows:
                cnt[r[1]] = cnt.get(r[1], 0) + 1
                if cnt[r[1]] <= a.max_images:
                    keep.append(r)
            rows = keep
        paths = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.int64)
    print("  Images per class: " + ", ".join(f"{CLASS_NAMES[c]} {int((y == c).sum())}" for c in range(len(CLASS_NAMES))))
    if len(set(y.tolist())) < len(CLASS_NAMES):
        raise SystemExit("A class is missing in the cohort: check the folder names (--class-map).")

    sig = hashlib.sha1("\n".join(sorted(os.path.relpath(p, base) for p in paths)).encode()).hexdigest()[:10]
    cache_dir = os.path.join(ROOT, "features_external", f"{a.name}_{sig}")
    out_dir = os.path.join(RESULT_DIR, "external", a.name)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # -- 2. overlap with the primary dataset ----------------------------------------------------
    if a.self_test:
        dup = np.ones(len(paths), bool)
    else:
        print("\nOverlap with the primary dataset ...")
        fp_pri = primary_fingerprints(os.path.join(ROOT, "features_external", "primary_fingerprints.csv"))
        fp_ext = [fingerprint(p) for p in paths]
        pri_set = set(fp_pri)
        dup = np.array([h in pri_set for h in fp_ext])
        n_internal = len(fp_ext) - len(set(fp_ext))
        overlap = dict(n_external=int(len(paths)), n_exact_duplicates_of_primary=int(dup.sum()),
                       n_identical_pairs_inside_external=int(n_internal), splits=sorted({r[2] for r in rows}),
                       duplicate_files=[os.path.relpath(p, a.data) for p in paths[dup]][:200],
                       note="MD5 of the decoded grey-level pixels and the image shape; re-encoded or resized copies are not detected")
        with open(os.path.join(out_dir, "overlap.json"), "w") as f:
            json.dump(overlap, f, indent=1)
        print(f"  {int(dup.sum())} of the {len(paths)} external images are exact pixel duplicates of a primary image; "
              f"{n_internal} duplicated images inside the external cohort.")

    # -- 3. handcrafted descriptors (do not depend on the fold) -------------------------------------
    t0 = time.time()
    lbp = cached(os.path.join(cache_dir, "lbp.npy"), lambda: extract_lbp_batch(paths))
    glcm = cached(os.path.join(cache_dir, "glcm.npy"), lambda: extract_glcm_batch(paths))
    print(f"  LBP and GLCM descriptors ready ({time.time() - t0:.0f}s)")

    # -- 4. the five fold models ------------------------------------------------------------------
    todo = a.folds if a.folds is not None else available_folds()
    results, per_fold = {}, []
    for k in todo:
        t0 = time.time()
        P = load_predictions(k)
        names = [str(x) for x in P["expert_names"]]
        cnn_names = [str(x) for x in P["cnn_expert_names"]]
        alpha, beta, theta, r0 = float(P["alpha"]), float(P["beta"]), float(P["theta"]), float(P["r0"])
        print(f"\n=== fold {k}: alpha {alpha}, beta {beta}, theta {theta:.2f}, r0 {r0:.3f} ===")
        probs, focus = {}, {}
        for e in names:
            feat_key, _ = EXPERT_DEFINITIONS[e]
            calib = load_expert(e, k)
            if feat_key == "lbp":
                X = lbp
            elif feat_key == "glcm":
                X = glcm
            else:
                model, _ = build_cnn(feat_key, len(CLASS_NAMES), pretrained=False)
                model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"cnn_{feat_key}_fold{k}.pth"), map_location=device))
                model = model.to(device).eval()
                f_emb = os.path.join(cache_dir, f"emb_{feat_key}_fold{k}.npy")
                X = cached(f_emb, lambda: extract_embeddings(model, feat_key, paths, y, device=device)[0])
                focus[e] = cached(os.path.join(cache_dir, f"focus_{feat_key}_fold{k}.npy"),
                                  lambda: compute_focus_scores_batch(model, feat_key, paths, device=device))
                model.cpu()
                del model
            probs[e] = predict_proba(calib, X)
            print(f"  {e:<17} macro-F1 {metrics(probs[e], y)['Macro_F1']*100:6.2f}")

        plist = [probs[n] for n in names]
        fus = ELGMFFusion(alpha=alpha, beta=beta, r0=r0, expert_names=names, cnn_expert_names=cnn_names)
        P_el, W = fus.predict_proba(plist, {e: focus[e] for e in cnn_names})
        T_el = fit_temperature(P["P_ELGMF_tune"], P["y_tune"])
        P_b1 = uniform_soft_voting(plist)
        T_b1 = fit_temperature(np.mean([P["tune_" + n] for n in names], axis=0), P["y_tune"])
        methods = {n: probs[n] for n in names}
        methods.update({"B1_Uniform": P_b1, "B1_Uniform+T": apply_temperature(P_b1, T_b1),
                        "ELGMF": P_el, "ELGMF+T": apply_temperature(P_el, T_el)})
        cov_el, sacc_el = selective_at_threshold(P_el, y, theta)
        keep = ~dup
        rec_all = {}
        for m, Pm in methods.items():
            for tag, mask in (("all", np.ones(len(y), bool)), ("no_dup", keep)):
                if mask.sum() == 0 or (tag == "no_dup" and dup.sum() == 0):
                    continue
                r = metrics(Pm[mask], y[mask])
                row = dict(fold=k, method=m, subset=tag, n=int(mask.sum()), macro_f1=r["Macro_F1"],
                           balanced_accuracy=r["Balanced_Accuracy"], accuracy=r["Accuracy"], ece=r["ECE"],
                           brier=r["Brier"], nll=r["NLL"])
                if m.startswith("ELGMF") and not m.endswith("+T") or m.startswith("B1_Uniform") and not m.endswith("+T"):
                    c, s = selective_at_threshold(Pm[mask], y[mask], theta)
                    row.update(coverage_at_theta=c, selective_accuracy_at_theta=s)
                row["selective_accuracy_matched_coverage"] = selective_at_coverage(
                    Pm[mask], y[mask], selective_at_threshold(P_el[mask], y[mask], theta)[0])
                if m == "ELGMF":
                    row.update({f"recall_{CLASS_NAMES[c]}": v for c, v in enumerate(recalls(Pm[mask], y[mask]))})
                per_fold.append(row)
        np.savez_compressed(os.path.join(out_dir, f"fold{k}_predictions.npz"), y=y, paths=np.array(
            [os.path.relpath(p, base) for p in paths]), duplicate_of_primary=dup, theta=theta, alpha=alpha,
            beta=beta, r0=r0, W_ELGMF=W, **{"P_" + m.replace("+", "_"): Pm.astype(np.float32) for m, Pm in methods.items()},
            **{"focus_" + e: focus[e] for e in cnn_names})
        print(f"  ELGMF: macro-F1 {metrics(P_el, y)['Macro_F1']*100:.2f}, ECE {metrics(P_el, y)['ECE']*100:.2f}, "
              f"coverage {cov_el*100:.1f}%, accuracy on accepted {sacc_el*100:.2f}%   ({time.time()-t0:.0f}s)")
        if a.self_test:
            ref = {n: P["test_" + n] for n in names}
            ref.update({"B1_Uniform": P["P_B1_Uniform"], "ELGMF": P["P_ELGMF"]})
            print("\n  Self-test: largest absolute difference with results/predictions/fold%d.npz" % k)
            worst = 0.0
            for m, Pr in ref.items():
                d = float(np.abs(methods[m] - Pr).max())
                worst = max(worst, d)
                print(f"    {m:<18} {d:.2e}")
            print("  SELF-TEST " + ("PASSED: this script reproduces the pipeline of the paper."
                                   if worst < 1e-3 else
                                   "FAILED: differences larger than 1e-3. Do not trust the external results before this is fixed "
                                   "(library versions, different image files, models/ not the ones of the paper run?)."))

    if a.self_test:
        return

    # -- 5. summary -----------------------------------------------------------------------------------
    with open(os.path.join(out_dir, "per_fold.csv"), "w", newline="") as f:
        keys = sorted({k_ for r in per_fold for k_ in r}, key=lambda s: (s not in ("fold", "method", "subset", "n"), s))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(per_fold)
    summary = {"n_images": int(len(y)), "n_exact_duplicates": int(dup.sum()), "folds": todo, "methods": {}}
    in_dist = {}
    for k in todo:
        P = load_predictions(k)
        for m, key in (("ELGMF", "P_ELGMF"), ("B1_Uniform", "P_B1_Uniform")):
            r = metrics(P[key], P["y_test"])
            in_dist.setdefault(m, []).append((r["Macro_F1"], r["ECE"]))
    for tag in ("all", "no_dup"):
        rr = [r for r in per_fold if r["subset"] == tag]
        if not rr:
            continue
        summary["methods"][tag] = {}
        print(f"\n=== external cohort, {'all images' if tag == 'all' else 'without exact duplicates'} "
              f"(mean ± std over the {len(todo)} fold models) ===")
        print(f"{'method':<20}{'Macro-F1 (%)':>16}{'ECE (%)':>14}{'Acc. matched cov. (%)':>24}")
        for m in [n for n in dict.fromkeys(r["method"] for r in rr)]:
            v = [r for r in rr if r["method"] == m]
            s = {}
            for key in ("macro_f1", "ece", "balanced_accuracy", "selective_accuracy_matched_coverage"):
                s[key] = mean_std([r[key] for r in v])
            for key in ("coverage_at_theta", "selective_accuracy_at_theta"):
                if key in v[0]:
                    s[key] = mean_std([r[key] for r in v])
            summary["methods"][tag][m] = {k_: dict(mean=a_, std=b_) for k_, (a_, b_) in s.items()}
            print(f"{m:<20}{s['macro_f1'][0]:>10.2f} ± {s['macro_f1'][1]:<4.2f}{s['ece'][0]:>8.2f} ± {s['ece'][1]:<4.2f}"
                  f"{s['selective_accuracy_matched_coverage'][0]:>16.2f} ± {s['selective_accuracy_matched_coverage'][1]:<4.2f}")
    summary["in_distribution_reference"] = {m: dict(macro_f1=mean_std([a_ for a_, _ in v]), ece=mean_std([b_ for _, b_ in v]))
                                             for m, v in in_dist.items()}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\nPrimary-dataset reference (test folds): " + "; ".join(
        f"{m} F1 {v['macro_f1'][0]:.2f}, ECE {v['ece'][0]:.2f}" for m, v in summary["in_distribution_reference"].items()))
    print(f"\nFiles written in {out_dir}.")


if __name__ == "__main__":
    main()
