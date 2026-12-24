"""
Stress test of ELGMF under controlled acquisition shifts. Inference only: nothing is retrained, re-tuned or re-calibrated.

The test images of every fold are degraded (7 families x 3 severities, see elgmf/corruptions.py), read by the five
experts of that fold exactly as run_pipeline.py reads the clean images, and the OUTPUTS OF THE EXPERTS are saved: the
calibrated probabilities of the five experts and the Grad-CAM focus scores of the three CNN experts. The fusion methods
(ELGMF, uniform voting, stacking, ...) are not run here: scripts/analyze_corruption_stress.py applies them afterwards to
the saved outputs, with alpha, beta, theta, r0, temperatures and stacking weights fitted on the CLEAN Val-Tune images,
as a deployed system would have them. Each image is read by the models of its own fold only (the five test partitions
are disjoint), so one condition costs one pass over the 7,023 images.

Usage (from the project root, in the environment that runs the pipeline)
    python scripts/run_corruption_stress.py --list                      # the 21 conditions
    python scripts/run_corruption_stress.py --self-test                 # FIRST: proves that the chain reproduces run_pipeline.py
    python scripts/run_corruption_stress.py --every 50 --severities 2   # quick test of the whole chain (about 140 images)
    python scripts/run_corruption_stress.py --severities 2 --no-focus   # step 1: middle severity, without Grad-CAM
    python scripts/run_corruption_stress.py --no-focus                  # step 2: the other severities, without Grad-CAM
    python scripts/run_corruption_stress.py --severities 2              # step 3: Grad-CAM of the middle severity
    python scripts/run_corruption_stress.py                             # everything, Grad-CAM included
    python scripts/run_corruption_stress.py --status                    # what is done

Every unit (condition x fold) is saved as soon as it is finished and is skipped when the script is started again, so
the run can be stopped (Ctrl+C) and resumed at any time. The Grad-CAM scores are the slow part: without --no-focus the
focus of every image is computed for the three CNN experts. A run with --no-focus can be completed later by running the
same command without it: only the focus scores are then computed.

Time (CPU), from the figures of run_external_validation.py: about 75 ms per image for the degradation, the descriptors
and the five experts (about 9 minutes for the 7,023 images of one condition), and about 100 ms per image and backbone for
Grad-CAM (about 35 minutes per condition). The script prints the real time of every unit and an estimate of the rest.

Output (results/stress/<condition>/fold<k>.npz): P_experts (M, N, C), focus (3, N), y_test, idx_test, names.
Send results/stress/ back (about 15 MB for the 21 conditions).
"""
import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from elgmf import corruptions as C
from elgmf.cnn_expert import build_cnn, extract_embeddings
from elgmf.config import CLASS_NAMES, CNN_BACKBONES, MODEL_DIR, RESULT_DIR
from elgmf.dataset import load_dataset, make_folds
from elgmf.evalutils import available_folds, load_predictions
from elgmf.experts import EXPERT_DEFINITIONS, load_expert, predict_proba
from elgmf.features_handcrafted import extract_glcm_batch, extract_lbp_batch
from elgmf.gradcam import compute_focus_scores_batch

SEC_PER_IMAGE_EXPERTS = 0.075      # degradation + descriptors + five experts (from run_external_validation.py)
SEC_PER_IMAGE_FOCUS = 0.30         # Grad-CAM of the three backbones, 0.1 s each
SELF_TEST_EVERY = 12


# -- small helpers ------------------------------------------------------------------------------

def save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_npz(path, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def expert_layout():
    names = list(EXPERT_DEFINITIONS.keys())
    cnn = [n for n in names if EXPERT_DEFINITIONS[n][0] in CNN_BACKBONES]
    return names, cnn


def out_dir_of(a):
    if a.out:
        return a.out
    if a.self_test:
        return os.path.join(RESULT_DIR, "stress_selftest")
    return os.path.join(RESULT_DIR, "stress" + (f"_every{a.every}" if a.every > 1 else ""))


def conditions_of(a):
    return [f"{fam}_{lv}" for lv in a.severities for fam in a.families]


def fmt_time(s):
    s = int(round(s))
    return f"{s // 3600} h {s % 3600 // 60:02d} min" if s >= 3600 else f"{s // 60} min {s % 60:02d} s"


# -- --list and --status ------------------------------------------------------------------------

def show_list():
    print("\nConditions (the severity 2 of every family is the middle one):\n")
    for c in C.CONDITIONS:
        print(f"  {c:<10} {C.describe(c)}")
    print("\n  identity   pixels unchanged, written as PNG (used by --self-test)")


def show_status(out):
    print(f"\nState of {out}  (P = probabilities saved, F = probabilities and Grad-CAM focus, . = not done)\n")
    print(f"  {'condition':<10} " + " ".join(f"fold{k}" for k in range(5)))
    for c in C.CONDITIONS:
        marks = []
        for k in range(5):
            f = os.path.join(out, c, f"fold{k}.npz")
            if not os.path.isfile(f):
                marks.append("  .  ")
                continue
            try:
                z = np.load(f, allow_pickle=False)
                marks.append("  F  " if bool(z["focus_available"]) else "  P  ")
            except Exception:
                marks.append("  ?  ")
        print(f"  {c:<10} " + " ".join(marks))
    print()


# -- one unit = one condition x one fold ------------------------------------------------------------

def process_unit(cond, k, ctx, a):
    fam, lv = C.parse_condition(cond)
    names, cnn_names, device = ctx["names"], ctx["cnn_names"], ctx["device"]
    sel = np.arange(len(ctx["folds"][k]["test"]))[::a.every]
    idx = np.asarray(ctx["folds"][k]["test"])[sel]
    paths = ctx["paths"][idx]
    y = ctx["labels"][idx].astype(np.int64)
    unit = os.path.join(ctx["out"], cond)
    fold_file = os.path.join(unit, f"fold{k}.npz")
    part = os.path.join(unit, "_partial", f"fold{k}")
    os.makedirs(part, exist_ok=True)

    def pf(e):
        return os.path.join(part, f"probs_{e}.npy")

    def ff(e):
        return os.path.join(part, f"focus_{EXPERT_DEFINITIONS[e][0]}.npy")

    need_p = [e for e in names if not os.path.isfile(pf(e))]
    need_f = [] if a.no_focus else [e for e in cnn_names if not os.path.isfile(ff(e))]

    if not need_p and not need_f and os.path.isfile(fold_file):
        has_focus = bool(np.load(fold_file, allow_pickle=False)["focus_available"])
        if has_focus or a.no_focus:
            return "already done"

    if need_p or need_f:
        tmp = os.path.join(ctx["out"], "_tmp", cond, f"fold{k}")
        os.makedirs(tmp, exist_ok=True)
        dst = [os.path.join(tmp, f"{int(i):05d}.png") for i in idx]
        todo = [(s, d, int(i)) for s, d, i in zip(paths, dst, idx) if not os.path.isfile(d)]
        t0 = time.time()
        if todo:
            Parallel(n_jobs=ctx["jobs"])(delayed(C.corrupt_file)(s, d, fam, lv, i) for s, d, i in todo)
        print(f"    {len(idx)} images degraded ({fmt_time(time.time() - t0)})", flush=True)

        lbp = glcm = None
        for e in names:
            feat_key = EXPERT_DEFINITIONS[e][0]
            if feat_key == "lbp":
                if e in need_p:
                    lbp = extract_lbp_batch(dst)
                    save_npy(pf(e), predict_proba(load_expert(e, k), lbp))
            elif feat_key == "glcm":
                if e in need_p:
                    glcm = extract_glcm_batch(dst)
                    save_npy(pf(e), predict_proba(load_expert(e, k), glcm))
            else:
                do_p, do_f = e in need_p, e in need_f
                if not (do_p or do_f):
                    continue
                model, _ = build_cnn(feat_key, len(CLASS_NAMES), pretrained=False)
                model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"cnn_{feat_key}_fold{k}.pth"), map_location=device))
                model = model.to(device).eval()
                if do_p:
                    X = extract_embeddings(model, feat_key, dst, y, device=device)[0]
                    save_npy(pf(e), predict_proba(load_expert(e, k), X))
                if do_f:
                    save_npy(ff(e), compute_focus_scores_batch(model, feat_key, dst, device=device))
                model.cpu()
                del model
        if not a.keep_images:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- assemble the file of the unit from the partial results ------------------------------------
    P = np.stack([np.load(pf(e)) for e in names]).astype(np.float32)
    focus = np.full((len(cnn_names), len(idx)), np.nan, np.float32)
    have_focus = True
    for j, e in enumerate(cnn_names):
        if os.path.isfile(ff(e)):
            focus[j] = np.load(ff(e))
        else:
            have_focus = False
    param = C.SPEC[fam]["params"][lv - 1] if fam != "identity" else "none"
    save_npz(fold_file, condition=np.array(cond), family=np.array(fam), level=np.array(lv), param=np.array(str(param)),
             fold=np.array(k), every=np.array(a.every), idx_test=idx.astype(np.int64), y_test=y,
             expert_names=np.array(names), cnn_expert_names=np.array(cnn_names), P_experts=P, focus=focus,
             focus_available=np.array(have_focus))
    f1 = [100 * f1_score(y, P[i].argmax(1), average="macro") for i in range(len(names))]
    f1u = 100 * f1_score(y, P.mean(0).argmax(1), average="macro")
    print("    macro-F1 (%): " + "  ".join(f"{e.split('_')[0]} {v:5.1f}" for e, v in zip(names, f1)) + f"  | uniform vote {f1u:5.1f}"
          + ("" if have_focus else "  | no focus scores"), flush=True)
    return "done"


# -- self-test ---------------------------------------------------------------------------------------

def self_test_report(out, ctx, a):
    k = 0
    P = load_predictions(k)
    z = np.load(os.path.join(out, "identity", f"fold{k}.npz"), allow_pickle=False)
    sel = np.arange(len(P["idx_test"]))[::a.every]
    if not np.array_equal(np.asarray(P["idx_test"])[sel], z["idx_test"]):
        raise SystemExit("The test images of fold 0 are not the ones of results/predictions/fold0.npz (splits/folds.json?).")
    print("\nSelf-test: largest differences with results/predictions/fold0.npz on the same images\n")
    worst_p, worst_f = 0.0, 0.0
    for i, e in enumerate(ctx["names"]):
        d = float(np.abs(z["P_experts"][i].astype(np.float64) - np.asarray(P["test_" + e], np.float64)[sel]).max())
        worst_p = max(worst_p, d)
        print(f"  probabilities of {e:<18} {d:.2e}")
    if bool(z["focus_available"]):
        for j, e in enumerate(ctx["cnn_names"]):
            ref = np.asarray(P["focus_test_" + e], np.float64)[sel]
            d = float(np.abs(z["focus"][j].astype(np.float64) - ref).max() / max(np.abs(ref).max(), 1e-12))
            worst_f = max(worst_f, d)
            print(f"  focus scores of    {e:<18} {d:.2e}  (relative)")
    ok = worst_p < 1e-3 and worst_f < 1e-3
    print("\nSELF-TEST " + ("PASSED: the degraded-image chain reproduces the pipeline of the paper. You can launch the stress test."
                            if ok else
                            "FAILED: differences larger than 1e-3. Do not launch the stress test; send me this output."))
    return ok


# -- main ------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the conditions and exit")
    ap.add_argument("--status", action="store_true", help="print which units are done and exit")
    ap.add_argument("--self-test", action="store_true",
                    help="identity condition on one test image out of %d of fold 0, compared with run_pipeline.py" % SELF_TEST_EVERY)
    ap.add_argument("--families", nargs="+", default=list(C.FAMILIES), choices=list(C.FAMILIES))
    ap.add_argument("--severities", nargs="+", type=int, default=[2, 1, 3], choices=list(C.LEVELS),
                    help="severities to run, in this order (2 = middle); default: 2 1 3")
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--no-focus", action="store_true", help="skip Grad-CAM (about 4 times faster)")
    ap.add_argument("--every", type=int, default=1, help="use one test image out of N (quick tests); written in results/stress_everyN")
    ap.add_argument("--jobs", type=int, default=0, help="processes that degrade the images (default: cores - 1)")
    ap.add_argument("--device", default=os.environ.get("ELGMF_DEVICE", "auto"), choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=None, help="output folder (default results/stress)")
    ap.add_argument("--keep-images", action="store_true", help="keep the degraded PNG files (about 0.4 GB per unit)")
    a = ap.parse_args()

    if a.list:
        show_list()
        return
    if a.self_test:
        a.every, a.folds = SELF_TEST_EVERY, [0]
    out = out_dir_of(a)
    if a.status:
        show_status(out)
        return

    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    names, cnn_names = expert_layout()
    paths, labels, _, _ = load_dataset()
    paths, labels = np.asarray(paths), np.asarray(labels)
    folds = make_folds(paths, labels)
    todo_folds = a.folds if a.folds is not None else available_folds()
    if not todo_folds:
        raise SystemExit("No results/predictions/fold*.npz: run scripts/run_pipeline.py first.")
    for k in todo_folds:
        P0 = load_predictions(k)
        if [str(n) for n in P0["expert_names"]] != names:
            raise SystemExit(f"The experts of results/predictions/fold{k}.npz are not {names}.")
        if not np.array_equal(np.asarray(P0["idx_test"]), np.asarray(folds[k]["test"])):
            raise SystemExit(f"The test images of fold {k} on this machine are not those of results/predictions/fold{k}.npz "
                             f"(check splits/folds.json and splits/image_list.csv).")
    conds = ["identity"] if a.self_test else conditions_of(a)
    jobs = a.jobs if a.jobs > 0 else max(1, (os.cpu_count() or 2) - 1)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv[1:], torch=torch.__version__,
                       python=platform.python_version(), platform=platform.platform(), device=str(device),
                       every=a.every, no_focus=a.no_focus, folds=todo_folds, conditions=conds), f, indent=1)

    n_units = len(conds) * len(todo_folds)
    n_img = sum(len(range(0, len(folds[k]["test"]), a.every)) for k in todo_folds) / max(len(todo_folds), 1)
    est = len(conds) * len(todo_folds) * n_img * (SEC_PER_IMAGE_EXPERTS + (0 if a.no_focus else SEC_PER_IMAGE_FOCUS))
    print(f"\nStress test: {len(conds)} condition(s) x {len(todo_folds)} fold(s) = {n_units} unit(s), "
          f"one test image out of {a.every}, {'without' if a.no_focus else 'with'} Grad-CAM, device {device}, {jobs} process(es).")
    print(f"Raw estimate from the times of the external validation: {fmt_time(est)} (the real times are printed below).")
    print(f"Output: {out}\n", flush=True)

    ctx = dict(names=names, cnn_names=cnn_names, device=device, paths=paths, labels=labels, folds=folds, out=out, jobs=jobs)
    t_start, done_times, done = time.time(), [], 0
    log = open(os.path.join(out, "progress.log"), "a")
    try:
        for ci, cond in enumerate(conds):
            for k in todo_folds:
                done += 1
                print(f"[{done}/{n_units}] {cond} fold {k}: {C.describe(cond)}", flush=True)
                t0 = time.time()
                status = process_unit(cond, k, ctx, a)
                dt = time.time() - t0
                if status == "done":
                    done_times.append(dt)
                left = n_units - done
                eta = (np.mean(done_times) * left) if done_times else float("nan")
                print(f"    {status} in {fmt_time(dt)}; elapsed {fmt_time(time.time() - t_start)}"
                      + (f"; about {fmt_time(eta)} left" if done_times and left else ""), flush=True)
                log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{cond}\tfold{k}\t{status}\t{dt:.0f}s\n")
                log.flush()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to resume: the finished units are kept.")
        return
    finally:
        log.close()

    if a.self_test:
        if not self_test_report(out, ctx, a):
            sys.exit(1)
        return
    print(f"\nFinished in {fmt_time(time.time() - t_start)}. Folder to send: {out}")


if __name__ == "__main__":
    main()
