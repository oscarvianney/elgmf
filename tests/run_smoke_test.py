"""
End-to-end smoke test of the repository on a tiny SYNTHETIC dataset (noisy discs, not medical images).

It runs every script of the repository once, with 3 folds, 96-pixel images, 2 fine-tuning epochs and no
ImageNet weights, in a temporary folder, so that nothing of your own data is touched. It proves that the
installation works on your machine (Python, PyTorch, scikit-learn, paths on Windows); the numbers it
prints have no scientific meaning.

    python tests/run_smoke_test.py            # about 10 to 15 minutes on a laptop CPU
    python tests/run_smoke_test.py --keep     # keep the temporary folder to look at the outputs
    python tests/run_smoke_test.py --quick    # skip the long steps (pipeline and experiments): 1 minute

Exit code 0 = every step passed.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    root = Path(tempfile.mkdtemp(prefix="elgmf_smoke_"))
    env = dict(os.environ, ELGMF_ROOT=str(root), ELGMF_IMG_SIZE="96", ELGMF_N_FOLDS="3", ELGMF_FINETUNE_EPOCHS="2",
               ELGMF_FINETUNE_BATCH="16", ELGMF_PRETRAINED="0", ELGMF_NUM_WORKERS="0", PYTHONUNBUFFERED="1",
               MPLBACKEND="Agg")
    for k in ("ELGMF_DATA_DIR", "ELGMF_DEVICE", "ELGMF_USE_SAVED_SPLITS"):
        env.pop(k, None)
    data = root / "data" / "BT-dataset-4-class"
    ext = root / "external_cohort"
    print(f"Temporary folder: {root}\n")

    steps = [
        ("synthetic primary dataset", [PY, "tests/make_synthetic_dataset.py", str(data), "--per-class", "120"]),
        ("check_dataset", [PY, "scripts/check_dataset.py"]),
        ("export_splits", [PY, "scripts/export_splits.py"]),
    ]
    if not a.quick:
        steps += [
            ("run_pipeline (5 experts, fusion, tables, figures)", [PY, "scripts/run_pipeline.py"]),
            ("calibration layer: own, isotonic and chosen", [PY, "scripts/run_calibration_layer.py"]),
            ("baselines and paired tests", [PY, "scripts/run_baseline_comparison.py"]),
            ("gate diagnostics and focus controls", [PY, "scripts/run_gate_diagnostics.py"]),
            ("selective prediction analyses", [PY, "scripts/run_selective_analyses.py"]),
            ("diversity of the experts", [PY, "scripts/run_expert_diversity.py"]),
            ("duplicate sensitivity (with the pixel check)", [PY, "scripts/run_duplicate_sensitivity.py", "--check-pixels"]),
            ("deep ensemble B7 (2 members, folds 0-1)", [PY, "scripts/run_deep_ensemble.py", "--members", "2", "--epochs", "2",
                                                         "--folds", "0", "1", "--device", "cpu"]),
            ("analyse the deep ensemble", [PY, "scripts/analyze_deep_ensemble.py", "--members", "2", "--folds", "0", "1"]),
            ("head versus SVM (fold 0)", [PY, "scripts/run_head_svm_agreement.py", "--folds", "0", "--device", "cpu"]),
            ("input-size sensitivity (folds 0-1)", [PY, "scripts/run_input_size_sensitivity.py", "--sizes", "56", "96", "--folds", "0", "1"]),
            ("external validation, self-test", [PY, "scripts/run_external_validation.py", "--self-test", "--device", "cpu"]),
            ("synthetic external cohort", [PY, "tests/make_synthetic_dataset.py", str(ext), "--per-class", "20", "--seed", "7"]),
            ("external validation, other cohort", [PY, "scripts/run_external_validation.py", "--data", str(ext), "--splits", "all",
                                                   "--device", "cpu"]),
            ("expert pool ablation (Table 7)", [PY, "scripts/run_expert_ablation.py"]),
            ("gating weights per expert", [PY, "scripts/run_gating_weights_analysis.py"]),
            ("Fig. 7 from the gating dumps", [PY, "scripts/make_fig7.py", "--dump", str(root / "results" / "gating_dump_fold*.npz"),
                                              "--out", str(root / "figs")]),
            ("Fig. 9 from the gating dumps", [PY, "scripts/make_fig9.py", "--dump", str(root / "results" / "gating_dump_fold*.npz"),
                                              "--pool", "cnn_glcm", "--out", str(root / "figs")]),
            ("R_i and w_i analysis (Tables 8 and 9)", [PY, "scripts/run_ri_wi_analysis.py"]),
            ("final verification", [PY, "scripts/run_verification_finale.py"]),
            ("statistics and figures of the experts", [PY, "scripts/run_extract_stats_figures.py"]),
            ("Grad-CAM figure", [PY, "scripts/regenerate_fig6.py"]),
            ("run_all.py lists its steps", [PY, "scripts/run_all.py", "--list"]),
        ]
    steps.append(("unit tests (pytest)", [PY, "-m", "pytest", "-q", "tests/unit"]))

    results = []
    for name, cmd in steps:
        t0 = time.time()
        print(f"--> {name} ...", flush=True)
        r = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", errors="replace")
        ok = r.returncode == 0
        tail = "\n".join(r.stdout.strip().splitlines()[-12:])
        if name.startswith("external validation, self-test") and "SELF-TEST PASSED" not in r.stdout:
            ok = False
        results.append((name, ok, time.time() - t0))
        print(f"    {'PASS' if ok else 'FAIL'} in {time.time() - t0:.0f}s", flush=True)
        if not ok:
            print("    last lines of the output:\n" + "\n".join("      " + l for l in tail.splitlines()), flush=True)
            break

    print("\n" + "=" * 60)
    for name, ok, dt in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  ({dt:.0f}s)")
    n_planned, n_done = len(steps), len(results)
    all_ok = all(ok for _, ok, _ in results) and n_done == n_planned
    print("=" * 60)
    print("ALL STEPS PASSED: the repository works on this machine." if all_ok else
          "SOME STEPS FAILED or were not reached: send the lines above to the maintainer.")
    if a.keep:
        print(f"Outputs kept in {root}")
    else:
        shutil.rmtree(root, ignore_errors=True)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
