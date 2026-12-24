r"""
Run, in the right order, every script that produces the numbers, tables and figures of the paper.

    python scripts/run_all.py --list                                  # what would run, with the durations
    python scripts/run_all.py                                         # everything except the external cohort
    python scripts/run_all.py --external D:\datasets\BDNeuro-MRI      # also the external cohort (all its images)
    python scripts/run_all.py --only pipeline baselines               # chosen steps only
    python scripts/run_all.py --from head_svm                         # from this step to the end
    python scripts/run_all.py --skip-slow                             # without the steps marked slow

Every step is a script of this folder, started in its own process from the project root. Its output is shown
and also written to logs/run_all/<number>_<step>.txt. A step that fails does not stop the others (use --stop-on-error
to stop); the table at the end gives the status and the duration of every step, and the exit code is 0 only if
every step that ran passed.

Order and why
  pipeline      trains the experts of the five folds (classifier fitted on Train, C and k selected on Val-Calib,
                isotonic calibrator fitted on Val-Calib, calibration layer chosen on Val-Tune) from the cached CNN
                files and features, runs ELGMF and the baselines, and writes results/predictions/fold*.npz.
                Everything below reads what it leaves.
  quick         analyses of results/predictions/ (seconds)
  experts       analyses that retrain nothing but read the experts of models/ and the features/ (minutes)
  deep_ens      comparison with the deep ensemble (needs the members written by run_deep_ensemble.py, which is
                NOT started here: it takes hours)
  head_svm, input_size, external   the three other experiments of docs/EXPERIMENTS.md
  clinical_cost, stacking_equal, supplementary   last, seconds: cost of the errors, stacking fitted on the same
                images as ELGMF, supplementary tables S1 to S12 (they read what the steps above wrote; S6 reads the log
                logs/run_all/02_pipeline.txt or, when it is absent, results/hyperparameters.csv; S10 to S12 need
                results/stress_analysis/)
"""
import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ELGMF_ROOT", Path(__file__).resolve().parents[1]))   # same rule as elgmf/config.py
SCRIPTS = Path(__file__).resolve().parent
PY = sys.executable
FIG_OUT = os.path.join("figures", "manuscript")


def steps(external, external_name):
    """(key, group, script and arguments, expected duration on a CPU, condition or None)"""
    S = lambda name, *args: [str(SCRIPTS / name), *args]
    dump = os.path.join("results", "gating_dump_fold*.npz")
    members_ready = bool(glob.glob(str(ROOT / "results" / "deep_ensemble" / "*" / "fold*_member*.npz")))
    out = [
        ("cache", "pipeline", S("check_cache.py"), "seconds", None),
        ("pipeline", "pipeline", S("run_pipeline.py"), "15 to 40 minutes, slow", None),
        ("calibration_layer", "quick", S("run_calibration_layer.py"), "seconds", None),
        ("baselines", "quick", S("run_baseline_comparison.py"), "seconds", None),
        ("gate", "quick", S("run_gate_diagnostics.py"), "seconds", None),
        ("selective", "quick", S("run_selective_analyses.py"), "seconds", None),
        ("diversity", "quick", S("run_expert_diversity.py"), "seconds", None),
        ("duplicates", "quick", S("run_duplicate_sensitivity.py", "--check-pixels"), "2 to 5 minutes", None),
        ("expert_ablation", "experts", S("run_expert_ablation.py"), "minutes", None),
        ("gating_weights", "experts", S("run_gating_weights_analysis.py"), "minutes", None),
        ("fig7", "experts", S("make_fig7.py", "--dump", dump, "--out", FIG_OUT), "seconds", None),
        ("fig9", "experts", S("make_fig9.py", "--dump", dump, "--pool", "cnn_glcm", "--out", FIG_OUT), "seconds", None),
        ("ri_wi", "experts", S("run_ri_wi_analysis.py"), "minutes", None),
        ("verification", "experts", S("run_verification_finale.py"), "minutes", None),
        ("stats_figures", "experts", S("run_extract_stats_figures.py"), "10 to 20 minutes, slow", None),
        ("deep_ens", "deep_ens", S("analyze_deep_ensemble.py", "--members", "3"), "seconds",
         None if members_ready else "no deep-ensemble member in results/deep_ensemble/ (run_deep_ensemble.py first)"),
        ("head_svm", "heavy", S("run_head_svm_agreement.py"), "30 to 60 minutes, slow", None),
        ("input_size", "heavy", S("run_input_size_sensitivity.py"), "20 to 40 minutes, slow", None),
        ("external_selftest", "external", S("run_external_validation.py", "--self-test"), "minutes", None),
    ]
    if external:
        out.append(("external", "external",
                    S("run_external_validation.py", "--data", external, "--splits", "all", "--name", external_name),
                    "1 to 3 hours, slow", None))
    else:
        out.append(("external", "external", None, "needs --external <folder of the cohort>",
                    "no --external folder given"))
    # Appended after the external cohort so that the numbers of the steps above (and the names of their logs) do not change.
    out += [
        ("clinical_cost", "report", S("run_clinical_cost.py"), "seconds", None),
        ("stacking_equal", "report", S("run_stacking_equal_data.py"), "seconds", None),
        ("supplementary", "report", S("make_supplementary_tables.py"), "seconds", None),
        # Figs. 2 to 6, 8, 10, 11 and 13 of the manuscript, drawn at their printed size from results/predictions/
        ("manuscript_figures", "report", S("make_manuscript_figures.py", "--out", FIG_OUT), "seconds", None),
    ]
    return out


def run_step(number, key, args, log_dir):
    log = log_dir / f"{number:02d}_{key}.txt"
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        f.write("$ " + " ".join([PY] + args) + "\n\n")
        p = subprocess.Popen([PY] + args, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        p.wait()
    return p.returncode, time.time() - t0, log


def main():
    try:                                    # a Windows console may not encode every character a script prints
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", default=None, help="folder of the external cohort (BDNeuro-MRI)")
    ap.add_argument("--external-name", default="bdneuro_all", help="name of the output folder results/external/<name>")
    ap.add_argument("--only", nargs="+", default=None, help="run only these steps (see --list)")
    ap.add_argument("--from", dest="start", default=None, help="run from this step to the end")
    ap.add_argument("--skip", nargs="+", default=[], help="steps to skip")
    ap.add_argument("--skip-slow", action="store_true", help="skip the steps marked slow")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--list", action="store_true", help="show the steps and exit")
    a = ap.parse_args()

    plan = steps(a.external, a.external_name)
    keys = [p[0] for p in plan]
    for k in (a.only or []) + a.skip + ([a.start] if a.start else []):
        if k not in keys:
            raise SystemExit(f"Unknown step '{k}'. Steps: {', '.join(keys)}")

    selected = []
    started = a.start is None
    for number, (key, group, args, duration, why_not) in enumerate(plan, 1):
        if key == a.start:
            started = True
        if not started or (a.only and key not in a.only) or key in a.skip:
            continue
        if a.skip_slow and "slow" in duration and not a.only:
            continue
        selected.append((number, key, group, args, duration, why_not))

    if a.list:
        print(f"{'#':>2}  {'step':<18} {'group':<10} duration")
        for number, key, group, args, duration, why_not in selected:
            note = f"   [will be skipped: {why_not}]" if why_not else ""
            print(f"{number:>2}  {key:<18} {group:<10} {duration}{note}")
        return 0

    log_dir = ROOT / "logs" / "run_all"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for number, key, group, args, duration, why_not in selected:
        print(f"\n{'=' * 70}\n[{number:02d}] {key}   ({duration})\n{'=' * 70}", flush=True)
        if why_not:
            print(f"  skipped: {why_not}")
            results.append((number, key, "SKIPPED", 0.0, why_not))
            continue
        code, dt, log = run_step(number, key, args, log_dir)
        ok = code == 0
        results.append((number, key, "OK" if ok else "FAILED", dt, f"see {log.relative_to(ROOT)}" if not ok else ""))
        print(f"  -> {'OK' if ok else 'FAILED (exit code %d)' % code} in {dt:.0f}s", flush=True)
        if not ok and a.stop_on_error:
            break

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for number, key, status, dt, note in results:
        print(f"  {number:02d}  {key:<18} {status:<8} {dt:>7.0f}s  {note}")
    failed = [r for r in results if r[2] == "FAILED"]
    print("\nAll the steps that ran passed." if not failed else
          f"\n{len(failed)} step(s) failed: " + ", ".join(r[1] for r in failed) +
          ". Send the log files named above to the maintainer.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
