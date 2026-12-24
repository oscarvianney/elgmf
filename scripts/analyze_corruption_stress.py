"""
Analysis of the stress test (scripts/run_corruption_stress.py). No image is read and nothing is retrained.

For every condition (family x severity) the fusion methods are applied to the outputs of the five experts on the degraded
test images, with all their parameters fixed on the CLEAN Val-Tune images of the fold (alpha, beta, theta, r0, the
temperatures, the static weights, the stacking meta-classifier, the best single expert), as a deployed system would have
them. The clean test images are the reference row. See elgmf/stress.py for the list of methods.

Usage
    python scripts/analyze_corruption_stress.py                      # every condition found in results/stress
    python scripts/analyze_corruption_stress.py --clean-only         # the clean reference alone (check against the tables of the paper)
    python scripts/analyze_corruption_stress.py --stress-dir results/stress_every50 --boot 100     # quick test
    python scripts/analyze_corruption_stress.py --boot 2000          # the default: about 2 minutes for the 21 conditions

Reported, for each condition
    macro-F1, accuracy, ECE, Brier and AURC of every method (mean and standard deviation over the folds, as in the paper);
    the selective risk at 88 % coverage on the pooled images (the protocol of Table 12 of the paper) with the accepted
    errors, the clinical cost of the accepted errors and the tumour -> no tumour errors that are accepted;
    the deployed rule: every method keeps the confidence threshold it had on clean data, so the coverage and the risk of the
    accepted images show what happens when the images shift;
    paired bootstrap intervals (95 %, resampling the pooled test images) of the differences between methods;
    the weights of the gate and how much more weight it gives to the experts that are right than equal weights do;
    the macro-F1 of every expert alone.
The decision rule printed at the end was fixed before the results were seen (elgmf/stress.py: decision_rule).

Output (results/stress_analysis/): stress_main.csv, stress_selective.csv, stress_deployed.csv, stress_paired.csv,
stress_experts.csv, stress_gate.csv, stress_digest.txt, figure_stress.png
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from elgmf import analysis as A
from elgmf import corruptions as C
from elgmf import stress as S
from elgmf.config import RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions

PAIRS = [("ELGMF", "B1 uniform"), ("ELGMF", "B1+T"), ("ELGMF+T", "B1+T"), ("ELGMF", "B6 stacking"),
         ("ELGMF", "Best single"), ("ELGMF", "B3 confidence only"), ("ELGMF", "ELGMF (focus fixed)")]
BOOT_METHODS = sorted({m for p in PAIRS for m in p})
TABLE_METHODS = ["ELGMF", "ELGMF (focus fixed)", "B1 uniform", "B2 static", "B3 confidence only", "B6 stacking", "Best single"]
SHORT_EXPERT = {"lbp_knn": "LBP", "glcm_mlp": "GLCM", "mobilenet_svm": "MobileNet", "efficientnet_svm": "EffNet", "squeezenet_svm": "SqueezeNet"}


# -- loading ----------------------------------------------------------------------------------------------------------

def find_conditions(stress_dir, folds):
    found, partial = [], []
    for c in C.CONDITIONS:
        have = [k for k in folds if os.path.isfile(os.path.join(stress_dir, c, f"fold{k}.npz"))]
        if len(have) == len(folds):
            found.append(c)
        elif have:
            partial.append((c, have))
    return found, partial


def load_unit(stress_dir, cond, k):
    z = np.load(os.path.join(stress_dir, cond, f"fold{k}.npz"), allow_pickle=False)
    focus = np.asarray(z["focus"], np.float64)
    return dict(idx=np.asarray(z["idx_test"]), y=np.asarray(z["y_test"]), P=np.asarray(z["P_experts"], np.float64),
                focus=focus, has_focus=bool(z["focus_available"]), n_focus_failed=int(np.sum(focus == 1.0)),
                names=[str(n) for n in z["expert_names"]], cnn=[str(n) for n in z["cnn_expert_names"]])


def clean_positions(F, idx):
    pos = {int(i): j for j, i in enumerate(np.asarray(F.z["idx_test"]))}
    return np.array([pos[int(i)] for i in idx])


# -- one condition ------------------------------------------------------------------------------------------------------

def evaluate(cond, Fs, kits, thr, units, sels, boot_idx, args):
    """units: per fold dict from load_unit, or None for the clean reference. Returns a dict of results."""
    fam, lv = ("clean", 0) if cond == "clean" else C.parse_condition(cond)
    M = Fs[0].M
    names = Fs[0].names
    observed = units is None or all(u["has_focus"] for u in units)
    P = {}                                # method -> list over folds
    Y, W_all, PC_all, E_el, E_cons = [], [], [], [], []
    for i, (F, K) in enumerate(zip(Fs, kits)):
        if units is None:
            Pc, R, y = F.Pc_t[:, sels[i]], F.R_t[:, sels[i]], F.y_t[sels[i]]
        else:
            u = units[i]
            if u["names"] != F.names or u["cnn"] != F.cnn:
                raise SystemExit(f"{cond} fold {F.k}: the experts of the stress file are not those of the predictions file.")
            if not np.array_equal(u["y"], F.y_t[sels[i]]):
                raise SystemExit(f"{cond} fold {F.k}: the labels of the stress file do not match results/predictions/fold{F.k}.npz.")
            Pc, y = u["P"], u["y"]
            R = K.focus_matrix(u["focus"], Pc.shape[1]) if observed else None
        out, W = K.methods(Pc, R)
        for m, Pm in out.items():
            P.setdefault(m, []).append(Pm)
        Y.append(y)
        W_all.append(W)
        PC_all.append(Pc)
    y_pool = np.concatenate(Y)
    n = len(y_pool)
    rows_main, rows_dep, rows_sel, rows_exp = [], [], [], []
    base = dict(condition=cond, family=fam, level=lv, focus_observed=observed, n_images=n)

    for m, Pl in P.items():
        pm = S.per_fold_metrics(Pl, Y)
        Pp = np.vstack(Pl)
        sel = S.pooled_selective(Pp, y_pool, args.target)
        rows_main.append(dict(base, method=m, F1_mean=100 * pm["F1"].mean(), F1_sd=100 * pm["F1"].std(),
                              ACC_mean=100 * pm["ACC"].mean(), ECE_mean=100 * pm["ECE"].mean(), ECE_sd=100 * pm["ECE"].std(),
                              Brier_mean=pm["Brier"].mean(), AURC_mean=100 * pm["AURC"].mean(), AURC_sd=100 * pm["AURC"].std(),
                              n_errors=int((Pp.argmax(1) != y_pool).sum()),
                              F1_pooled=100 * f1_score(y_pool, Pp.argmax(1), average="macro"),
                              cov_matched=100 * sel["cov"], risk_matched=100 * sel["risk"], errors_matched=sel["n_acc_err"],
                              cost_matched=sel["cost_acc"], t2n_matched=sel["t2n_acc"], t2n_all=sel["t2n_all"],
                              notumor_rejected=sel["nt_def"]))
        dep = [S.deployed_rule(Pl[i], Y[i], thr[i][m]) for i in range(len(Fs))]
        tot_acc, tot_err = sum(d["n_accepted"] for d in dep), sum(d["n_acc_err"] for d in dep)
        rows_dep.append(dict(base, method=m, coverage=100 * tot_acc / n, n_accepted=tot_acc, n_acc_err=tot_err,
                             risk=100 * tot_err / max(tot_acc, 1), t2n_acc=sum(d["t2n_acc"] for d in dep)))

    # ranking of the images that ELGMF decides: its own confidence against the consensus of the experts
    pred_el = [np.asarray(p).argmax(1) for p in P["ELGMF"]]
    own = [np.asarray(p).max(1) for p in P["ELGMF"]]
    cons = [PC_all[i].mean(0)[np.arange(len(Y[i])), pred_el[i]] for i in range(len(Fs))]
    for label, sc in (("ELGMF decisions, own confidence", own), ("ELGMF decisions, consensus score", cons)):
        aurc = [S.aurc_of_scores(pred_el[i], Y[i], sc[i]) for i in range(len(Fs))]
        r, e = S.risk_at_score(np.concatenate(pred_el), y_pool, np.concatenate(sc), args.target)
        rows_sel.append(dict(base, ranking=label, AURC_mean=100 * np.mean(aurc), AURC_sd=100 * np.std(aurc),
                             risk_matched=100 * r, errors_matched=e))

    # experts alone and the gate
    for j, e in enumerate(names):
        Pe = np.vstack([pc[j] for pc in PC_all])
        rows_exp.append(dict(base, expert=e, F1_pooled=100 * f1_score(y_pool, Pe.argmax(1), average="macro"),
                             accuracy=100 * float((Pe.argmax(1) == y_pool).mean()),
                             ECE=100 * float(A.metric_row(Pe, y_pool)["ECE"])))
    Wp = np.vstack(W_all)
    PCp = np.concatenate(PC_all, axis=1)
    gate = dict(base, alignment_pp=100 * S.gate_alignment(PCp, Wp, y_pool),
                **{f"w_{e}": float(Wp[:, i].mean()) for i, e in enumerate(names)})

    stats = {m: S.bootstrap_stats(np.vstack(P[m]), y_pool, boot_idx, args.target) for m in BOOT_METHODS if m in P} \
        if boot_idx is not None else {}
    return dict(main=rows_main, dep=rows_dep, sel=rows_sel, exp=rows_exp, gate=gate, stats=stats, y=y_pool,
                P={m: np.vstack(v) for m, v in P.items()}, observed=observed, family=fam, level=lv)


def paired_rows(cond, res_c, args):
    rows = []
    for a, b in PAIRS:
        if a not in res_c["stats"] or b not in res_c["stats"]:
            continue
        sa, sb = res_c["stats"][a], res_c["stats"][b]
        Pa, Pb = res_c["P"][a], res_c["P"][b]
        y = res_c["y"]
        row = dict(condition=cond, family=res_c["family"], level=res_c["level"], focus_observed=res_c["observed"], method_a=a, method_b=b)
        for key, hib, pa, pb in (("F1", True, f1_score(y, Pa.argmax(1), average="macro"), f1_score(y, Pb.argmax(1), average="macro")),
                                 ("ECE", False, A.metric_row(Pa, y)["ECE"], A.metric_row(Pb, y)["ECE"]),
                                 ("risk", False, S.pooled_selective(Pa, y, args.target)["risk"], S.pooled_selective(Pb, y, args.target)["risk"])):
            d = sa[key] - sb[key]
            lo, hi = S.ci(d)
            row[f"d{key}"] = 100 * (pa - pb)
            row[f"d{key}_lo"], row[f"d{key}_hi"] = 100 * lo, 100 * hi
            row[f"d{key}_verdict"] = S.verdict(lo, hi, hib)
        rows.append(row)
    return rows


# -- text digest ----------------------------------------------------------------------------------------------------------

def table(df, value, methods, fmt="{:6.2f}", cond_order=None):
    p = df.pivot_table(index="condition", columns="method", values=value, aggfunc="first")
    p = p.reindex([c for c in cond_order if c in p.index])
    cols = [m for m in methods if m in p.columns]
    short = {"ELGMF (focus fixed)": "ELGMF fix", "B1 uniform": "B1", "B2 static": "B2", "B3 confidence only": "B3",
             "B6 stacking": "B6 stack", "Best single": "Best", "ELGMF": "ELGMF", "ELGMF+T": "ELGMF+T", "B1+T": "B1+T"}
    head = f"  {'condition':<10}" + "".join(f"{short.get(c, c):>11}" for c in cols)
    lines = [head]
    for c in p.index:
        lines.append(f"  {c:<10}" + "".join(f"{fmt.format(p.loc[c, m]):>11}" if pd.notna(p.loc[c, m]) else f"{'-':>11}" for m in cols))
    return "\n".join(lines)


def build_digest(main, dep, paired, experts, gate, selective, rule, order, args, notes, n_no_focus=0):
    L = []
    add = L.append
    add("STRESS TEST DIGEST")
    add(f"  {len(order) - 1} degraded condition(s) and the clean reference; folds pooled; bootstrap resamples: {args.boot}")
    for n in notes:
        add("  " + n)
    add("\n1. Macro-F1 (%), mean over the folds")
    add(table(main, "F1_mean", TABLE_METHODS, "{:6.2f}", order))
    add("\n2. ECE (%), mean over the folds (raw probabilities, then after one temperature fitted on clean Val-Tune)")
    add(table(main, "ECE_mean", ["ELGMF", "ELGMF+T", "B1 uniform", "B1+T", "B6 stacking", "Best single"], "{:6.2f}", order))
    add(f"\n3. Selective risk (%) at {100 * args.target:.0f} % coverage, pooled images (accepted errors in the next table)")
    add(table(main, "risk_matched", TABLE_METHODS, "{:6.2f}", order))
    add("   accepted errors:")
    add(table(main, "errors_matched", TABLE_METHODS, "{:6.0f}", order))
    add("\n4. AURC (%), mean over the folds")
    add(table(main, "AURC_mean", TABLE_METHODS, "{:6.2f}", order))
    add("\n5. Deployed rule: every method keeps its clean confidence threshold. Coverage (%), then selective risk (%) of the accepted images")
    add("   coverage (%):")
    add(table(dep, "coverage", ["ELGMF", "B1 uniform", "B3 confidence only", "B6 stacking", "Best single"], "{:6.1f}", order))
    add("   selective risk (%):")
    add(table(dep, "risk", ["ELGMF", "B1 uniform", "B3 confidence only", "B6 stacking", "Best single"], "{:6.2f}", order))
    add("   accepted errors:")
    add(table(dep, "n_acc_err", ["ELGMF", "B1 uniform", "B3 confidence only", "B6 stacking", "Best single"], "{:6.0f}", order))
    add("\n6. Ranking of the images ELGMF decides: its own confidence against the consensus score (probability of the decided class in the uniform vote)")
    add("   AURC (%):  own confidence | consensus score          risk at matched coverage (%):  own | consensus")
    for c in order:
        s = selective[selective.condition == c]
        if s.empty:
            continue
        o, k = s[s.ranking.str.contains("own")].iloc[0], s[s.ranking.str.contains("consensus")].iloc[0]
        add(f"  {c:<10} {o.AURC_mean:6.3f} | {k.AURC_mean:6.3f}                      {o.risk_matched:6.2f} | {k.risk_matched:6.2f}")
    if len(paired):
        add("\n7. Paired differences on the pooled images (95 % bootstrap interval; + = first method higher)")
        for a, b, key, label in (("ELGMF", "B1 uniform", "F1", "macro-F1 (points)"), ("ELGMF", "B1 uniform", "risk", "selective risk at matched coverage (points)"),
                                 ("ELGMF+T", "B1+T", "ECE", "ECE (points)"), ("ELGMF", "B6 stacking", "risk", "selective risk at matched coverage (points)"),
                                 ("ELGMF", "Best single", "risk", "selective risk at matched coverage (points)"),
                                 ("ELGMF", "ELGMF (focus fixed)", "F1", "macro-F1 (points); the observed Grad-CAM focus against its clean mean"),
                                 ("ELGMF", "ELGMF (focus fixed)", "risk", "selective risk at matched coverage (points); the observed focus against its clean mean")):
            add(f"   {a} minus {b}: {label}")
            sub = paired[(paired.method_a == a) & (paired.method_b == b)]
            if b == "ELGMF (focus fixed)":
                sub = sub[sub.focus_observed]
            sub = sub.set_index("condition").reindex([c for c in order if c in set(sub.condition)])
            for c, r in sub.iterrows():
                v = r[f"d{key}_verdict"]
                mark = "ELGMF better" if v > 0 else ("ELGMF worse" if v < 0 else "")
                add(f"  {c:<10} {r[f'd{key}']:+7.2f}  [{r[f'd{key}_lo']:+7.2f}, {r[f'd{key}_hi']:+7.2f}]  {mark}")
    add("\n8. Gate: mean weight of each expert, and how much more weight goes to the experts that are right than equal weights give (points)")
    cols = [c for c in gate.columns if c.startswith("w_")]
    add(f"  {'condition':<10}" + "".join(f"{SHORT_EXPERT.get(c[2:], c[2:]):>12}" for c in cols) + f"{'alignment':>12}")
    for c in order:
        g = gate[gate.condition == c]
        if g.empty:
            continue
        g = g.iloc[0]
        add(f"  {c:<10}" + "".join(f"{g[k]:12.3f}" for k in cols) + f"{g['alignment_pp']:12.2f}")
    add("\n9. Macro-F1 (%) of each expert alone, pooled images")
    pe = experts.pivot_table(index="condition", columns="expert", values="F1_pooled", aggfunc="first")
    pe = pe.reindex([c for c in order if c in pe.index])
    add(f"  {'condition':<10}" + "".join(f"{SHORT_EXPERT.get(c, c):>12}" for c in pe.columns))
    for c, r in pe.iterrows():
        add(f"  {c:<10}" + "".join(f"{v:12.2f}" for v in r.values))
    if rule is not None:
        add("\n10. Decision rule (fixed before the results; ELGMF against uniform voting on the degraded conditions)")
        add(f"   conditions {rule['n_conditions']}: ELGMF better on macro-F1 or selective risk and worse on neither in {rule['wins']}; "
            f"worse in {rule['losses']}; mixed in {rule['mixed']}; no difference in {rule['ties']}")
        add(f"   route A needs at least {rule['need_wins']} wins in at least {rule['min_families']} families and at most {rule['max_losses']} losses; "
            f"families with a win: {', '.join(rule['families_with_a_win']) or 'none'}")
        add(f"   RESULT OF THE RULE: route {rule['route']}  ({'ELGMF adds something under shift' if rule['route'] == 'A' else 'simple fusion does as well'})")
        if n_no_focus:
            add(f"   PROVISIONAL: {n_no_focus} of the {rule['n_conditions']} conditions have no Grad-CAM focus scores, so ELGMF is the fixed-focus variant there")
    return "\n".join(L)


# -- figure -----------------------------------------------------------------------------------------------------------------

def make_figure(main, selective, order, path, target=0.88):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [f for f in C.FAMILIES if any(c.startswith(f + "_") for c in order)]
    if not fams:
        return False
    style = {"ELGMF": ("#0072B2", "-", "o"), "ELGMF+T": ("#0072B2", "--", "o"), "ELGMF (focus fixed)": ("#56B4E9", "-", "s"),
             "B1 uniform": ("#E69F00", "-", "o"), "B1+T": ("#E69F00", "--", "o"), "B6 stacking": ("#009E73", "-", "o"),
             "Best single": ("#D55E00", "-", "o"), "ELGMF decisions, consensus score": ("#CC79A7", "-", "o")}
    rows = [("macro-F1 (%)", "F1_mean", ["ELGMF", "ELGMF (focus fixed)", "B1 uniform", "B6 stacking", "Best single"]),
            ("ECE (%)", "ECE_mean", ["ELGMF", "ELGMF+T", "B1 uniform", "B1+T", "B6 stacking", "Best single"]),
            (f"risk at {100 * target:.0f} % coverage (%)", "risk_matched", ["ELGMF", "B1 uniform", "B6 stacking", "Best single", "ELGMF decisions, consensus score"])]
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
    fig, axes = plt.subplots(3, len(fams), figsize=(2.3 * len(fams) + 1.0, 7.2), squeeze=False, sharey="row")
    handles = {}
    for r, (ylabel, col, ms) in enumerate(rows):
        for j, f in enumerate(fams):
            ax = axes[r][j]
            xs = [0] + [lv for lv in C.LEVELS if f"{f}_{lv}" in order]
            conds = ["clean"] + [f"{f}_{lv}" for lv in xs[1:]]
            for m in ms:
                if m.startswith("ELGMF decisions"):
                    d = selective[selective.ranking == m].set_index("condition")
                else:
                    d = main[main.method == m].set_index("condition")
                if d.empty:
                    continue
                ys = [d.loc[c, col] if c in d.index else np.nan for c in conds]
                col_, ls, mk = style[m]
                h, = ax.plot(xs, ys, color=col_, ls=ls, marker=mk, ms=4.5, lw=1.6, label=m, mec="white", mew=0.6)
                handles[m] = h
            ax.set_xticks(xs)
            ax.set_xticklabels(["clean"] + [str(x) for x in xs[1:]])
            ax.grid(True, color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(C.SPEC[f]["title"], fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel)
            if r == 2:
                ax.set_xlabel("severity")
    labels = list(handles)
    fig.legend([handles[m] for m in labels], [m if not m.startswith("ELGMF decisions") else "ELGMF decisions ranked by consensus" for m in labels],
               loc="lower center", ncol=min(len(labels), 4), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# -- main ---------------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stress-dir", default=os.path.join(RESULT_DIR, "stress"))
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "stress_analysis"))
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples of the pooled test images (0 = none)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--target", type=float, default=S.TARGET_COVERAGE, help="matched coverage of the selective risk")
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    folds = args.folds if args.folds else available_folds()
    if not folds:
        raise SystemExit("No results/predictions/fold*.npz: run scripts/run_pipeline.py first.")
    Fs = [A.Fold(load_predictions(k)) for k in folds]
    kits = [S.Kit(F) for F in Fs]
    thr, targets = [], []
    for K in kits:
        th, t = K.deployed_thresholds()
        thr.append(th)
        targets.append(t)
    print(f"Clean Val-Tune parameters of {len(Fs)} fold(s) ready (coverage of ELGMF on Val-Tune at its theta: "
          + ", ".join(f"{100 * t:.1f}" for t in targets) + " %).")
    par = {k: max(A.parity_check(F)[k] for F in Fs) for k in A.parity_check(Fs[0])}
    print("Parity of the recomputed gate with the saved arrays (largest difference): "
          + ", ".join(f"{k} {v:.1e}" for k, v in par.items()))

    notes = []
    conds, units = [], {}
    if not args.clean_only:
        conds, partial = find_conditions(args.stress_dir, folds)
        for c, have in partial:
            notes.append(f"{c}: only folds {have} are present, the condition is left out")
        for c in conds:
            units[c] = [load_unit(args.stress_dir, c, k) for k in folds]
    if conds:
        sels = [clean_positions(F, units[conds[0]][i]["idx"]) for i, F in enumerate(Fs)]
        for c in conds[1:]:
            for i, F in enumerate(Fs):
                if not np.array_equal(clean_positions(F, units[c][i]["idx"]), sels[i]):
                    raise SystemExit(f"{c} was not run on the same images as {conds[0]} (--every?).")
    else:
        sels = [np.arange(len(F.y_t)) for F in Fs]
        if not args.clean_only:
            print(f"No complete condition found in {args.stress_dir}: only the clean reference is computed.")
    n_pool = int(sum(len(s) for s in sels))
    boot_idx = S.bootstrap_indices(n_pool, args.boot, args.seed) if args.boot > 0 else None
    order = ["clean"] + conds
    no_focus = [c for c in conds if not all(u["has_focus"] for u in units[c])]
    failed = {c: sum(u["n_focus_failed"] for u in units[c]) for c in conds}
    for c, n_f in failed.items():
        if n_f:
            notes.append(f"{c}: the focus score is exactly 1.0 for {n_f} image-backbone pair(s), the value the extractor gives when Grad-CAM fails on an image")
    if no_focus:
        notes.append(f"Grad-CAM focus scores are missing for {', '.join(no_focus)}: the ELGMF rows of these conditions use the clean mean focus of "
                     f"each expert (the 'focus fixed' variant). Read the 'ELGMF fix' column to follow the same method from the clean row to these "
                     f"rows; B4 is not computed there.")

    t0 = time.time()
    res, main_rows, dep_rows, sel_rows, exp_rows, gate_rows, paired = {}, [], [], [], [], [], []
    for c in order:
        r = evaluate(c, Fs, kits, thr, None if c == "clean" else units[c], sels, boot_idx, args)
        res[c] = r
        main_rows += r["main"]
        dep_rows += r["dep"]
        sel_rows += r["sel"]
        exp_rows += r["exp"]
        gate_rows.append(r["gate"])
        paired += paired_rows(c, r, args)
        el = next(m for m in r["main"] if m["method"] == "ELGMF")
        b1 = next(m for m in r["main"] if m["method"] == "B1 uniform")
        print(f"  {c:<10} ELGMF F1 {el['F1_mean']:6.2f} ECE {el['ECE_mean']:5.2f} risk {el['risk_matched']:5.2f}   |   "
              f"B1 F1 {b1['F1_mean']:6.2f} ECE {b1['ECE_mean']:5.2f} risk {b1['risk_matched']:5.2f}   ({time.time() - t0:.0f}s)", flush=True)

    main_df, dep_df, sel_df = pd.DataFrame(main_rows), pd.DataFrame(dep_rows), pd.DataFrame(sel_rows)
    exp_df, gate_df, paired_df = pd.DataFrame(exp_rows), pd.DataFrame(gate_rows), pd.DataFrame(paired)
    os.makedirs(args.out, exist_ok=True)
    for name, df in (("main", main_df), ("deployed", dep_df), ("selective", sel_df), ("experts", exp_df), ("gate", gate_df), ("paired", paired_df)):
        df.to_csv(os.path.join(args.out, f"stress_{name}.csv"), index=False)

    rule = None
    if len(paired_df) and conds:
        sub = paired_df[(paired_df.method_a == "ELGMF") & (paired_df.method_b == "B1 uniform") & (paired_df.condition != "clean")]
        rule = S.decision_rule([dict(family=r.family, dF1_verdict=int(r.dF1_verdict), dRisk_verdict=int(r.drisk_verdict))
                                for r in sub.itertuples()])
    digest = build_digest(main_df, dep_df, paired_df, exp_df, gate_df, sel_df, rule, order, args, notes, len(no_focus))
    with open(os.path.join(args.out, "stress_digest.txt"), "w") as f:
        f.write(digest + "\n")
    print("\n" + digest)
    if not args.no_figure and conds:
        ok = make_figure(main_df, sel_df, order, os.path.join(args.out, "figure_stress.png"), args.target)
        print(f"\nFigure: {os.path.join(args.out, 'figure_stress.png')}" if ok else "")
    print(f"\nFiles written in {args.out}.")


if __name__ == "__main__":
    main()
