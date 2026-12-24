"""
Supplementary tables S1 to S12 of the paper, written as one LaTeX file (nothing is retrained).

  S1  values chosen in each fold: alpha, beta, theta* (Val-Tune) and r0 (Val-Calib)
  S2  inputs and terms of the gate (distribution of S_i and R_i, share of the variance of g_i, weights)
  S3  rescaled inputs and wider grid for alpha and beta
  S4  threshold sweep on Val-Tune and on the test images
  S5  sizes of Train, Val-Calib, Val-Tune and Test in each fold, by class
  S6  classifier hyperparameters chosen on Val-Calib in each fold (C of the SVMs, k of the KNN)
  S7  probability layer of each expert in each fold (log-loss on Val-Tune)
  S8  clinical cost of the errors of every method
  S9  Wilcoxon signed-rank tests over the five folds (the 48 tests of the main comparison)
  S10 degradations of the stress test and their parameters
  S11 stress test: results of every method, paired differences and the two decision rules
  S12 stress test: exploratory analyses of the gate and of the handcrafted experts

    python scripts/make_supplementary_tables.py

Needs the files written by scripts/run_pipeline.py, run_gate_diagnostics.py, run_selective_analyses.py,
run_calibration_layer.py, run_baseline_comparison.py and run_clinical_cost.py.
S6 (the hyperparameter chosen by each classifier in each fold) is read, in this order, from the log of the pipeline
(logs/run_all/02_pipeline.txt), from the classifiers saved in models/, or from results/hyperparameters.csv, which is
kept in the repository and which this script rewrites whenever it reads the log or the classifiers.
S10 to S12 need results/stress_analysis/ (scripts/analyze_corruption_stress.py, then scripts/analyze_stress_gate.py) and are
skipped when it is absent.
Writes results/supplementary/elgmf_supplementary.tex, to compile with pdflatex, and the CSV files S1_*.csv, S5_*.csv,
S6_*.csv next to it.
"""
import argparse
import ast
import os
import re
import sys

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elgmf import corruptions as corr
from elgmf import stress as stressmod
from elgmf import stress_diagnostics as sdiag
from elgmf.config import LOG_DIR, RESULT_DIR

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABEL = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumor", "pituitary": "Pituitary"}
EXPERTS = ["lbp_knn", "glcm_mlp", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]
EXPERT_LABEL = {"lbp_knn": "LBP + KNN ($E_1$)", "glcm_mlp": "GLCM + MLP ($E_2$)", "mobilenet_svm": "MobileNetV2 + SVM ($E_3$)",
                "efficientnet_svm": "EfficientNet-B0 + SVM ($E_4$)", "squeezenet_svm": "SqueezeNet + SVM ($E_5$)"}


EXPERT_SHORT = {"lbp_knn": "$E_1$ LBP + KNN", "glcm_mlp": "$E_2$ GLCM + MLP", "mobilenet_svm": "$E_3$ MobileNetV2",
                "efficientnet_svm": "$E_4$ EfficientNet-B0", "squeezenet_svm": "$E_5$ SqueezeNet"}


def g(v, k=3):
    return f"{v:.{k}f}"


def gg(v):
    return f"{v:g}"


def pm(m, s, k=2):
    return f"${m:.{k}f}\\pm{s:.{k}f}$"


def _number(label):
    """'tab:S10' -> 10: the number is set by hand so that a skipped table does not shift the numbers of the following ones."""
    return int(label.rsplit("S", 1)[1])


def table(label, caption, colspec, header, rows, note=None, size="footnotesize"):
    out = [rf"\setcounter{{table}}{{{_number(label) - 1}}}", r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\{size}",
           rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule"]
    out += rows
    out += [r"\bottomrule", r"\end{tabular}"]
    if note:
        out.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\scriptsize {note}}}")
    out.append(r"\end{table}")
    return "\n".join(out)


def load_folds():
    Z = []
    for k in range(5):
        p = os.path.join(RESULT_DIR, "predictions", f"fold{k}.npz")
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found: run scripts/run_pipeline.py first.")
        Z.append(np.load(p, allow_pickle=False))
    return Z


def split_sizes(Z):
    n = sum(len(z["idx_test"]) for z in Z)
    y = -np.ones(n, int)
    for z in Z:
        y[z["idx_test"]] = z["y_test"]          # the five test partitions are a partition of the dataset
    assert (y >= 0).all()
    rows = []
    for k, z in enumerate(Z):
        used = np.zeros(n, bool)
        part = {"Test": z["idx_test"], "Val-Calib": z["idx_val_calib"], "Val-Tune": z["idx_val_tune"]}
        for idx in part.values():
            used[idx] = True
        part["Train"] = np.where(~used)[0]
        assert np.array_equal(np.sort(y[z["idx_val_tune"]]), np.sort(z["y_tune"]))
        for name in ("Train", "Val-Calib", "Val-Tune", "Test"):
            c = np.bincount(y[part[name]], minlength=4)
            rows.append(dict(fold=k, split=name, **{CLASSES[i]: int(c[i]) for i in range(4)}, total=int(len(part[name]))))
    return pd.DataFrame(rows)


def table_s1(Z):
    sw = pd.read_csv(os.path.join(RESULT_DIR, "selective", "theta_sweep_per_fold.csv"))
    rows, data = [], []
    for k, z in enumerate(Z):
        th = float(z["theta"])
        r = sw[(sw.fold == k) & np.isclose(sw.theta, th)].iloc[0]
        data.append(dict(fold=k, alpha=float(z["alpha"]), beta=float(z["beta"]), r0=float(z["r0"]), theta=th,
                         coverage_val_tune=float(r.cov_v), coverage_test=float(r.cov_t)))
        d = data[-1]
        rows.append(f"{k} & {gg(d['alpha'])} & {gg(d['beta'])} & {d['r0']:.3f} & {d['theta']:.2f} & "
                    f"{100 * d['coverage_val_tune']:.1f} & {100 * d['coverage_test']:.1f} \\\\")
    pd.DataFrame(data).to_csv(os.path.join(OUT, "S1_selected_values.csv"), index=False)
    cap = (r"Values chosen in each fold. $\alpha$ and $\beta$ (grid $\{0, 0.5, 1, 2, 5\}$) and $\theta^\ast$ (grid of 14 values from "
           r"0.30 to 0.95) are chosen on Val-Tune; $r_0$ is the mean Grad-CAM focus score of the three CNN experts on Val-Calib. "
           r"Coverage is the share of the images with $\mathrm{Conf}(x)\ge\theta^\ast$.")
    note = (r"$\alpha=5$ and $\theta^\ast=0.95$ are the largest values of their grids in every fold (see Tables~S3 and S4 for what "
            r"happens with a wider grid for $\alpha$ and $\beta$, and for the whole sweep of $\theta$).")
    return table("tab:S1", cap, "ccccccc",
                 r"Fold & $\alpha$ & $\beta$ & $r_0$ & $\theta^\ast$ & Val-Tune coverage (\%) & Test coverage (\%) \\",
                 rows, note)


def table_s2():
    inp = pd.read_csv(os.path.join(RESULT_DIR, "gate_diagnostics", "inputs.csv")).set_index("expert")
    tc = pd.read_csv(os.path.join(RESULT_DIR, "gate_diagnostics", "term_contributions.csv")).set_index("expert")
    ra, rb = [], []
    for e in EXPERTS:
        i, t = inp.loc[e], tc.loc[e]
        hand = e in ("lbp_knn", "glcm_mlp")
        ra.append(f"{EXPERT_LABEL[e]} & {i.S_median:.3f} & {i.S_q25:.3f} to {i.S_q75:.3f} & {i.R_median:.2f} & "
                  f"{i.R_q25:.2f} to {i.R_q75:.2f} \\\\")
        corr = "--" if hand else f"{t.corr_aS_bR:+.2f}"
        sdb = "0" if hand else f"{t.sd_betaR:.3f}"
        shb = "0" if hand else f"{100 * t.share_betaR:.1f}"
        rb.append(f"{EXPERT_SHORT[e]} & {t.sd_alphaS:.3f} & {sdb} & {corr} & {100 * t.share_alphaS:.1f} & {shb} & "
                  f"{100 * t.mean_weight:.1f} & {100 * t.mean_abs_dev_from_fair:.1f} & {100 * t.share_images_largest_weight:.1f} \\\\")
    out = [r"\begin{table}[htbp]", r"\centering",
           r"\caption{Inputs and terms of the gate $g_i(x)=\alpha S_i(x)+\beta R_i(x)$. (a) Distribution of the confidence $S_i$ and "
           r"of the focus score $R_i$ over the 7{,}023 test images (median and interquartile range; $R_i=r_0$ for the two handcrafted "
           r"experts, and $r_0$ differs slightly between folds). (b) Contribution of the two terms, averaged over the five folds, with "
           r"the $\alpha$ and $\beta$ of each fold.}",
           r"\label{tab:S2}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{lcccc}", r"\toprule",
           r"(a) Expert & Median $S_i$ & Interquartile range of $S_i$ & Median $R_i$ & Interquartile range of $R_i$ \\", r"\midrule"]
    out += ra + [r"\bottomrule", r"\end{tabular}", r"\par\bigskip",
                 r"\begin{tabular}{lcccccccc}", r"\toprule",
                 r"(b) Expert & sd $\alpha S_i$ & sd $\beta R_i$ & corr. & Var. $\alpha S_i$ (\%) & Var. $\beta R_i$ (\%) & "
                 r"Mean $w_i$ (\%) & Mean $\lvert w_i-0.2\rvert$ (\%) & Largest $w_i$ (\% of images) \\", r"\midrule"]
    out += rb + [r"\bottomrule", r"\end{tabular}",
                 r"\par\smallskip\parbox{0.95\linewidth}{\scriptsize The variance shares are $\mathrm{Var}(\alpha S_i)/\mathrm{Var}(g_i)$ and "
                 r"$\mathrm{Var}(\beta R_i)/\mathrm{Var}(g_i)$ over the images; they add up to more than 100\% when the two terms are "
                 r"negatively correlated. corr.: correlation between $\alpha S_i$ and $\beta R_i$ over the images. Var.: share of the variance of $g_i$. "
                 r"A fair weight is 0.2. Largest $w_i$: share of the images on which the expert has the largest weight.}",
                 r"\end{table}"]
    return "\n".join(out)


def table_s3(Z):
    r = pd.read_csv(os.path.join(RESULT_DIR, "gate_diagnostics", "rescaled_inputs.csv"))
    lab = {"ELGMF as in the paper (grid 0 to 5)": "ELGMF as in the paper, grid $\\{0, 0.5, 1, 2, 5\\}$",
           "no rescaling, wider grid": "No rescaling, wider grid",
           "S and R standardised, wider grid": "$S_i$ and $R_i$ standardized, wider grid",
           "S and R divided by their sd, wider grid": "$S_i$ and $R_i$ divided by their sd, wider grid"}
    rows = []
    for _, x in r.iterrows():
        if isinstance(x.alpha_beta_per_fold, str) and x.alpha_beta_per_fold.strip():
            pairs = ast.literal_eval(x.alpha_beta_per_fold)
        else:
            pairs = [(float(z["alpha"]), float(z["beta"])) for z in Z]
        cells = " & ".join(f"({gg(a)}, {gg(b)})" for a, b in pairs)
        rows.append(f"{lab.get(x.variant, x.variant)} & {pm(x.F1_mean, x.F1_sd)} & {pm(x.ECE_mean, x.ECE_sd)} & "
                    f"{pm(x.AURC_mean, x.AURC_sd)} & {cells} \\\\")
    cap = (r"Rescaled inputs and wider grid for $\alpha$ and $\beta$. Each variant is tuned on Val-Tune with the same criterion as ELGMF "
           r"(mean expected clinical risk); the wider grid is $\{0, 0.5, 1, 2, 5, 10, 20\}$ for both parameters. Macro-F1, ECE and AURC "
           r"are in \% (mean $\pm$ standard deviation over the five folds); the last five columns give $(\alpha,\beta)$ in folds 0 to 4. "
           r"Standardization uses the mean and standard deviation of each expert on Val-Tune; for the handcrafted experts, $R_i$ is set to 0.")
    return table("tab:S3", cap, "lcccccccc",
                 r"Variant & Macro-F1 & ECE & AURC & Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4 \\", rows, size="scriptsize")


def table_s4():
    s = pd.read_csv(os.path.join(RESULT_DIR, "selective", "theta_sweep.csv"))
    rows = []
    for _, x in s.iterrows():
        rows.append(f"{x.theta:.2f} & {100 * x.cov_v:.1f} & {100 * x.err_v:.2f} & {x.rho_v:.4f} & {100 * x.cov_t:.1f} & "
                    f"{100 * x.err_t:.2f} & {int(x.t2n_test_sum)} \\\\")
    cap = (r"Sweep of the rejection threshold $\theta$, mean over the five folds. Val-Tune: coverage, error rate of the accepted images "
           r"and mean label-free expected clinical risk $\rho$ of the accepted images (the quantity minimized by the rule of "
           r"Section~V-D, in units of the cost matrix). Test: coverage, error rate of the accepted images, and number of "
           r"tumor-predicted-as-no-tumor errors among the accepted test images, summed over the five folds.")
    sel = pd.read_csv(os.path.join(RESULT_DIR, "selective", "theta_rule.csv"))
    note = (f"The coverage constraint (at least 70\\% of Val-Tune) holds for every threshold in every fold ("
            f"{int(s.folds_feasible.min())} of 5 folds at each threshold). The mean risk $\\rho$ decreases as $\\theta$ increases on the "
            f"feasible values in {int(sel.rho_decreasing_on_feasible.sum())} of {len(sel)} folds, so the rule selects the largest "
            f"feasible value, $\\theta^\\ast={sel.selected.iloc[0]:.2f}$, in {int((sel.selected == sel.largest_feasible).sum())} of "
            f"{len(sel)} folds.")
    return table("tab:S4", cap, "ccccccc",
                 r"$\theta$ & \multicolumn{3}{c}{Val-Tune} & \multicolumn{3}{c}{Test} \\" "\n"
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n"
                 r" & Coverage (\%) & Error (\%) & $\rho$ & Coverage (\%) & Error (\%) & T$\to$N errors \\", rows, note)


def table_s5(S5):
    rows = []
    for k in range(5):
        for j, name in enumerate(("Train", "Val-Calib", "Val-Tune", "Test")):
            x = S5[(S5.fold == k) & (S5.split == name)].iloc[0]
            first = f"\\multirow{{4}}{{*}}{{{k}}}" if j == 0 else ""
            rows.append(f"{first} & {name} & {x.glioma} & {x.meningioma} & {x.notumor} & {x.pituitary} & {x.total} \\\\")
        if k < 4:
            rows.append(r"\midrule")
    cap = (r"Sizes of the four partitions in each fold, by class. The five test partitions are disjoint and cover the 7{,}023 images; "
           r"Val-Calib and Val-Tune are the two halves of the validation set drawn from the images that are not in Test (Section~V-D).")
    return table("tab:S5", cap, "clccccc", r"Fold & Partition & Glioma & Meningioma & No tumor & Pituitary & Total \\", rows)


def _hyperparameters_from_log():
    """C, k and the hidden layers printed by the pipeline in logs/run_all/02_pipeline.txt (None if the log is absent or incomplete)."""
    log = os.path.join(LOG_DIR, "run_all", "02_pipeline.txt")
    if not os.path.exists(log):
        return None
    txt = open(log, encoding="utf-8", errors="replace").read()
    val = {e: [] for e in EXPERTS}
    for m in re.finditer(r"^\s*(\w+): classifier fitted on (\d+) Train images \((C|k) = ([0-9.]+)\)", txt, re.M):
        if m.group(1) in val:
            val[m.group(1)].append(float(m.group(4)))
    hidden = re.findall(r"^\s*glcm_mlp: classifier fitted on Train images \(hidden layers \(([0-9, ]+)\)\)", txt, re.M)
    if len(hidden) != 5 or any(len(val[e]) != 5 for e in ("lbp_knn", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm")):
        return None
    return val, hidden


def _hyperparameters_from_models():
    """The same values read from the classifiers saved in models/ (used when the pipeline log is not in logs/run_all/)."""
    from elgmf.experts import hyperparameter_of, load_expert
    val = {e: [] for e in EXPERTS}
    hidden = []
    for k in range(5):
        for e in EXPERTS:
            hp = hyperparameter_of(load_expert(e, k, calibrated=False))
            if e == "glcm_mlp":
                hidden.append(re.search(r"\(([0-9, ]+)\)", hp).group(1))
            else:
                val[e].append(float(re.search(r"= ([0-9.]+)", hp).group(1)))
    return val, hidden


HYPERPARAMETER_CSV = os.path.join(RESULT_DIR, "hyperparameters.csv")
HYPERPARAMETER_COLUMNS = ["fold", "lbp_knn_k", "glcm_mlp_hidden", "mobilenet_C", "efficientnet_C", "squeezenet_C"]


def _hyperparameters_from_csv(path=None):
    """The values kept in results/hyperparameters.csv (None if the file is absent or does not hold the five folds)."""
    path = path or HYPERPARAMETER_CSV
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path, dtype={"glcm_mlp_hidden": str})
    if list(d.columns) != HYPERPARAMETER_COLUMNS or sorted(d["fold"].tolist()) != list(range(5)):
        return None
    d = d.sort_values("fold")
    val = {"lbp_knn": d["lbp_knn_k"].astype(float).tolist(), "mobilenet_svm": d["mobilenet_C"].astype(float).tolist(),
           "efficientnet_svm": d["efficientnet_C"].astype(float).tolist(), "squeezenet_svm": d["squeezenet_C"].astype(float).tolist()}
    return val, [str(h) for h in d["glcm_mlp_hidden"]]


def _hyperparameter_table(val, hidden):
    return pd.DataFrame([dict(fold=k, lbp_knn_k=int(val["lbp_knn"][k]), glcm_mlp_hidden=hidden[k], mobilenet_C=val["mobilenet_svm"][k],
                              efficientnet_C=val["efficientnet_svm"][k], squeezenet_C=val["squeezenet_svm"][k]) for k in range(5)],
                        columns=HYPERPARAMETER_COLUMNS)


def table_s6():
    found, source, fresh = _hyperparameters_from_log(), "the log of the pipeline", True
    if found is None:
        try:
            found, source = _hyperparameters_from_models(), "the classifiers saved in models/"
        except Exception:
            found = None
    if found is None:
        found, source, fresh = _hyperparameters_from_csv(), "results/hyperparameters.csv", False
    if found is None:
        print("  S6 skipped: none of logs/run_all/02_pipeline.txt, models/ and results/hyperparameters.csv could be read")
        return None
    val, hidden = found
    print(f"  S6: hyperparameters read from {source}")
    data = _hyperparameter_table(val, hidden)
    if fresh:
        data.to_csv(HYPERPARAMETER_CSV, index=False)
        print(f"  S6: {os.path.relpath(HYPERPARAMETER_CSV)} written (keep it in the repository)")
    rows = [f"{r.fold} & {int(r.lbp_knn_k)} & ({r.glcm_mlp_hidden}) & {gg(r.mobilenet_C)} & {gg(r.efficientnet_C)} & {gg(r.squeezenet_C)} \\\\"
            for r in data.itertuples()]
    data.to_csv(os.path.join(OUT, "S6_hyperparameters.csv"), index=False)
    cap = (r"Hyperparameters chosen in each fold. The SVM penalty $C\in\{0.1, 1, 10, 100\}$ and the KNN neighborhood size "
           r"$k\in\{3, 5, 7, 11, 15\}$ are chosen on Val-Calib by balanced accuracy, each candidate being fitted on Train. The MLP has "
           r"two hidden layers and no searched hyperparameter.")
    return table("tab:S6", cap, "cccccc",
                 r"Fold & LBP + KNN: $k$ & GLCM + MLP: hidden units & MobileNetV2: $C$ & EfficientNet-B0: $C$ & SqueezeNet: $C$ \\", rows)


def table_s7():
    d = pd.read_csv(os.path.join(RESULT_DIR, "calibration_layer", "layer_per_fold.csv"))
    rows = []
    for e in EXPERTS:
        cells = []
        for k in range(5):
            x = d[(d.fold == k) & (d.expert == e)].iloc[0]
            own, iso = f"{x.log_loss_own:.3f}", f"{x.log_loss_isotonic:.3f}"
            cells.append(f"\\textbf{{{iso}}} / {own}" if x.layer == "isotonic" else f"{iso} / \\textbf{{{own}}}")
        rows.append(f"{EXPERT_LABEL[e]} & " + " & ".join(cells) + r" \\")
    cap = (r"Probability layer of each expert in each fold. Each cell gives the log-loss on Val-Tune of the isotonic layer (fitted on "
           r"Val-Calib) and of the classifier's own probabilities, in this order; the layer with the lower log-loss, in bold, is the one "
           r"used by ELGMF (ties keep the own probabilities).")
    return table("tab:S7", cap, "lccccc", r"Expert & Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4 \\", rows, size="scriptsize")


def table_s8():
    p = os.path.join(RESULT_DIR, "clinical_cost.csv")
    if not os.path.exists(p):
        print(f"  S8 skipped: {p} not found (run scripts/run_clinical_cost.py)")
        return None
    c = pd.read_csv(p).set_index("method")
    names = [("A1 uniform (uncalibrated)", "A1 Uniform, own probabilities"), ("A2 uniform (calibrated)", "B1 Soft Voting"),
             ("Best single", "Best Single ($E_4$)"), ("B0 hard voting", "B0 Hard Voting"), ("B2 static weights", "B2 Weighted"),
             ("B3 confidence only (alpha of ELGMF)", "B3 Confidence"), ("B4 focus only (beta of ELGMF)", "B4 Focus"),
             ("B6 stacking", "B6 Stacking"), ("Learned gate (S)", "B8a Learned gate (S)"),
             ("Learned gate (S, R of the CNNs)", "B8b Learned gate (S, R)"), ("ELGMF", "\\textbf{ELGMF}")]
    rows = []
    for key, lab in names:
        x = c.loc[key]
        rows.append(f"{lab} & {int(x.errors)} & {int(x.tumour_to_notumor)} & {int(x.notumor_to_tumour)} & {int(x.between_tumours)} & "
                    f"{int(round(x.cost_all))} & {int(x.accepted_errors)} & {int(x.accepted_tumour_to_notumor)} & "
                    f"{int(round(x.accepted_cost))} \\\\")
    cap = (r"Clinical cost of the errors. The cost matrix of Table~3 gives 6 to a tumor predicted as no tumor (T$\to$N), 3 to a no-tumor "
           r"image predicted as a tumor (N$\to$T) and 1 to a confusion between two tumor types. Left: the 7{,}023 test images pooled over the "
           r"folds, without rejection. Right: the images that each method accepts when every method accepts the same share of the "
           r"images, 88.0\% (the coverage of ELGMF at its own thresholds is 87.98\%), that is "
           + f"{int(c.loc['ELGMF', 'accepted']):,}".replace(",", "{,}")
           + r" images, the most confident ones for that method.")
    note = (r"Cost = 6 $\times$ T$\to$N + 3 $\times$ N$\to$T + 1 $\times$ between tumors. B0 accepts "
            + f"{int(c.loc['B0 hard voting', 'accepted']):,}".replace(",", "{,}") + r" images because of ties in its confidence.")
    return table("tab:S8", cap, "lcccccccc",
                 r" & \multicolumn{5}{c}{All test images} & \multicolumn{3}{c}{Accepted images} \\" "\n"
                 r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}" "\n"
                 r"Method & Errors & T$\to$N & N$\to$T & Between tumors & Cost & Errors & T$\to$N & Cost \\", rows, note)


def table_s9():
    d = pd.read_csv(os.path.join(RESULT_DIR, "table7_statistical_tests.csv"))
    methods = [("Single_LBP_KNN", "LBP + KNN"), ("Single_GLCM_MLP", "GLCM + MLP"), ("Single_MobileNet_SVM", "MobileNetV2"),
               ("Single_EfficientNet_SVM", "EfficientNet-B0"), ("Single_SqueezeNet_SVM", "SqueezeNet"),
               ("Best_Single", "Best Single"), ("B0_Hard_Voting", "B0 Hard Voting"), ("B1_Uniform", "B1 Soft Voting"),
               ("B2_Static", "B2 Weighted"), ("B3_Conf_Only", "B3 Confidence"), ("B4_Focus_Only", "B4 Focus"),
               ("B6_Stacking", "B6 Stacking")]
    metrics = ["Macro_F1", "Balanced_Accuracy", "ECE", "AURC"]
    rows = []
    for key, lab in methods:
        cells = []
        for m in metrics:
            x = d[(d.Method_B == key) & (d.Metric == m)].iloc[0]
            cells.append(f"{x.W_Pvalue:.4f} & {x.W_Pcorrected:.3f}")
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
    nmin = int((d.W_Pvalue < 0.0626).sum())
    cap = (r"Wilcoxon signed-rank tests of ELGMF against each comparison method over the five folds (two-sided). For each metric, the "
           r"first column is the $p$-value and the second the $p$-value after Holm correction over the 48 tests. With five folds the "
           r"smallest possible two-sided $p$-value is $2/2^5=0.0625$.")
    note = (f"{nmin} of the 48 tests reach the smallest possible value, 0.0625, which is the case when the difference has the same sign in "
            f"the five folds. After Holm correction over 48 tests no Wilcoxon test can be significant at the 5\\% level, so the conclusions "
            f"of the main text rest on the paired $t$-tests, whose assumptions are also fragile with five folds.")
    return table("tab:S9", cap, "lcccccccc",
                 r" & \multicolumn{2}{c}{Macro-F1} & \multicolumn{2}{c}{Balanced accuracy} & \multicolumn{2}{c}{ECE} & "
                 r"\multicolumn{2}{c}{AURC} \\" "\n"
                 r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
                 r"Comparison method & $p$ & $p_{\mathrm{Holm}}$ & $p$ & $p_{\mathrm{Holm}}$ & $p$ & $p_{\mathrm{Holm}}$ & $p$ & "
                 r"$p_{\mathrm{Holm}}$ \\", rows, note, size="scriptsize")


# -- stress test: S10 to S12 ---------------------------------------------------------------------------------------------

STRESS_LEVEL = 2                                    # severity used in the main text
COND_LABEL = {"clean": "Clean", "noise": "Noise", "blur": "Blur", "motion": "Motion", "gamma": "Gamma", "bias": "Bias field",
              "lowres": "Low resolution", "jpeg": "JPEG"}
STRESS_METHODS = [("ELGMF", "ELGMF"), ("ELGMF+T", "ELGMF + temperature"), ("ELGMF (focus fixed)", "ELGMF, focus fixed"),
                  ("B1 uniform", "B1 Uniform"), ("B1+T", "B1 + temperature"),
                  ("B3 confidence only", "B3 Confidence"), ("B4 focus only", "B4 Focus"), ("B6 stacking", "B6 Stacking"),
                  ("Best single", "Best Single ($E_4$)")]
DEGRADATION_TEX = {
    "noise": ("Rician noise", "magnitude of the image plus Gaussian noise on its real and imaginary parts",
              "standard deviation, as a fraction of the full intensity range"),
    "blur": ("Gaussian blur", "loss of in-plane resolution", "standard deviation of the kernel, in pixels of a 512-pixel image"),
    "motion": ("Motion ghosting", "patient motion during the acquisition",
               "translation in pixels of a 512-pixel image, share of the k-space lines affected"),
    "gamma": ("Intensity remapping", "another window and level, or another detector response", r"exponent $\gamma$ of $x\mapsto x^{\gamma}$"),
    "bias": ("Bias field", "coil sensitivity", "standard deviation of the log gain of a smooth multiplicative field"),
    "lowres": ("Low resolution", "low-resolution acquisition",
               r"side in pixels of the reduced image, which is enlarged again (the networks read $224\times224$)"),
    "jpeg": ("JPEG compression", "lossy archive", "JPEG quality factor"),
}


def tsep(n):
    return f"{int(n):,}".replace(",", "{,}")


def _signed(v, k):
    """A signed number with k decimals, without the sign of a zero ('-0.0' becomes '0.0')."""
    t = f"{v:+.{k}f}"
    return f"{abs(v):.{k}f}" if float(t) == 0 else t


def sg(v, k=1):
    return f"${_signed(v, k)}$"


def ci_cell(lo, hi, k=1):
    return rf"$[{_signed(lo, k)},\,{_signed(hi, k)}]$"


def multi_table(label, caption, blocks, note=None, size="scriptsize"):
    """One table float with several panels; each block is (title, colspec, header, rows)."""
    out = [rf"\setcounter{{table}}{{{_number(label) - 1}}}", r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}",
           rf"\label{{{label}}}", rf"\{size}", r"\renewcommand{\arraystretch}{1.0}\setlength{\tabcolsep}{3pt}"]
    for i, (title, colspec, header, rows) in enumerate(blocks):
        out.append(r"\par\smallskip")
        out.append(rf"\textbf{{{title}}}\par\smallskip")
        out += [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header, r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    if note:
        out.append(rf"\par\smallskip\parbox{{0.95\linewidth}}{{\scriptsize {note}}}")
    out.append(r"\end{table}")
    return "\n".join(out)


def _stress_csv(name):
    p = os.path.join(RESULT_DIR, "stress_analysis", name)
    return pd.read_csv(p) if os.path.exists(p) else None


def _main_conditions(main):
    """('clean', then the conditions of the level used in the main text), with the family of each."""
    d = main[(main.family == "clean") | (main.level == STRESS_LEVEL)][["condition", "family"]].drop_duplicates()
    order = ["clean"] + [f"{f}_{STRESS_LEVEL}" for f in corr.FAMILIES]
    return [c for c in order if c in set(d.condition)]


def _recorded_param(fam, lv):
    """Parameter that the stress run wrote in its own output files (None when the files are not there)."""
    path = os.path.join(RESULT_DIR, "stress", f"{fam}_{lv}", "fold0.npz")
    if not os.path.exists(path):
        return None
    v = np.load(path, allow_pickle=False)["param"]
    v = v.item() if np.ndim(v) == 0 else v.tolist()
    if isinstance(v, str):                       # the stress run writes a tuple such as (4.0, 0.4) as text
        v = ast.literal_eval(v)
    return tuple(float(a) for a in v) if isinstance(v, (tuple, list)) else float(v)


def table_s10():
    main = _stress_csv("stress_main.csv")
    if main is None:
        print("  S10 skipped: results/stress_analysis/stress_main.csv not found (run scripts/run_corruption_stress.py and analyze_corruption_stress.py)")
        return None
    run = {f: set(main[main.family == f].level.astype(int)) for f in corr.FAMILIES}
    rows = []
    for fam in corr.FAMILIES:
        title, imitates, unit = DEGRADATION_TEX[fam]
        cells = []
        for lv, p in zip(corr.LEVELS, corr.SPEC[fam]["params"]):
            rec = _recorded_param(fam, lv) if lv in run[fam] else None
            if rec is not None and not np.allclose(np.atleast_1d(rec), np.atleast_1d(p)):
                print(f"  S10: the parameter recorded by the stress run for {fam}_{lv} ({rec}) differs from elgmf/corruptions.py ({p}); the recorded value is shown")
                p = rec
            txt = f"({p[0]:g}, {100 * p[1]:g}\\%)" if fam == "motion" else f"{p:g}"
            cells.append(rf"\textbf{{{txt}}}" if lv in run[fam] else txt)
        rows.append(f"{title} & {imitates} & {unit} & " + " & ".join(cells) + r" \\")
    cap = (r"Degradations of the stress test (Section VI-L). Each family is applied alone to the grey-level test image, with a random "
           r"seed that depends only on the family, the severity and the image, and the degraded image is saved as an 8-bit PNG, so that the "
           r"experts read it as they read the original files. Lengths in pixels are given for a 512-pixel image and scaled with the smaller "
           r"side of each image. The severities in bold were run; the main text uses severity " + str(STRESS_LEVEL) + r".")
    note = (r"The fold models, $\alpha$, $\beta$, $r_0$, $\theta$, the temperatures, the weights of the static fusion, the stacking classifier "
            r"and the choice of the best single expert are those fitted on the clean validation partitions; nothing is retrained. The "
            r"Grad-CAM focus is computed again on every degraded image.")
    return table("tab:S10", cap, "lp{3.9cm}p{4.3cm}ccc",
                 r"Degradation & Imitates & Parameter & Severity 1 & Severity 2 & Severity 3 \\", rows, note, size="scriptsize")


def _verdict_rows(paired, a, b, conds):
    out = []
    for c in conds:
        r = paired[(paired.method_a == a) & (paired.method_b == b) & (paired.condition == c)]
        out.append(r.iloc[0] if len(r) == 1 else None)
    return out


def table_s11():
    main, paired = _stress_csv("stress_main.csv"), _stress_csv("stress_paired.csv")
    if main is None or paired is None:
        print("  S11 skipped: results/stress_analysis/stress_main.csv or stress_paired.csv not found")
        return None
    conds = _main_conditions(main)
    deg = [c for c in conds if c != "clean"]
    fam = lambda c: "clean" if c == "clean" else c.rsplit("_", 1)[0]
    head = "Method & " + " & ".join(COND_LABEL[fam(c)] for c in conds) + r" \\"
    m = main.set_index(["condition", "method"])

    def grid(col, k, scale=1.0):
        rows = []
        for key, lab in STRESS_METHODS:
            if not all((c, key) in m.index for c in conds):
                continue
            cells = [f"{scale * m.loc[(c, key), col]:.{k}f}" for c in conds]
            rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
        return rows

    def contrast(a, b, with_result):
        rows = []
        for c, r in zip(deg, _verdict_rows(paired, a, b, deg)):
            if r is None:
                continue
            cells = [COND_LABEL[fam(c)], sg(r.dF1) + " " + ci_cell(r.dF1_lo, r.dF1_hi), sg(r.drisk, 2) + " " + ci_cell(r.drisk_lo, r.drisk_hi, 2)]
            if with_result:
                cells.append(sdiag.classify_condition(int(r.dF1_verdict), int(r.drisk_verdict)))
            rows.append(" & ".join(cells) + r" \\")
        hdr = r"Condition & Macro-F1 (points) & Selective risk (points)" + (r" & Result \\" if with_result else r" \\")
        return "ccc" + ("c" if with_result else ""), hdr, rows

    def verdict_rows(a, b):
        return [dict(family=fam(c), dF1_verdict=int(r.dF1_verdict), dRisk_verdict=int(r.drisk_verdict))
                for c, r in zip(deg, _verdict_rows(paired, a, b, deg)) if r is not None]

    rule = stressmod.decision_rule(verdict_rows("ELGMF", "B1 uniform"))
    focus = sdiag.focus_rule(verdict_rows("ELGMF", "ELGMF (focus fixed)"))
    cs1, h1, r1 = contrast("ELGMF", "B1 uniform", True)
    cs2, h2, r2 = contrast("ELGMF", "Best single", False)
    cs3, h3, r3 = contrast("ELGMF", "ELGMF (focus fixed)", True)
    ncol = "l" + "c" * len(conds)
    blocks = [("(a) Macro-F1 (\\%, mean over the five folds)", ncol, head, grid("F1_mean", 1)),
              ("(b) ECE (\\%, mean over the five folds)", ncol, head, grid("ECE_mean", 2)),
              ("(c) Selective risk (\\%) at 88\\% coverage, 7{,}023 pooled test images", ncol, head, grid("risk_matched", 2)),
              ("(d) ELGMF minus B1 Uniform (the decision rule)", "l" + cs1, h1, r1),
              ("(e) ELGMF minus Best Single", "l" + cs2, h2, r2),
              ("(f) ELGMF minus ELGMF with the focus scores fixed to their clean mean (the focus rule)", "l" + cs3, h3, r3)]
    cap = (rf"Stress test at severity {STRESS_LEVEL} (Section VI-L): results of the methods on the clean and on the degraded test images, "
           r"and paired differences. Every method is built as a deployed system would have it: its parameters are fixed on the clean Val-Tune "
           r"images of each fold and applied unchanged to the degraded test images.")
    note = (r"Panels (d) to (f): differences in percentage points with the 95\% percentile interval of a paired bootstrap (2{,}000 resamples "
            r"of the 7{,}023 pooled test images); a positive macro-F1 difference and a negative risk difference favor ELGMF. Result: win "
            r"when ELGMF is better on macro-F1 or on the selective risk (interval excluding 0) and worse on neither, loss in the reverse case, "
            r"mixed when it is better on one and worse on the other. "
            rf"Decision rule of panel (d), fixed before the experiment (wins in at least {rule['need_wins']} of {rule['n_conditions']} conditions and in at "
            rf"least {rule['min_families']} families, at most {rule['max_losses']} loss): ELGMF has {rule['wins']} wins and {rule['losses']} losses "
            rf"and {'meets' if rule['route'] == 'A' else 'does not meet'} it. Focus rule of panel (f), fixed before any degraded focus score was "
            rf"computed (it helps with at least 3 wins in 2 families and at most 1 loss, it hurts with at least 3 losses and more losses than wins): "
            rf"{focus['wins']} wins and {focus['losses']} losses, so the observed focus {focus['verdict'] if focus['verdict'] != 'none' else 'has no measurable effect on'}"
            + ("" if focus["verdict"] != "none" else " the results") + ".")
    return multi_table("tab:S11", cap, blocks, note)


def table_s12():
    g, b, main = _stress_csv("stress_gate_diagnostics.csv"), _stress_csv("stress_expert_behaviour.csv"), _stress_csv("stress_main.csv")
    if g is None or b is None or main is None:
        print("  S12 skipped: results/stress_analysis/stress_gate_diagnostics.csv not found (run scripts/analyze_stress_gate.py)")
        return None
    conds = [c for c in _main_conditions(main) if c in set(g.condition)]
    fam = lambda c: "clean" if c == "clean" else c.rsplit("_", 1)[0]
    gi, bi = g.set_index("condition"), b.set_index(["condition", "expert"])
    rows_a = [f"{COND_LABEL[fam(c)]} & {gi.loc[c, 'focus_share']:.0f} & {tsep(gi.loc[c, 'pairs'])} & {gi.loc[c, 'conc_conf']:.1f} & "
              f"{gi.loc[c, 'conc_focus']:.1f} & {gi.loc[c, 'conc_gate']:.1f} \\\\" for c in conds]
    rows_b = []
    for c in conds:
        cells = []
        for e in ("lbp_knn", "glcm_mlp"):
            x = bi.loc[(c, e)]
            cells += [f"{100 * x.macro_f1:.1f}", f"{100 * x.top_class_share:.0f}", f"{x.mean_conf:.2f}", f"{100 * x.acc_conf_hi:.0f} ({100 * x.share_conf_hi:.0f})"]
        rows_b.append(f"{COND_LABEL[fam(c)]} & " + " & ".join(cells) + r" \\")
    rows_c = []
    for c in conds:
        r = gi.loc[c]
        dif = ""
        if "d_f1_lo" in gi.columns and not np.isnan(r.d_f1_lo):
            dif = f" & {sg(r.d_f1)} {ci_cell(r.d_f1_lo, r.d_f1_hi)} & {sg(r.d_risk, 2)} {ci_cell(r.d_risk_lo, r.d_risk_hi, 2)}"
        rows_c.append(f"{COND_LABEL[fam(c)]} & {r.elgmf5_f1:.1f} & {r.elgmf5_risk:.2f} & {r.cnn3_f1:.1f} & {r.cnn3_risk:.2f}{dif} \\\\")
    blocks = [("(a) Gate logit of the three CNN experts and ranking of a right and a wrong expert on the same image",
               "lccccc", r"Condition & Focus term, share of the variance (\%) & Pairs & Confidence (\%) & Focus score (\%) & Gate logit (\%) \\", rows_a),
              ("(b) Handcrafted experts: macro-F1 (\\%), images given to the most predicted class (\\%), mean confidence, accuracy when the confidence is at least 0.9 (\\%) with the share of such images in brackets",
               "l" + "cccc" * 2,
               r" & \multicolumn{4}{c}{LBP + KNN ($E_1$)} & \multicolumn{4}{c}{GLCM + MLP ($E_2$)} \\" "\n"
               r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n"
               r"Condition & F1 & Class & Conf. & Acc. (share) & F1 & Class & Conf. & Acc. (share) \\", rows_b),
              ("(c) ELGMF with five experts against the same gate on the three CNN experts only",
               "lcccc" + ("cc" if "d_f1_lo" in gi.columns else ""),
               r" & \multicolumn{2}{c}{Five experts} & \multicolumn{2}{c}{Three CNNs}"
               + (r" & \multicolumn{2}{c}{Three CNNs minus five} \\" "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" if "d_f1_lo" in gi.columns else r" \\") + "\n"
               + r"Condition & Macro-F1 & Risk & Macro-F1 & Risk" + (r" & Macro-F1 & Risk \\" if "d_f1_lo" in gi.columns else r" \\"), rows_c)]
    cap = (r"Exploratory analyses of the stress test (Section VI-L). They were written after the results of the stress test had been seen, "
           r"they are not part of the decision rules, and they describe what happens in this data without identifying a cause.")
    note = (r"(a) Variances are taken over the 7{,}023 pooled test images and averaged over the three CNN experts; the share is that of the focus "
            r"term $\beta R_i$ in the sum of the variances of $\alpha S_i$ and $\beta R_i$. A pair is formed by two CNN experts of which one is right and "
            r"the other wrong on the same image; the columns give the share of pairs in which the right expert has the higher value (a tie counts one "
            r"half), 50\% meaning that the value does not tell them apart. (c) Macro-F1 in \%, mean over the folds; selective risk in \% at 88\% coverage "
            r"on the pooled images; the differences are in points, with the 95\% interval of a paired bootstrap.")
    return multi_table("tab:S12", cap, blocks, note)


# Title of the paper, as it is written in the manuscript (change it here if the title of the manuscript changes).
PAPER_TITLE = "ELGMF: A Selective Explainable Mixture Framework for Brain Tumor MRI Classification"


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{amsmath,amssymb}
\renewcommand{\thetable}{S\arabic{table}}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\title{Supplementary Material for ``@TITLE@''}
\author{Oscar Vianney Eone Etoua, Hippolyte Michel Tapamo Kenfack, Jules Raymond Tapamo}
\date{}
\begin{document}
\maketitle

This file contains the supplementary tables S1 to S12 cited in the main text. Every value is computed by
\texttt{scripts/make\_supplementary\_tables.py} from the files written by the scripts of the code repository, and nothing is retrained.
Section and table numbers refer to the main text.
"""


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(RESULT_DIR, "supplementary"))
    args = ap.parse_args()
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)

    Z = load_folds()
    S5 = split_sizes(Z)
    S5.to_csv(os.path.join(OUT, "S5_split_sizes.csv"), index=False)

    parts = [PREAMBLE.replace("@TITLE@", PAPER_TITLE), table_s1(Z), table_s2(), table_s3(Z), table_s4(), table_s5(S5)]
    for t in (table_s6(), table_s7(), table_s8(), table_s9(), table_s10(), table_s11(), table_s12()):
        if t:
            parts.append(t)
    parts.append(r"\end{document}")
    path = os.path.join(OUT, "elgmf_supplementary.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    cal, tun = S5[S5.split == "Val-Calib"], S5[S5.split == "Val-Tune"]
    print(f"Written {path}")
    print(f"Val-Calib: {cal.total.min()} to {cal.total.max()} images per fold, smallest class {cal[CLASSES].values.min()} images")
    print(f"Val-Tune : {tun.total.min()} to {tun.total.max()} images per fold, smallest class {tun[CLASSES].values.min()} images")
    print("Compile with: pdflatex elgmf_supplementary.tex (twice)")


OUT = None

if __name__ == "__main__":
    main()
