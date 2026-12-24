#!/usr/bin/env python3
"""Figures of the manuscript that are drawn from the per-image predictions.

    python scripts/make_manuscript_figures.py                 # Figs. 2, 3, 4, 5, 6, 8, 10, 11, 13 (and the data of 7 and 9)
    python scripts/make_manuscript_figures.py --only 2 3 13   # some of them
    python scripts/make_manuscript_figures.py --out figures/manuscript

Everything is recomputed from results/predictions/fold*.npz (written by scripts/run_pipeline.py): no classifier is
retrained and no image is read. Each figure is drawn at the size at which it is printed (the text width of the
journal class is 6.989 in and the column width 3.358 in), so that LaTeX does not scale it and the text keeps its
size: 7.5 to 8.5 pt. The numbers quoted in the captions are printed next to each figure so that they can be compared
with the text.

Figs. 7 and 9 are drawn by scripts/make_fig7.py and scripts/make_fig9.py from the gating dumps that this script writes
(results/gating_dump_fold*.npz, same content as scripts/run_gating_weights_analysis.py). Fig. 1 is drawn by hand and
Fig. 12 by scripts/regenerate_fig6.py (it needs the trained networks and the images).
"""
import argparse
import io
import contextlib
import os
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from elgmf import analysis as A
from elgmf import figcommon as C
from elgmf.config import CLASS_NAMES, FIG_DIR, MIN_COVERAGE, RESULT_DIR
from elgmf.evalutils import available_folds, load_predictions
from elgmf.fusion import RejectOption

# printed widths, in inches (text width and column width of the journal class)
W2, W1 = 6.989, 3.358

NAMES = ["lbp_knn", "glcm_mlp", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]      # E1 .. E5
TAGS = ["E1", "E2", "E3", "E4", "E5"]
LABEL = {"E1": "LBP + KNN", "E2": "GLCM + MLP", "E3": "MobileNetV2 + SVM", "E4": "EfficientNet-B0 + SVM",
         "E5": "SqueezeNet + SVM"}
CLASS_LABEL = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
POOLS = {
    "cnn": ("CNNs only", ["mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]),
    "cnn_lbp": ("CNNs + LBP", ["lbp_knn", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]),
    "cnn_glcm": ("CNNs + GLCM", ["glcm_mlp", "mobilenet_svm", "efficientnet_svm", "squeezenet_svm"]),
    "full": ("Full", NAMES),
}

INK, INK2, MUTED, GRID = C.INK, C.INK2, C.MUTED, C.GRID
BLUE, RED, AMBER = "#3C83CE", "#D6454F", "#E8A33D"                    # correct, wrong, rejected
METHOD = {   # (colour, linestyle, marker) of the methods of Figs. 5 and 10
    "ELGMF": ("#1B3A57", "-", "^"), "B1": ("#8A9596", "-", "o"), "B3": ("#E08A1E", "-", "s"),
    "A1": ("#2A8F7F", "-", "o"), "Best": ("#D6454F", "--", "o"), "B6": ("#8E5BB0", "--", "o"),
    "B0": ("#555555", ":", "o"),
}
BLUES = LinearSegmentedColormap.from_list("elgmf_blue", ["#F5F8FC", "#BBD3EC", "#5B93CB", "#1B3A57"])


# ----------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------
def load_folds():
    ks = available_folds()
    if not ks:
        raise SystemExit("No results/predictions/fold*.npz found: run scripts/run_pipeline.py first.")
    return [A.Fold(load_predictions(k)) for k in ks]


def pool_fold(F, key):
    """Fusion of one expert pool on one fold: alpha and beta tuned on Val-Tune with the clinical-risk criterion and
    theta by RejectOption.tune_theta, as run_pipeline.py does. For the full pool the result is the saved ELGMF."""
    idx = [F.names.index(n) for n in POOLS[key][1]]
    Pv, Pt = F.Pc_v[idx], F.Pc_t[idx]
    Sv, St, Rv, Rt = F.S_v[idx], F.S_t[idx], F.R_v[idx], F.R_t[idx]
    a, b, _ = A.tune_alpha_beta(Pv, F.y_v, Sv, Rv)
    Wt = A.gate_weights(St, Rt, a, b)
    P_el = A.mix(Pt, Wt)
    P_el_v = A.mix(Pv, A.gate_weights(Sv, Rv, a, b))
    ro = RejectOption(cost_matrix=A.COST, class_names=CLASS_NAMES, min_coverage=MIN_COVERAGE)
    with contextlib.redirect_stdout(io.StringIO()):
        theta = float(ro.tune_theta(P_el_v, F.y_v, A.COST))
    return dict(alpha=a, beta=b, theta=theta, W=Wt, P_el=P_el, P_b1=Pt.mean(0),
                P_b3=A.mix(Pt, A.gate_weights(St, Rt, a, 0.0)), y=F.y_t)


def write_gating_dumps(folds, outdir):
    """results/gating_dump_fold<k>.npz in the format read by make_fig7.py and make_fig9.py."""
    os.makedirs(outdir, exist_ok=True)
    for F in folds:
        out = dict(fold=int(F.k), y=np.asarray(F.y_t), r0=float(F.r0), expert_names=np.array(NAMES),
                   cnn_expert_names=np.array([n for n in NAMES if n in F.cnn]),
                   S=F.S_t[[F.names.index(n) for n in NAMES]].T,
                   R=np.stack([F.R_t[F.names.index(n)] for n in NAMES if n in F.cnn], 1))
        for key in ("cnn", "cnn_glcm", "full"):
            p = pool_fold(F, key)
            out[f"W_{key}"], out[f"names_{key}"] = p["W"], np.array(POOLS[key][1])
            out[f"alpha_{key}"], out[f"beta_{key}"] = float(p["alpha"]), float(p["beta"])
        np.savez_compressed(os.path.join(outdir, f"gating_dump_fold{F.k}.npz"), **out)


def collect(folds):
    """Pooled arrays of the five folds, experts in the order E1 .. E5."""
    D = dict(folds=folds)
    cat = lambda f, ax=0: np.concatenate([f(F) for F in folds], axis=ax)
    order = lambda F: [F.names.index(n) for n in NAMES]
    D["y"] = cat(lambda F: F.y_t)
    D["fold"] = cat(lambda F: np.full(len(F.y_t), F.k))
    D["Pc"] = cat(lambda F: F.Pc_t[order(F)], 1)             # (5, N, C) probabilities given to the gate
    D["S"] = D["Pc"].max(2)
    D["R"] = cat(lambda F: F.R_t[order(F)], 1)
    D["Pb"] = cat(lambda F: F.Pb_t[order(F)], 1)             # classifier's own probabilities
    D["Pi"] = np.concatenate([np.stack([F.z["iso_test_" + n] for n in NAMES]) for F in folds], 1).astype(np.float64)
    D["P_el"] = cat(lambda F: F.P_el_t)
    D["acc"] = cat(lambda F: F.P_el_t.max(1) >= F.theta)     # accepted by ELGMF at the theta of its fold
    D["W_el"] = cat(lambda F: np.asarray(F.z["W_ELGMF"], np.float64)[:, order(F)])   # (N, 5) weights of ELGMF
    D["err"] = (D["Pc"].argmax(2) != D["y"][None, :]).astype(int)
    D["theta"] = [F.theta for F in folds]
    meths = {}
    for F in folds:
        for name, (Pt, _) in A.methods(F).items():
            meths.setdefault(name, []).append(np.asarray(Pt, np.float64))
    D["methods"] = {k: np.vstack(v) for k, v in meths.items()}
    D["best_name"] = str(folds[0].z["best_single_name"])
    return D


def ece10(P, y):
    """Top-label ECE with 10 equal-width bins (as the manuscript), in %."""
    return 100 * A.metric_row(P, y)["ECE"]


def save(fig, path_stem, out, dpi=400, pdf=False, png=True):
    os.makedirs(out, exist_ok=True)
    paths = []
    if png:
        paths.append(os.path.join(out, path_stem + ".png"))
        fig.savefig(paths[-1], dpi=dpi, facecolor="white")
    if pdf:
        paths.append(os.path.join(out, path_stem + ".pdf"))
        fig.savefig(paths[-1], facecolor="white")
    plt.close(fig)
    return paths


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=8.5, fontweight="bold", color=INK, pad=5)


def clean(ax, left=True, bottom=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=2.5, width=0.6)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 2: diversity of the experts
# ----------------------------------------------------------------------------------------------------------------
def fig2(D, out):
    err, y = D["err"], D["y"]
    corr = np.corrcoef(err)
    comp = np.zeros((5, 5))
    for i in range(5):
        for j in range(5):
            if i != j:
                both = int(np.sum((err[i] == 1) & (err[j] == 1)))
                comp[i, j] = 1.0 - both / max(1, min(int(err[i].sum()), int(err[j].sum())))
    rate = 100 * err.mean(1)
    n_acc, n = int(D["acc"].sum()), len(y)
    el_pred = D["P_el"].argmax(1)
    risk_el = 100 * float((el_pred[D["acc"]] != y[D["acc"]]).mean())
    ib = NAMES.index(D["best_name"])
    Pbs = D["methods"]["Best single"]
    acc_bs = Pbs.max(1) >= 0.5
    risk_bs = 100 * float((Pbs.argmax(1)[acc_bs] != y[acc_bs]).mean())
    print(f"Fig. 2: error correlation CNN pairs {corr[2, 3]:.3f} {corr[2, 4]:.3f} {corr[3, 4]:.3f}; handcrafted vs CNN "
          f"{corr[:2, 2:].min():.3f} to {corr[:2, 2:].max():.3f}; error rates {np.round(rate, 2)}; "
          f"ELGMF risk {risk_el:.3f} % on {100 * n_acc / n:.2f} %; Best Single ({D['best_name']}) risk {risk_bs:.3f} % on "
          f"{100 * acc_bs.mean():.2f} % at threshold 0.5")

    fig = plt.figure(figsize=(W2, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.18], left=0.062, right=0.995, top=0.875, bottom=0.165, wspace=0.40)

    def heat(ax, M, diag_blank):
        ax.imshow(np.where(np.eye(5, dtype=bool) & diag_blank, np.nan, M), cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(5):
            for j in range(5):
                if diag_blank and i == j:
                    ax.text(j, i, "-", ha="center", va="center", fontsize=7.5, color=MUTED)
                    continue
                v = M[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 else INK)
        ax.set_xticks(range(5), TAGS)
        ax.set_yticks(range(5), TAGS)
        ax.tick_params(length=0, labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks(np.arange(-0.5, 5, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)

    ax = fig.add_subplot(gs[0])
    heat(ax, corr, False)
    title(ax, "(a)  Error correlation")
    ax = fig.add_subplot(gs[1])
    heat(ax, comp, True)
    title(ax, "(b)  Complementarity")
    ax = fig.add_subplot(gs[2])
    cols = [C.EXPERT_COLOR[t] for t in TAGS]
    base = 0.1                                                  # logarithmic axis: the bars start at 0.1 %
    ax.set_yscale("log")
    ax.bar(range(5), rate - base, bottom=base, color=cols, width=0.68, zorder=3)
    for i, v in enumerate(rate):
        ax.text(i, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axhline(risk_el, color="#1B3A57", ls="--", lw=1.2, zorder=4)
    ax.axhline(risk_bs, color=RED, ls=":", lw=1.5, zorder=4)
    ax.set_xticks(range(5), TAGS)
    ax.set_ylim(base, 150)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("Error rate (%), logarithmic axis", fontsize=8, labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    clean(ax)
    ax.legend(handles=[Line2D([], [], color="#1B3A57", ls="--", lw=1.2), Line2D([], [], color=RED, ls=":", lw=1.5)],
              labels=[f"ELGMF {risk_el:.2f}% (cov. {100 * n_acc / n:.2f}%)",
                      f"Best Single {risk_bs:.2f}% (cov. {100 * acc_bs.mean():.2f}%)"],
              loc="upper right", fontsize=7.5, frameon=False, handlelength=2.0, labelspacing=0.3, borderpad=0.1,
              bbox_to_anchor=(1.0, 1.03))
    title(ax, "(c)  Error rate and selective risk")
    return save(fig, "fig_expert_complementarity", out)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 3: confusion matrix of ELGMF
# ----------------------------------------------------------------------------------------------------------------
def fig3(D, out):
    y, pred = D["y"], D["P_el"].argmax(1)
    cm = np.zeros((4, 4), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    pct = 100 * cm / cm.sum(1, keepdims=True)
    print("Fig. 3: recall", np.round(np.diag(pct), 2), "glioma -> meningioma", round(pct[0, 1], 2),
          "meningioma recall", round(pct[1, 1], 2))
    w = 0.75 * 242.67355 / 72.27                       # 0.75 of the column width, as in the manuscript
    fig = plt.figure(figsize=(w, 2.30))
    ax = fig.add_axes([0.285, 0.265, 0.70, 0.72])
    ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{pct[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if pct[i, j] > 55 else INK)
    ax.set_xticks(range(4), CLASS_LABEL, rotation=32, ha="right", rotation_mode="anchor", fontsize=7.5)
    ax.set_yticks(range(4), CLASS_LABEL, fontsize=7.5)
    ax.set_xlabel("Predicted class", fontsize=8, labelpad=2)
    ax.set_ylabel("True class", fontsize=8, labelpad=2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    return save(fig, "fig2_confusion_matrix", out)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 4: reliability diagrams of three experts, before and after isotonic regression
# ----------------------------------------------------------------------------------------------------------------
def reliability(P, y, n_bins=10):
    conf, pred = P.max(1), P.argmax(1)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(conf[m].mean())
            ys.append((pred[m] == y[m]).mean())
            ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def fig4(D, out):
    shown = ["E1", "E3", "E4"]
    layer = {"E1": 1, "E3": 0, "E4": 0}                # row used by ELGMF: 0 = own probabilities, 1 = isotonic
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.62), sharex=True, sharey=True,
                             gridspec_kw=dict(left=0.095, right=0.988, top=0.915, bottom=0.115, wspace=0.10, hspace=0.20))
    rows = [("Classifier probabilities", D["Pb"]), ("After isotonic regression", D["Pi"])]
    for c, t in enumerate(shown):
        k = TAGS.index(t)
        for r, (rname, PP) in enumerate(rows):
            ax = axes[r, c]
            xs, ys, ns = reliability(PP[k], D["y"])
            e = ece10(PP[k], D["y"])
            print(f"   bins: n = {ns.tolist()}")
            print(f"Fig. 4: {t} {rname}: ECE {e:.2f} %")
            ax.plot([0, 1], [0, 1], color="#8A8984", lw=0.9, ls="--", zorder=2)
            big = ns >= 20                                  # bins with fewer than 20 images are drawn hollow
            ax.fill_between(xs[big], ys[big], xs[big], color=AMBER, alpha=0.28, lw=0, zorder=1)
            col = C.EXPERT_COLOR[t] if t != "E3" else "#4F9DE8"
            ax.plot(xs[big], ys[big], color=col, lw=1.4, zorder=3)
            sz = 8 + 26 * np.log10(ns) / np.log10(ns.max())
            ax.scatter(xs[big], ys[big], s=sz[big], color=col, edgecolor="white", linewidth=0.6, zorder=4)
            ax.scatter(xs[~big], ys[~big], s=sz[~big] + 4, facecolor="white", edgecolor=col, linewidth=0.9, zorder=4)
            used = layer[t] == r
            ax.text(0.97, 0.05, f"ECE {e:.2f}%" + ("  (used by ELGMF)" if used else ""), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.6, fontweight="bold", color="white" if used else INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#1B3A57" if used else "white",
                              ec="#1B3A57" if used else GRID, lw=0.6))
            for sp in ax.spines.values():
                sp.set_edgecolor("#1B3A57" if used else "#B9B8AE")
                sp.set_linewidth(1.3 if used else 0.6)
            ax.set_xlim(0, 1.0)
            ax.set_ylim(0, 1.02)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
            ax.grid(color=GRID, lw=0.5, zorder=0)
            ax.tick_params(length=2.5, width=0.6, labelsize=7.5)
            if r == 0:
                ax.set_title(f"{t}  {LABEL[t]}", fontsize=8.5, fontweight="bold", color=INK, pad=4)
            if r == 1:
                ax.set_xlabel("Confidence", fontsize=8, labelpad=2)
            if c == 0:
                ax.set_ylabel("Accuracy", fontsize=8, labelpad=2)
    for r, (rname, _) in enumerate(rows):
        fig.text(0.012, 0.915 - (0.915 - 0.115) * (0.25 + 0.5 * r) - 0.015 * r, rname, rotation=90, ha="center",
                 va="center", fontsize=8, color=INK2)
    return save(fig, "fig4_reliability_diagrams", out)


# ----------------------------------------------------------------------------------------------------------------
# Figs. 5 and 6: expert pool ablation
# ----------------------------------------------------------------------------------------------------------------
def ablation(folds):
    res = {}
    for key in POOLS:
        parts = [pool_fold(F, key) for F in folds]
        row = {}
        for m, pk in (("B1", "P_b1"), ("B3", "P_b3"), ("ELGMF", "P_el")):
            mets = [A.metric_row(p[pk], p["y"]) for p in parts]
            row[m] = dict(f1=np.array([100 * q["F1"] for q in mets]), ece=np.array([100 * q["ECE"] for q in mets]))
        sa, cv = [], []
        for p in parts:
            conf, pred = p["P_el"].max(1), p["P_el"].argmax(1)
            a = conf >= p["theta"]
            sa.append(100 * float((pred[a] == p["y"][a]).mean()))
            cv.append(100 * float(a.mean()))
        row["ELGMF"].update(sel_acc=np.array(sa), cov=np.array(cv))
        res[key] = row
    return res


def fig5(ab, out):
    keys = list(POOLS)
    x = np.arange(4)
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(left=0.058, right=0.995, top=0.80, bottom=0.215,
                                                                         wspace=0.30))
    xl = ["CNNs\nonly", "CNNs\n+ LBP", "CNNs\n+ GLCM", "Full"]
    off = {"B1": -0.12, "B3": 0.0, "ELGMF": 0.12}
    for ax, met, ttl, yl in ((axes[0], "f1", "(a)  Macro-F1 (%)", None), (axes[1], "ece", "(b)  ECE (%)", None),
                             (axes[2], "sel_acc", "(c)  Selective accuracy (%)", None)):
        ax.axvspan(1.5, 3.5, color="#F3E6E6", lw=0, zorder=0)
        for m in (("B1", "B3", "ELGMF") if met != "sel_acc" else ("ELGMF",)):
            col, ls, mk = METHOD[m]
            mu = np.array([ab[k][m][met].mean() for k in keys])
            sd = np.array([ab[k][m][met].std() for k in keys])          # ddof = 0, as in the tables
            o = off[m] if met != "sel_acc" else 0.0
            ax.errorbar(x + o, mu, yerr=sd, color=col, marker=mk, ms=4.6, lw=1.5 if m == "ELGMF" else 1.2, capsize=2.0,
                        elinewidth=0.8, capthick=0.8, label={"B1": "B1 Uniform", "B3": "B3 Confidence-Only",
                                                             "ELGMF": "ELGMF"}[m], zorder=3)
        ax.set_xticks(x, xl, fontsize=7.5)
        ax.set_xlim(-0.45, 3.45)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        clean(ax)
        title(ax, ttl)
        ax.tick_params(labelsize=7.5)
    axes[0].set_ylim(97.6, 99.0)
    axes[1].set_ylim(0, 8.4)
    axes[2].set_ylim(99.0, 100.15)
    for i, k in enumerate(keys):
        axes[2].text(i, 99.04, f"cov.\n{ab[k]['ELGMF']['cov'].mean():.1f}%", ha="center", va="bottom", fontsize=7.5,
                     color=INK2, linespacing=1.05)
    h = [Line2D([], [], color=METHOD[m][0], marker=METHOD[m][2], ms=4.6, lw=1.4) for m in ("B1", "B3", "ELGMF")]
    fig.legend(h, ["B1 Uniform", "B3 Confidence-Only", "ELGMF"], loc="upper right", ncol=3, frameon=False, fontsize=7.8,
               bbox_to_anchor=(0.995, 1.01), handlelength=1.8, columnspacing=1.4)
    fig.text(0.058, 0.972, "Shaded: the pools that contain the GLCM expert", fontsize=7.5, color=MUTED, ha="left",
             va="top")
    print("Fig. 5: " + "; ".join(f"{POOLS[k][0]}: " + ", ".join(
        f"{m} F1 {ab[k][m]['f1'].mean():.2f} ECE {ab[k][m]['ece'].mean():.2f}" for m in ("B1", "B3", "ELGMF")) for k in keys))
    return save(fig, "fig_expert_ablation_main", out)


def fig6(ab, out):
    d = {m: ab["cnn_glcm"][m]["ece"].mean() - ab["cnn"][m]["ece"].mean() for m in ("B1", "B3", "ELGMF")}
    ratio = d["B1"] / d["ELGMF"]
    print(f"Fig. 6: ECE degradation B1 {d['B1']:.3f}, B3 {d['B3']:.3f}, ELGMF {d['ELGMF']:.3f} pp; B1/ELGMF = {ratio:.2f}")
    w = 0.65 * 242.67355 / 72.27
    fig = plt.figure(figsize=(w, 2.25))
    ax = fig.add_axes([0.17, 0.20, 0.80, 0.74])
    ms = ["B1", "B3", "ELGMF"]
    cols = [METHOD[m][0] for m in ms]
    ax.bar(range(3), [d[m] for m in ms], color=cols, width=0.62, zorder=3)
    for i, m in enumerate(ms):
        ax.text(i, d[m] + 0.12, f"+{d[m]:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    ax.annotate("", xy=(2.47, d["ELGMF"]), xytext=(2.47, d["B1"]), arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
    ax.text(2.40, (d["B1"] + d["ELGMF"]) / 2, f"{ratio:.1f}\u00d7\nsmaller", ha="right", va="center", fontsize=7.5,
            color=INK2, bbox=dict(fc="white", ec="none", pad=1.0))
    ax.set_xticks(range(3), ["B1\nUniform", "B3\nConf.-Only", "ELGMF"], fontsize=7.5)
    ax.set_ylabel("ECE increase (pp)", fontsize=8, labelpad=2)
    ax.set_ylim(0, d["B1"] * 1.17)
    ax.set_xlim(-0.55, 2.7)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    clean(ax)
    ax.tick_params(labelsize=7.5)
    return save(fig, "fig_expert_ablation_delta", out)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 8: quartiles of R_i
# ----------------------------------------------------------------------------------------------------------------
def fig8(D, out):
    W = D["W_el"]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 3.30), gridspec_kw=dict(left=0.072, right=0.975, top=0.935, bottom=0.125,
                                                                       wspace=0.30, hspace=0.55))
    qcol = ["#BBD3EC", "#7FAEDC", "#3C83CE", "#1B3A57"]
    for c, t in enumerate(["E3", "E4", "E5"]):
        k = TAGS.index(t)
        R, err = D["R"][k], D["err"][k]
        edges = np.percentile(R, [25, 50, 75])
        q = np.digitize(R, edges)
        w_q = [100 * W[q == b, k].mean() for b in range(4)]
        a_q = [100 * (1 - err[q == b].mean()) for b in range(4)]
        lab = [f"Q{b + 1}\n{R[q == b].min():.1f}-{R[q == b].max():.1f}" for b in range(4)]
        print(f"Fig. 8 {t}: n per quartile {[int((q == b).sum()) for b in range(4)]}; weight % {np.round(w_q, 2)}; "
              f"accuracy % {np.round(a_q, 2)}")
        for r, (vals, yl) in enumerate(((w_q, "Mean weight $w_i(x)$ (%)"), (a_q, "Expert accuracy (%)"))):
            ax = axes[r, c]
            if r == 0:
                ax.set_ylim(0, max(vals) * 1.18)
            else:
                rng = max(vals) - min(vals) + 1.0
                lo, hi = min(vals) - 0.18 * rng, max(vals) + 0.30 * rng
                ax.set_ylim(lo, hi)
                ax.set_yticks([v for v in ax.get_yticks() if lo <= v <= 100.0 and v >= lo + 0.02 * (hi - lo)])
            if r == 0:
                bars = ax.bar(range(4), vals, color=qcol, width=0.66, zorder=3)
                bars[3].set_edgecolor("#D6454F")
                bars[3].set_linewidth(1.4)
            else:                                     # accuracy: dots (the axis does not start at zero)
                ax.plot(range(4), vals, color="#8A9596", lw=1.0, zorder=2)
                ax.scatter(range(4), vals, s=46, color=qcol, edgecolor=["white"] * 3 + ["#D6454F"],
                           linewidth=[0.8] * 3 + [1.6], zorder=3)
            span = ax.get_ylim()[1] - ax.get_ylim()[0]
            for b, v in enumerate(vals):
                ax.text(b, v + (0.015 if r == 0 else 0.070) * span, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5,
                        color=INK, zorder=6,
                        bbox=None if r == 0 else dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
            if r == 1:
                ax.set_xlim(-0.55, 3.55)
            ax.set_xticks(range(4), lab, fontsize=7.5)
            ax.set_ylabel(yl, fontsize=8, labelpad=2)
            ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
            clean(ax)
            ax.tick_params(labelsize=7.5)
            if r == 0:
                title(ax, f"{t}  {LABEL[t].split(' + ')[0]}")
    return save(fig, "fig_ri_wi_quartile_analysis", out)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 10: selective risk against coverage
# ----------------------------------------------------------------------------------------------------------------
def fig10(D, out):
    levels = A.COVERAGE_LEVELS
    y = D["y"]
    mm = D["methods"]
    curves = {"ELGMF": A.risk_coverage_expected(mm["ELGMF"], y, levels)}
    for name in ("A1 uniform (uncalibrated)", "Best single", "B6 stacking", "B3 confidence only (alpha of ELGMF)",
                 "A2 uniform (calibrated)", "B0 hard voting"):
        curves[name] = A.risk_coverage_expected(mm[name], y, levels)
    spec = [("ELGMF", "ELGMF", "ELGMF", 2.2),
            ("A1 uniform (uncalibrated)", "A1 (uncalibrated)", "A1", 1.3),
            ("Best single", "Best Single (E4)", "Best", 1.3),
            ("B6 stacking", "B6 Stacking", "B6", 1.3),
            ("B3 confidence only (alpha of ELGMF)", "B3 Confidence-Only", "B3", 1.3),
            ("A2 uniform (calibrated)", "B1 Uniform", "B1", 1.7),
            ("B0 hard voting", "B0 Hard Voting", "B0", 1.7)]
    el = curves["ELGMF"]
    for name, lab, key, lw in spec[1:]:
        c = curves[name]
        print(f"Fig. 10: ELGMF higher than {lab} at {int((el > c + 1e-9).sum())} of {len(levels)} levels")
    n_acc = int(D["acc"].sum())
    n_err = int((D["P_el"].argmax(1)[D["acc"]] != y[D["acc"]]).sum())
    op = (n_acc / len(y), 100.0 * n_err / n_acc)
    print(f"Fig. 10: ELGMF operating point coverage {100 * op[0]:.2f} %, risk {op[1]:.3f} %")
    w = 388.98 / 72.27
    fig, axes = plt.subplots(1, 2, figsize=(w, 2.85), gridspec_kw=dict(left=0.095, right=0.972, top=0.90, bottom=0.17,
                                                                       wspace=0.27))
    for i, ax in enumerate(axes):
        for name, lab, key, lw in spec:
            col, ls, _ = METHOD[key]
            ax.plot(100 * levels, curves[name], color=col, ls=ls, lw=lw, label=lab, zorder=5 if key == "ELGMF" else 3)
        ax.plot([100 * op[0]], [op[1]], "o", color="#1B3A57", ms=5.5, mec="white", mew=0.8, zorder=7)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Coverage (%)", fontsize=8, labelpad=2)
        ax.set_ylabel("Selective risk (%)", fontsize=8, labelpad=2)
        clean(ax)
        ax.tick_params(labelsize=7.5)
    axes[0].set_xlim(50, 100)
    axes[0].set_ylim(0, 3.7)
    title(axes[0], "(a)  Full range")
    axes[0].legend(loc="upper left", fontsize=7.5, handlelength=2.3, labelspacing=0.28, frameon=False, borderpad=0.2)
    axes[1].set_xlim(70, 100)
    axes[1].set_ylim(0, 1.5)
    title(axes[1], "(b)  Coverage 70-100%")
    return save(fig, "risk_coverage_pooled", out, pdf=True, png=False)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 11: rejection per class
# ----------------------------------------------------------------------------------------------------------------
def fig11(D, out):
    y, pred, acc = D["y"], D["P_el"].argmax(1), D["acc"]
    n = np.array([(y == c).sum() for c in range(4)])
    rej = np.array([((y == c) & ~acc).sum() for c in range(4)])
    wrong = np.array([((y == c) & acc & (pred != c)).sum() for c in range(4)])
    good = n - rej - wrong
    print("Fig. 11: n", n.tolist(), "rejected", rej.tolist(), "accepted wrong", wrong.tolist(), "accepted correct", good.tolist(),
          "reject rate % ", np.round(100 * rej / n, 2).tolist(), "accepted error rate %", np.round(100 * wrong / n, 2).tolist())
    fig, axes = plt.subplots(1, 2, figsize=(W2, 2.55), gridspec_kw=dict(left=0.075, right=0.995, top=0.865, bottom=0.185,
                                                                        wspace=0.22))
    ax = axes[0]
    x = np.arange(4)
    b1 = ax.bar(x - 0.19, 100 * rej / n, 0.36, color=AMBER, label="Rejected", zorder=3)
    b2 = ax.bar(x + 0.19, 100 * wrong / n, 0.36, color=RED, label="Accepted and wrong", zorder=3)
    for xi, v in zip(x - 0.19, 100 * rej / n):
        ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    for xi, v in zip(x + 0.19, 100 * wrong / n):
        ax.text(xi, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, CLASS_LABEL, fontsize=7.5)
    ax.set_ylabel("Share of class images (%)", fontsize=8, labelpad=2)
    ax.set_ylim(0, 19)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    clean(ax)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False, handlelength=1.1, borderpad=0.1)
    title(ax, "(a)  Rejection rate and accepted errors")
    ax = axes[1]
    ax.bar(x, good, 0.62, color=BLUE, label="Accepted and correct", zorder=3)
    ax.bar(x, wrong, 0.62, bottom=good, color=RED, label="Accepted and wrong", zorder=3)
    ax.bar(x, rej, 0.62, bottom=good + wrong, color=AMBER, label="Rejected", zorder=3)
    for xi in x:
        ax.text(xi, good[xi] + wrong[xi] + rej[xi] + 25, f"{n[xi]:,}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(x, CLASS_LABEL, fontsize=7.5)
    ax.set_ylabel("Number of images", fontsize=8, labelpad=2)
    ax.set_ylim(0, 3000)
    ax.set_yticks([0, 500, 1000, 1500, 2000])
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    clean(ax)
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, handlelength=1.1, borderpad=0.1, labelspacing=0.3)
    title(ax, "(b)  Decisions per class")
    return save(fig, "fig10_reject_per_class", out)


# ----------------------------------------------------------------------------------------------------------------
# Fig. 13: focus score by outcome
# ----------------------------------------------------------------------------------------------------------------
def fig13(D, out):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.50), gridspec_kw=dict(left=0.072, right=0.995, top=0.900, bottom=0.235,
                                                                       wspace=0.28))
    for ax, t in zip(axes, ["E3", "E4", "E5"]):
        k = TAGS.index(t)
        R, err = D["R"][k], D["err"][k]
        good, bad = R[err == 0], R[err == 1]
        r_pb, p = stats.pointbiserialr(1 - err, R)
        print(f"Fig. 13 {t}: incorrect {len(bad)}, median R correct {np.median(good):.4f} incorrect {np.median(bad):.4f}, "
              f"r = {r_pb:.4f}, p = {p:.4g}")
        bp = ax.boxplot([good, bad], positions=[0, 1], widths=0.55, patch_artist=True, whis=1.5, showfliers=True,
                        medianprops=dict(color=INK, lw=1.3), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8),
                        flierprops=dict(marker="o", ms=1.8, mfc="none", mec="#8A8984", mew=0.4, alpha=0.7))
        for patch, col in zip(bp["boxes"], (BLUE, RED)):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
            patch.set_edgecolor(INK2)
            patch.set_linewidth(0.8)
        ax.set_xticks([0, 1], [f"Correct\nn = {len(good):,}\nmedian {np.median(good):.2f}",
                               f"Incorrect\nn = {len(bad):,}\nmedian {np.median(bad):.2f}"], fontsize=7.5)
        ax.set_xlim(-0.6, 1.6)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        clean(ax)
        ax.tick_params(labelsize=7.5)
        title(ax, f"{t}  {LABEL[t].split(' + ')[0]}")
        if t == "E3":
            ax.set_ylabel("Focus score $R(x)$", fontsize=8, labelpad=2)
    return save(fig, "fig9_focus_correctness", out, pdf=True, png=False)


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", type=int, default=None, help="figure numbers (2 3 4 5 6 8 10 11 13)")
    ap.add_argument("--out", default=os.path.join(FIG_DIR, "manuscript"))
    args = ap.parse_args()
    want = set(args.only) if args.only else {2, 3, 4, 5, 6, 8, 10, 11, 13}
    folds = load_folds()
    C.apply_style()
    D = collect(folds)
    write_gating_dumps(folds, RESULT_DIR)
    print(f"{len(D['y'])} pooled test images, {len(folds)} folds; dumps for Figs. 7 and 9 in {RESULT_DIR}")
    ab = ablation(folds) if want & {5, 6} else None
    written = []
    if 2 in want: written += fig2(D, args.out)
    if 3 in want: written += fig3(D, args.out)
    if 4 in want: written += fig4(D, args.out)
    if 5 in want: written += fig5(ab, args.out)
    if 6 in want: written += fig6(ab, args.out)
    if 8 in want: written += fig8(D, args.out)
    if 10 in want: written += fig10(D, args.out)
    if 11 in want: written += fig11(D, args.out)
    if 13 in want: written += fig13(D, args.out)
    print("Written:", *written, sep="\n  ")
    print("Figs. 7 and 9: python scripts/make_fig7.py --dump 'results/gating_dump_fold*.npz' --out <dir>; "
          "python scripts/make_fig9.py --dump 'results/gating_dump_fold*.npz' --pool cnn_glcm --out <dir>")


if __name__ == "__main__":
    main()
