#!/usr/bin/env python3
"""Fig. 9: confidence and gating weight.

Panel (a): per-image gating weight of the E2 (GLCM+MLP) expert against its own
           calibrated confidence in one pool.  Hexagonal bins (log count), median and
           interquartile range in 5-point confidence bins, marginal histograms.  The part
           of the weight histogram below the equal share is highlighted, and the number
           printed on the figure is computed by this script from the same arrays, so the
           figure and the text cannot disagree.
Panel (b): mean weight relative to the equal share against the mean calibrated confidence
           of each expert, for the three pools.  Colour of a marker = expert, marker
           shape = pool; a thin vertical segment joins the same expert across the pools.

Inputs for panel (a), in order of preference
  --dump "results/gating_dump_fold*.npz"   per-image dumps written by run_gating_weights_analysis.py;
                                   panel (b) is recomputed from them as well
  --csv  scatter.csv               columns S_E2 and w_E2 (fractions or percent), optional
                                   column fold; panel (b) uses the published numbers
  (nothing)                        SYNTHETIC layout preview, watermarked, placeholder numbers

Examples
  python scripts/make_fig9.py --dump "results/gating_dump_fold*.npz" --pool cnn_glcm --out figs
  python scripts/make_fig9.py --csv scatter.csv --pool full --out figs
  python scripts/make_fig9.py --out preview                    # layout preview only

The correlation between S and w is expected by construction (w is a monotone function of
S in the gating rule); the figure documents the behaviour of the gate, it is not a test of a mechanism.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf import figcommon as C

FIG_W, FIG_H = 6.989, 3.48  # inches: the text width of the class, so that LaTeX does not scale the figure
NEUTRAL = "#D4D2CA"        # marginal histograms, bars outside the highlighted range
POOL_MARKER = {"cnn": dict(marker="o", ms=6.2), "cnn_glcm": dict(marker="s", ms=4.7),
               "full": dict(marker="D", ms=4.5)}


# ----------------------------------------------------------------------------
# Panel (a) data
# ----------------------------------------------------------------------------
def synthetic_scatter(n: int = 7023, seed: int = 11):
    """Toy softmax gate.  Used ONLY for the layout preview; never a result."""
    rng = np.random.default_rng(seed)
    s2 = np.clip(0.30 + 0.70 * rng.beta(2.4, 0.9, n), 0.30, 0.995)
    s_cnn = np.clip(rng.beta(14.0, 0.6, (n, 3)), 0.80, 0.9999)
    g = 2.2 * np.column_stack([s2, s_cnn]) + rng.normal(0.0, 0.11, (n, 4))
    w = np.exp(g - g.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return 100.0 * s2, 100.0 * w[:, 0], None


def read_scatter_csv(path: str):
    arr = np.genfromtxt(path, delimiter=",", names=True, dtype=float, encoding="utf-8")
    names = arr.dtype.names
    if "S_E2" not in names or "w_E2" not in names:
        sys.exit(f"{path}: expected columns S_E2 and w_E2, found {names}")
    S, w = np.asarray(arr["S_E2"], float), np.asarray(arr["w_E2"], float)
    fold = np.asarray(arr["fold"], int) if "fold" in names else None
    if S.max() <= 1.0 + 1e-9:
        S = 100.0 * S
    if w.max() <= 1.0 + 1e-9:
        w = 100.0 * w
    return S, w, fold


def scatter_stats(S, w, eq, fold=None):
    out = dict(n=len(S), r=C.pearson(S, w), rho=C.spearman(S, w),
               share_below=100.0 * float(np.mean(w < eq)), per_fold=[])
    if fold is not None:
        for f in np.unique(fold):
            m = fold == f
            out["per_fold"].append((int(f), int(m.sum()), C.pearson(S[m], w[m]),
                                    100.0 * float(np.mean(w[m] < eq))))
    return out


# ----------------------------------------------------------------------------
# Panel (a)
# ----------------------------------------------------------------------------
def panel_a(fig, rects, S, w, eq, st, preview):
    axm = fig.add_axes(rects["main"])
    axt = fig.add_axes(rects["top"])
    axr = fig.add_axes(rects["right"])

    smin = float(np.floor(S.min() / 5.0) * 5.0)
    smax = 100.0
    wmin = float(np.floor(w.min()))
    wmax = float(np.ceil(max(w.max(), eq + 1.0)))
    axm.set_xlim(smin, smax)
    axm.set_ylim(wmin, wmax)

    hb = axm.hexbin(S, w, gridsize=(30, 19), extent=(smin, smax, wmin, wmax), mincnt=1,
                    cmap=C.orange_cmap(), norm=LogNorm(vmin=1), linewidths=0.3,
                    edgecolors=C.SURFACE, zorder=2)

    # median and interquartile range in 5-point confidence bins
    edges = np.arange(smin, smax + 1e-9, 5.0)
    xc, q1, q2, q3 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (S >= lo) & (S < hi if hi < smax else S <= hi)
        if m.sum() >= 20:
            xc.append(float(S[m].mean()))
            q1.append(float(np.percentile(w[m], 25)))
            q2.append(float(np.percentile(w[m], 50)))
            q3.append(float(np.percentile(w[m], 75)))
    if xc:
        axm.fill_between(xc, q1, q3, color=C.INK, alpha=0.13, lw=0, zorder=3)
        axm.plot(xc, q2, color=C.INK, lw=1.5, solid_capstyle="round", zorder=4)
    # key for the median line and the interquartile band, in the empty upper-left corner
    axm.add_patch(plt.Rectangle((0.035, 0.775), 0.075, 0.038, transform=axm.transAxes,
                                fc=C.INK, alpha=0.13, lw=0, zorder=5))
    axm.add_line(Line2D([0.035, 0.110], [0.794, 0.794], transform=axm.transAxes, color=C.INK,
                        lw=1.5, solid_capstyle="round", zorder=6))
    axm.text(0.125, 0.794, "median and interquartile range", transform=axm.transAxes,
             ha="left", va="center", fontsize=7.5, color=C.INK2, zorder=6)

    axm.axhline(eq, color=C.INK2, lw=0.9, ls=(0, (4, 2)), zorder=5)
    axm.text(smin + 0.8, eq + 0.35, f"equal share ({eq:g}%)", ha="left", va="bottom",
             fontsize=7.5, color=C.INK2, zorder=5)

    axm.set_xlabel(r"Calibrated confidence of E2, $S_2(x)$ (%)", labelpad=3)
    axm.set_ylabel(r"Gating weight of E2, $w_2(x)$ (%)", labelpad=3)
    for sp in ("top", "right"):
        axm.spines[sp].set_visible(False)

    # density key, inside the empty upper-left corner
    cax = axm.inset_axes([0.035, 0.915, 0.30, 0.032])
    cb = fig.colorbar(hb, cax=cax, orientation="horizontal")
    vmax = hb.get_array().max()
    cb.set_ticks([t for t in (1, 10, 100, 1000) if t <= vmax])
    cb.ax.set_xticklabels([str(t) for t in (1, 10, 100, 1000) if t <= vmax])
    cb.ax.tick_params(labelsize=7.5, length=1.5, width=0.5, pad=1)
    cb.outline.set_linewidth(0.0)
    cb.ax.minorticks_off()
    axm.text(0.035, 0.995, "images per bin (log scale)", transform=axm.transAxes, ha="left",
             va="top", fontsize=7.5, color=C.MUTED)

    # annotation block, in the empty upper-left area just under the two keys.  It used to sit in
    # the lower-right corner, where it hid part of the dense cloud and of the median line.
    if preview:
        block = "$r$ = 0.xxx    $\\rho$ = 0.xxx\nxx.x% below equal share\n$N$ = x,xxx"
    else:
        block = (f"$r$ = {st['r']:.3f}    $\\rho$ = {st['rho']:.3f}\n"
                 f"{st['share_below']:.1f}% below equal share\n$N$ = {st['n']:,}")
    axm.text(0.035, 0.735, block, transform=axm.transAxes, ha="left", va="top",
             multialignment="left", fontsize=7.5, color=C.INK2, linespacing=1.25, zorder=6,
             bbox=dict(boxstyle="round,pad=0.30", fc=C.SURFACE, ec="none", alpha=1.0))

    # marginals
    axt.set_xlim(smin, smax)
    axt.hist(S, bins=np.arange(smin, smax + 1e-9, 2.5), color=NEUTRAL, edgecolor=C.SURFACE,
             linewidth=0.3)
    axr.set_ylim(wmin, wmax)
    axr.hist(w, bins=np.arange(wmin, wmax + 1e-9, 1.0), orientation="horizontal",
             color=NEUTRAL, edgecolor=C.SURFACE, linewidth=0.3)
    for p in axr.patches:
        if p.get_y() + p.get_height() <= eq + 1e-9:
            p.set_facecolor(C.EXPERT_COLOR["E2"])
    for ax_, side in ((axt, ("left", "right", "top")), (axr, ("top", "right", "bottom"))):
        ax_.set_xticks([])
        ax_.set_yticks([])
        for sp in side:
            ax_.spines[sp].set_visible(False)
        ax_.spines["bottom" if ax_ is axt else "left"].set_color(C.AXIS)
        ax_.spines["bottom" if ax_ is axt else "left"].set_linewidth(0.6)
    axt.spines["bottom"].set_visible(True)
    axr.spines["left"].set_visible(True)
    # Label of the orange bars.  It is centred at 0.72 x the equal share (weights of about 13 to
    # 23 % for the default pool), where the bars are short, and not at the bottom where they are
    # longest: at the bottom the text ran over the bars.  x in axes units, y in data units.
    axr.text(0.97, 0.72 * eq, "below\nequal\nshare", transform=axr.get_yaxis_transform(),
             ha="right", va="center", fontsize=7.5, color=C.EXPERT_COLOR["E2"], linespacing=1.1)
    return axm


# ----------------------------------------------------------------------------
# Panel (b)
# ----------------------------------------------------------------------------
def _u(s_pct):
    """Horizontal position: -log10(100 - S), so that confidences close to 100 % stay readable."""
    return -np.log10(100.0 - np.asarray(s_pct, float))


def panel_b(fig, rect, ratio, conf):
    ax = fig.add_axes(rect)
    ux = {e: float(_u(conf[e])) for e in C.EXPERT_IDS}
    ax.set_xlim(-1.62, 0.31)
    ax.set_ylim(0.32, 1.80)
    ax.axhspan(0.32, 1.0, color=C.WASH, lw=0, zorder=0)
    for yv in (0.5, 1.5):
        ax.axhline(yv, color=C.GRID, lw=0.6, zorder=0.5)
    ax.axhline(1.0, color=C.INK2, lw=0.8, zorder=1)
    for e in C.EXPERT_IDS:
        ax.axvline(ux[e], color=C.GRID, lw=0.6, zorder=0.6)
    ax.text(-1.60, 1.022, "equal share (1/M)", fontsize=7.5, color=C.MUTED, ha="left", va="bottom")

    for e in C.EXPERT_IDS:                      # the same expert in the pools that contain it
        ys = [ratio[p["key"]][e] for p in C.POOLS if e in p["experts"]]
        if len(ys) > 1:
            ax.plot([ux[e], ux[e]], [min(ys), max(ys)], color=C.EXPERT_COLOR[e], lw=1.3, alpha=0.55,
                    solid_capstyle="round", zorder=2.5)
    for z, pool in enumerate(C.POOLS):
        k = pool["key"]
        for e in sorted(pool["experts"], key=lambda q: ux[q]):
            ax.plot([ux[e]], [ratio[k][e]], ls="none", mfc=C.EXPERT_COLOR[e], mec=C.SURFACE, mew=0.9,
                    zorder=4 + 0.1 * z, **POOL_MARKER[k])
        ax.text(ux["E4"] + 0.10, ratio[k]["E4"], f"{ratio[k]['E4']:.2f}\u00d7", ha="left",
                va="center", fontsize=7.5, color=C.INK2)

    # Experts sit on the axis at their mean confidence (rug), labelled below.  With the
    # published numbers the closest pair of experts is 0.27 in apart and a label is about 0.20
    # in wide, so one row of two-line labels is enough.  If recomputed data bring two experts
    # closer than 0.24 in, the later label drops to a second row (one line, "E3 96.2") under
    # the first row, so that no label overprints another, and a note is printed.
    xmin, xmax = ax.get_xlim()
    inch_per_unit = rect[2] * FIG_W / (xmax - xmin)
    row_end, row_of = [], {}
    for e in sorted(C.EXPERT_IDS, key=lambda k: ux[k]):
        x_in, r = ux[e] * inch_per_unit, 0
        while r < len(row_end) and x_in - row_end[r] < 0.24:
            r += 1
        if r == len(row_end):
            row_end.append(x_in)
        else:
            row_end[r] = x_in
        row_of[e] = r
    n_rows = len(row_end)
    if n_rows > 1:
        print("NOTE: two expert labels are close in panel (b); the later one is on a second row.")
    ax.set_xticks([ux[e] for e in C.EXPERT_IDS])
    ax.set_xticklabels([f"{e}\n{conf[e]:.1f}" if row_of[e] == 0
                        else "\n\n" + f"{e} {conf[e]:.1f}" for e in C.EXPERT_IDS],
                       fontsize=7.5, color=C.INK2)
    ax.tick_params(axis="x", length=0, pad=6)
    for e in C.EXPERT_IDS:
        ax.plot([ux[e]], [0.0], marker="s", ms=5.0, mfc=C.EXPERT_COLOR[e], mec=C.SURFACE,
                mew=0.8, ls="none", clip_on=False, transform=ax.get_xaxis_transform(), zorder=6)

    ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_yticklabels(["0.5", "1.0", "1.5"])
    ax.set_ylabel(r"$\bar{w}_i\,/\,(\mathrm{1}/M)$", labelpad=2)
    ax.set_xlabel(r"Mean calibrated confidence $\bar{S}_i$ (%)" "\n"
                  r"horizontal scale: $-\log_{\mathrm{10}}(\mathrm{100}-\bar{S}_i)$",
                  labelpad=3, linespacing=1.3)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [Line2D([], [], ls="none", mfc="#6E6D68", mec=C.SURFACE, **POOL_MARKER[p["key"]])
               for p in C.POOLS]
    labels = [f"M = {p['M']}  {p['label']}" for p in C.POOLS]
    # opaque white box, so that the thin vertical guides do not run through the legend text
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.01), frameon=True,
              facecolor=C.SURFACE, edgecolor="none", framealpha=1.0, fancybox=False,
              fontsize=7.5, handlelength=1.2, labelcolor=C.INK2, borderpad=0.10,
              labelspacing=0.30)
    return ax


# ----------------------------------------------------------------------------
def write_values(path, source, pool_key, eq, st, ratio, conf):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["# panel (b): per pool and expert"])
        wr.writerow(["source", "pool", "M", "expert", "mean_confidence_pct", "weight_over_equal_share"])
        for p in C.POOLS:
            for e in p["experts"]:
                wr.writerow([source, p["key"], p["M"], e, f"{conf[e]:.2f}",
                             f"{ratio[p['key']][e]:.3f}"])
        wr.writerow([])
        wr.writerow(["# panel (a): E2 in pool " + pool_key, f"equal_share_pct={eq:g}"])
        wr.writerow(["scope", "n", "pearson_r", "spearman_rho", "pct_below_equal_share"])
        if st is not None:
            wr.writerow(["pooled", st["n"], f"{st['r']:.4f}", f"{st['rho']:.4f}",
                         f"{st['share_below']:.2f}"])
            for fo, n, r, sh in st["per_fold"]:
                wr.writerow([f"fold {fo}", n, f"{r:.4f}", "", f"{sh:.2f}"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dump", default=None, help="glob of gating_dump_fold*.npz")
    ap.add_argument("--csv", default=None, help="CSV with columns S_E2, w_E2 [, fold]")
    ap.add_argument("--pool", default="cnn_glcm", choices=[p["key"] for p in C.POOLS],
                    help="pool shown in panel (a); default cnn_glcm (equal share 25%%)")
    ap.add_argument("--out", default=".")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)

    pool = C.POOL_BY_KEY[a.pool]
    if "E2" not in pool["experts"]:
        sys.exit("Panel (a) needs a pool that contains E2 (cnn_glcm or full).")
    eq = 100.0 / pool["M"]

    preview = False
    ratio, conf = C.PUB_RATIO, C.PUB_CONF
    source = "published_manuscript"
    if a.dump:
        d = C.load_dumps(a.dump)
        weight, ratio, conf = C.tables_from_dumps(d)
        for m in C.compare_with_published(weight, ratio, conf):
            print("  ", m)
        j = d["ids"][a.pool].index("E2")
        S = 100.0 * d["S"][:, C.EXPERT_IDS.index("E2")]
        w = 100.0 * d["W"][a.pool][:, j]
        fold = d["fold"]
        source = "recomputed_from_dumps"
    elif a.csv:
        S, w, fold = read_scatter_csv(a.csv)
    else:
        S, w, fold = synthetic_scatter()
        preview = True

    st = scatter_stats(S, w, eq, fold)
    if not preview:
        print(f"Panel (a), E2 in pool {a.pool}: N = {st['n']}, Pearson r = {st['r']:.3f}, "
              f"Spearman rho = {st['rho']:.3f}, {st['share_below']:.1f} % below the equal share "
              f"({eq:g} %)")
        for fo, n, r, sh in st["per_fold"]:
            print(f"   fold {fo}: N = {n}, r = {r:.3f}, {sh:.1f} % below equal share")

    C.apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    def rect(l, b, w_, h):
        return [l / FIG_W, b / FIG_H, w_ / FIG_W, h / FIG_H]

    rects = dict(main=rect(0.62, 0.80, 2.55, 1.98),
                 top=rect(0.62, 2.82, 2.55, 0.36),
                 right=rect(3.22, 0.80, 0.50, 1.98))
    panel_a(fig, rects, S, w, eq, st, preview)
    panel_b(fig, rect(4.42, 0.80, 2.42, 1.98), ratio, conf)

    fig.text(0.05 / FIG_W, 3.31 / FIG_H, f"(a)  E2 weight against its own confidence, pool M = {pool['M']}",
             fontsize=8.5, fontweight="bold", color=C.INK, ha="left", va="bottom")
    fig.text(3.82 / FIG_W, 3.31 / FIG_H, "(b)  Relative weight against mean confidence",
             fontsize=8.5, fontweight="bold", color=C.INK, ha="left", va="bottom")

    if preview:
        fig.text(0.5, 0.5, "SYNTHETIC DATA\nLAYOUT PREVIEW, NOT RESULTS", rotation=14,
                 fontsize=24, fontweight="bold", color="#C0392B", alpha=0.20, ha="center",
                 va="center", zorder=100)
        fig.text(0.995, 0.005, "panel (b) shows published numbers; panel (a) is synthetic",
                 fontsize=7.5, color="#C0392B", ha="right", va="bottom")
        stem = "fig9_PREVIEW_SYNTHETIC"
    else:
        stem = "fig9_confidence_weight"
    paths = C.save_all(fig, stem, a.out, a.dpi)
    vpath = os.path.join(a.out, "fig9_values.csv" if not preview else "fig9_PREVIEW_values.csv")
    write_values(vpath, source, a.pool, eq, None if preview else st, ratio, conf)
    print("Wrote", *paths, vpath, sep="\n  ")


if __name__ == "__main__":
    main()
