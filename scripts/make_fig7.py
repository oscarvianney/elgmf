#!/usr/bin/env python3
"""Fig. 7: mean gating weight of each expert for the three expert pools.

Panel (a): share of the mixture weight, one stacked bar per pool; the thin grey
           bar under each stack is the equal split 1/M, so deviations can be read
           by comparing segment boundaries.
Panel (b): the same weights divided by the equal share (1/M), one line per expert
           across the nested pools.  A value above 1 means more than the equal share.

Usage
  python scripts/make_fig7.py                                   # published numbers
  python scripts/make_fig7.py --dump "gating_dump_fold*.npz"    # recomputed from per-image data
  python scripts/make_fig7.py --out out_dir --dpi 600

Outputs (in --out): fig7_gating_weights.pdf / .png and fig7_values.csv (table view).
No title is drawn inside the figure; the caption belongs in the LaTeX source.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from elgmf import figcommon as C

FIG_W, FIG_H = 6.989, 2.88  # inches: the text width of the class, so that LaTeX does not scale the figure


def build(weight, ratio, conf):
    C.apply_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))

    def ax_in(l, b, w, h):
        return fig.add_axes([l / FIG_W, b / FIG_H, w / FIG_W, h / FIG_H])

    axa = ax_in(0.14, 0.55, 3.30, 1.82)
    axb = ax_in(4.20, 0.55, 2.74, 1.82)

    # ------------------------------------------------------------------ (a)
    n = len(C.POOLS)
    axa.set_xlim(0, 100)
    axa.set_ylim(n - 0.38, -0.52)  # inverted: first pool on top
    bar_h, ghost_h, ghost_dy, head_dy = 0.44, 0.085, 0.322, 0.29
    seg_labels = []
    for r, pool in enumerate(C.POOLS):
        k, M = pool["key"], pool["M"]
        left = 0.0
        for e in pool["experts"]:
            w = weight[k][e]
            axa.barh(r, w, left=left, height=bar_h, color=C.EXPERT_COLOR[e],
                     edgecolor=C.SURFACE, linewidth=1.1, zorder=3)
            t = axa.text(left + w / 2, r, f"$\\mathbf{{{e}}}$\n{w:.1f}",
                         ha="center", va="center", fontsize=7.5, linespacing=1.05,
                         color=C.LABEL_INK[e], zorder=4)
            seg_labels.append((t, left, w, e, k))
            left += w
        for j in range(M):  # equal split reference
            axa.barh(r + ghost_dy, 100.0 / M, left=j * 100.0 / M, height=ghost_h,
                     color=C.GHOST, edgecolor=C.SURFACE, linewidth=1.0, zorder=2)
        head = axa.text(0, r - head_dy, pool["label"], ha="left", va="bottom",
                        fontsize=8.0, fontweight="bold", color=C.INK)
        axa.annotate(f"   M = {M}", xy=(1.0, 0.0), xycoords=head, ha="left", va="bottom",
                     fontsize=7.5, color=C.INK2)
    axa.text(100, ghost_dy + ghost_h / 2 + 0.07, "thin bar: equal split (1/M each)",
             ha="right", va="top", fontsize=7.5, color=C.MUTED)

    axa.set_yticks([])
    for sp in ("left", "top", "right"):
        axa.spines[sp].set_visible(False)
    axa.set_xticks(range(0, 101, 20))
    axa.set_xlabel("Share of the mixture weight (%)", labelpad=3)
    axa.set_title("(a)  Mean gating weight per expert", loc="left", fontsize=8.5,
                  fontweight="bold", color=C.INK, pad=9)

    # ------------------------------------------------------------------ (b)
    axb.set_xlim(-1.08, 3.08)
    axb.set_ylim(0.32, 1.80)
    axb.axhspan(0.32, 1.0, color=C.WASH, lw=0, zorder=0)
    xend = (2.10 - (-1.08)) / (3.08 - (-1.08))        # reference lines stop before the labels of the last pool
    for yv in (0.5, 1.5):
        axb.axhline(yv, xmax=xend, color=C.GRID, lw=0.6, zorder=0.5)
    axb.axhline(1.0, xmax=xend, color=C.INK2, lw=0.8, zorder=1)
    axb.text(-1.0, 0.978, "equal share (1/M)", fontsize=7.5, color=C.MUTED, ha="left",
             va="top")

    xpos = {p["key"]: i for i, p in enumerate(C.POOLS)}
    draw_order = ["E5", "E2", "E1", "E4", "E3"]  # E3 on top of E4 where they coincide
    for e in draw_order:
        pts = [(xpos[p["key"]], ratio[p["key"]][e]) for p in C.POOLS if e in p["experts"]]
        xs, ys = zip(*pts)
        if len(pts) > 1:
            axb.plot(xs, ys, color=C.EXPERT_COLOR[e], lw=1.5, solid_capstyle="round",
                     solid_joinstyle="round", zorder=3)
        axb.plot(xs, ys, ls="none", marker="o", ms=5.0, mfc=C.EXPERT_COLOR[e],
                 mec=C.SURFACE, mew=0.9, zorder=4)

    # Direct labels, placed from the data (no position is written by hand): expert and value at the
    # left edge and at the last point, value only at the points in between. Labels that would overlap
    # are pushed apart; in the middle, the label of a point goes on the side where it has no close neighbour.
    min_gap = 0.082                                   # smallest distance between two labels (data units)

    def spread(items):
        """items: list of [y_wanted, key]; returns {key: y_label} with at least min_gap between labels."""
        items = sorted(items, key=lambda it: it[0])
        ys = [it[0] for it in items]
        for _ in range(60):
            moved = False
            for a in range(len(ys) - 1):
                d = ys[a + 1] - ys[a]
                if d < min_gap - 1e-9:
                    push = (min_gap - d) / 2.0
                    ys[a] -= push
                    ys[a + 1] += push
                    moved = True
            if not moved:
                break
        return {it[1]: y for it, y in zip(items, ys)}

    left_items, right_items, mid = [], [], {}
    for e in C.EXPERT_IDS:
        pools_e = [p for p in C.POOLS if e in p["experts"]]
        for p in pools_e[:-1]:                       # every point but the last one of the expert
            if xpos[p["key"]] == 0:
                left_items.append([ratio[p["key"]][e], e])
            else:
                mid.setdefault(xpos[p["key"]], []).append((ratio[p["key"]][e], e))
        right_items.append([ratio[pools_e[-1]["key"]][e], e])
    for e, yl in spread(left_items).items():
        y = ratio[C.POOLS[0]["key"]][e]
        axb.text(-0.16, yl, f"{e}  {y:.2f}\u00d7", ha="right", va="center", fontsize=7.5, color=C.INK2)
    for e, yl in spread(right_items).items():
        y = ratio[[p for p in C.POOLS if e in p["experts"]][-1]["key"]][e]
        axb.text(2.16, yl, f"{e}  {y:.2f}\u00d7", ha="left", va="center", fontsize=7.5, color=C.INK2)
    for x, lst in mid.items():
        for y, e in lst:
            others = [v for v, k in lst if k != e]
            near_above = any(0 < v - y < 0.16 for v in others)
            near_below = any(0 < y - v < 0.16 for v in others)
            if near_above and not near_below:
                dy, va = -0.075, "top"
            else:
                dy, va = +0.075, "bottom"
            axb.text(x, y + dy, f"{y:.2f}", ha="center", va=va, fontsize=7.5, color=C.MUTED)

    axb.set_xticks([0, 1, 2])
    axb.set_xticklabels(["CNNs\nonly", "CNNs\n+ GLCM", "Full\n(all five)"], fontsize=7.5)
    for i, p in enumerate(C.POOLS):
        axb.text(i, -0.195, f"M = {p['M']}", transform=axb.get_xaxis_transform(), ha="center",
                 va="top", fontsize=7.5, color=C.MUTED)
    axb.set_yticks([0.5, 1.0, 1.5])
    axb.set_yticklabels(["0.5", "1.0", "1.5"])
    axb.set_ylabel(r"$\bar{w}_i\,/\,(\mathrm{1}/M)$", labelpad=2)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    axb.tick_params(axis="x", length=0, pad=4)
    axb.set_title("(b)  Weight relative to the equal share", loc="left", fontsize=8.5,
                  fontweight="bold", color=C.INK, pad=9, x=-0.17)

    # ------------------------------------------------------------------ legend
    handles = [Patch(facecolor=C.EXPERT_COLOR[e], edgecolor="none") for e in C.EXPERT_IDS]
    labels = [f"{e}  {C.EXPERT_NAME[e]}" for e in C.EXPERT_IDS]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5,
               frameon=False, handlelength=0.9, handleheight=0.9, handletextpad=0.5,
               columnspacing=1.6, fontsize=7.5, labelcolor=C.INK2)

    # ------------------------------------------------------------------ fit check
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    problems = []
    for t, left, w, e, k in seg_labels:
        px0 = axa.transData.transform((left, 0))[0]
        px1 = axa.transData.transform((left + w, 0))[0]
        seg_px = abs(px1 - px0)
        txt_px = t.get_window_extent(rend).width
        if txt_px > seg_px - 0.05 * fig.dpi:
            problems.append(f"label {e} in pool {k} ({w:.1f} %) does not fit its segment")
    return fig, problems


def write_csv(path, weight, ratio, conf, source):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["source", "pool", "M", "expert", "name", "mean_weight_pct",
                     "weight_over_equal_share", "mean_calibrated_confidence_pct"])
        for p in C.POOLS:
            for e in p["experts"]:
                wr.writerow([source, p["key"], p["M"], e, C.EXPERT_NAME[e],
                             f"{weight[p['key']][e]:.2f}", f"{ratio[p['key']][e]:.3f}",
                             f"{conf[e]:.2f}"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dump", default=None, help="glob of gating_dump_fold*.npz (per-image data)")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args(argv)

    msgs = C.check_published()
    if msgs:
        print("Published numbers: rounding checks")
        for m in msgs:
            print("  ", m)

    if a.dump:
        d = C.load_dumps(a.dump)
        weight, ratio, conf = C.tables_from_dumps(d)
        missing = [p["key"] for p in C.POOLS if p["key"] not in weight]
        if missing:
            sys.exit(f"The dumps lack the pools {missing}; see gating_dump_snippet.py")
        print(f"Recomputed from {len(d['y'])} test images in {len(d['files'])} fold files.")
        print("Comparison with the published numbers:")
        for m in C.compare_with_published(weight, ratio, conf):
            print("  ", m)
        source = "recomputed_from_dumps"
    else:
        weight, ratio, conf = C.PUB_WEIGHT, C.PUB_RATIO, C.PUB_CONF
        source = "published_manuscript"

    fig, problems = build(weight, ratio, conf)
    for p in problems:
        print("WARNING:", p)
    paths = C.save_all(fig, "fig7_gating_weights", a.out, a.dpi)
    csv_path = os.path.join(a.out, "fig7_values.csv")
    write_csv(csv_path, weight, ratio, conf, source)
    print("Wrote", *paths, csv_path, sep="\n  ")


if __name__ == "__main__":
    main()
