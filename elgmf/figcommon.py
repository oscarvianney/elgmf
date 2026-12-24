"""Shared palette, typography, published numbers and data loaders for the ELGMF
gating figures (Fig. 7 and Fig. 9).

Colour logic
------------
Hue encodes the expert family (orange: handcrafted features, blue: CNN embeddings
with SVM), lightness encodes the member inside its family, in index order
(E1 < E2, E3 < E4 < E5).  No expert is privileged by its colour.
The five fills were run through the dataviz validator (light surface #FFFFFF):
lightness band and chroma floor pass, worst adjacent colour-vision distance
15.5 (OKLab x 100), worst adjacent normal-vision distance 15.9.  E1 and E3 sit
at 2.2:1 against white, so every segment and marker also carries a visible text
label (identity never relies on colour alone, which also keeps the figure
readable in grayscale print).

Numbers
-------
PUB_* hold the values of the manuscript (Fig. 7
and the text of Section VI), for the final protocol.  When per-image dumps are available
(results/gating_dump_fold*.npz, written by scripts/run_gating_weights_analysis.py) the scripts recompute every
number from the data and print a comparison with the published ones.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import matplotlib as mpl
from matplotlib import font_manager as fm

# ----------------------------------------------------------------------------
# Ink and chrome
# ----------------------------------------------------------------------------
INK, INK2, MUTED = "#0B0B0B", "#52514E", "#898781"
GRID, AXIS, SURFACE = "#E1E0D9", "#C3C2B7", "#FFFFFF"
GHOST, WASH = "#E4E3DD", "#F6F5F1"

# ----------------------------------------------------------------------------
# Experts
# ----------------------------------------------------------------------------
EXPERT_IDS = ["E1", "E2", "E3", "E4", "E5"]
EXPERT_NAME = {
    "E1": "LBP+KNN",
    "E2": "GLCM+MLP",
    "E3": "MobileNetV2",
    "E4": "EfficientNet-B0",
    "E5": "SqueezeNet",
}
EXPERT_COLOR = {
    "E1": "#E8A33D",
    "E2": "#B8620F",
    "E3": "#7BB5F0",
    "E4": "#3C83CE",
    "E5": "#1E5198",
}
LABEL_INK = {"E1": INK, "E2": "#FFFFFF", "E3": INK, "E4": "#FFFFFF", "E5": "#FFFFFF"}

# Names used in run_pipeline.py (EXPERT_DEFINITIONS keys), in E1..E5 order.
PIPELINE_NAME_TO_ID = {
    "lbp_knn": "E1",
    "glcm_mlp": "E2",
    "mobilenet_svm": "E3",
    "efficientnet_svm": "E4",
    "squeezenet_svm": "E5",
}

# Ordinal ramp for pool size (light to dark), validated with --ordinal.
POOL_COLOR = {"cnn": "#9B9992", "cnn_glcm": "#66645D", "full": "#2B2A27"}

POOLS = [
    dict(key="cnn", label="CNNs only", M=3, experts=["E3", "E4", "E5"]),
    dict(key="cnn_glcm", label="CNNs + GLCM", M=4, experts=["E2", "E3", "E4", "E5"]),
    dict(key="full", label="Full", M=5, experts=["E1", "E2", "E3", "E4", "E5"]),
]
POOL_BY_KEY = {p["key"]: p for p in POOLS}

# ----------------------------------------------------------------------------
# Published numbers (7,023 test images, five folds pooled)
# ----------------------------------------------------------------------------
PUB_WEIGHT = {  # mean gating weight, % of the mixture (final protocol; recomputed from results/predictions by the scripts)
    "cnn": {"E3": 38.43, "E4": 41.59, "E5": 19.98},
    "cnn_glcm": {"E2": 17.67, "E3": 30.12, "E4": 35.60, "E5": 16.61},
    "full": {"E1": 19.86, "E2": 13.58, "E3": 23.78, "E4": 31.66, "E5": 11.12},
}
PUB_RATIO = {  # mean weight divided by the equal share 1/M
    "cnn": {"E3": 1.15, "E4": 1.25, "E5": 0.60},
    "cnn_glcm": {"E2": 0.71, "E3": 1.20, "E4": 1.42, "E5": 0.66},
    "full": {"E1": 0.99, "E2": 0.68, "E3": 1.19, "E4": 1.58, "E5": 0.56},
}
PUB_CONF = {"E1": 94.4, "E2": 80.6, "E3": 97.9, "E4": 98.8, "E5": 97.3}  # mean S, %


def check_published(tol_ratio: float = 0.011, tol_sum: float = 0.25) -> list[str]:
    """Sanity checks on the transcribed numbers; returns a list of messages."""
    msgs = []
    for p in POOLS:
        k, M = p["key"], p["M"]
        s = sum(PUB_WEIGHT[k].values())
        if abs(s - 100.0) > tol_sum:
            msgs.append(f"[{k}] weights sum to {s:.2f}, expected 100")
        for e in p["experts"]:
            implied = PUB_WEIGHT[k][e] * M / 100.0
            if abs(implied - PUB_RATIO[k][e]) > tol_ratio:
                msgs.append(
                    f"[{k}] {e}: {PUB_WEIGHT[k][e]} % x {M} / 100 = {implied:.3f}, "
                    f"published ratio {PUB_RATIO[k][e]:.2f}"
                )
    return msgs


# ----------------------------------------------------------------------------
# Sequential ramp (one hue, light to dark) for density, built in OKLCH
# ----------------------------------------------------------------------------
def _oklch_to_hex(L: float, Ch: float, H: float) -> str:
    import math

    a = Ch * math.cos(math.radians(H))
    b = Ch * math.sin(math.radians(H))
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb_lin = (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
    )

    def enc(x: float) -> int:
        x = min(1.0, max(0.0, x))
        v = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        return round(255 * v)

    return "#%02X%02X%02X" % tuple(enc(v) for v in rgb_lin)


def orange_cmap():
    """Single-hue sequential ramp (orange, lightness 0.965 -> 0.48), same hue family as E1/E2."""
    from matplotlib.colors import LinearSegmentedColormap

    stops = [(0.965, 0.025, 75), (0.90, 0.055, 72), (0.83, 0.095, 70), (0.75, 0.125, 66),
             (0.66, 0.135, 60), (0.57, 0.135, 55), (0.48, 0.120, 50)]
    return LinearSegmentedColormap.from_list("elgmf_orange", [_oklch_to_hex(*t) for t in stops])


# ----------------------------------------------------------------------------
# Typography
# ----------------------------------------------------------------------------
def _pick_font() -> str:
    for name in ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"):
        try:
            fm.findfont(name, fallback_to_default=False)
            return name
        except Exception:
            continue
    return "DejaVu Sans"


def apply_style() -> str:
    """Journal style: sans text, TrueType (Type 42) fonts embedded in the PDF."""
    font = _pick_font()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font, "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": font,
            "mathtext.it": f"{font}:italic",
            "mathtext.bf": f"{font}:bold",
            "mathtext.cal": font,
            "mathtext.sf": font,
            "mathtext.tt": font,
            "mathtext.default": "it",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 300,
            "axes.unicode_minus": True,
        }
    )
    return font


def save_all(fig, stem: str, outdir: str, dpi: int = 300) -> list[str]:
    """Save vector PDF and raster PNG; returns the written paths."""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(outdir, f"{stem}.{ext}")
        fig.savefig(p, dpi=dpi, facecolor=SURFACE)
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------
# Small statistics helpers (numpy only)
# ----------------------------------------------------------------------------
def rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), 1-based."""
    a = np.asarray(a)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    start = csum - cnt + 1
    mean_rank = (start + csum) / 2.0
    return mean_rank[inv]


def pearson(x, y) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    x = x - x.mean()
    y = y - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))


def spearman(x, y) -> float:
    return pearson(rankdata(x), rankdata(y))


# ----------------------------------------------------------------------------
# Per-image dumps written by scripts/run_gating_weights_analysis.py
# ----------------------------------------------------------------------------
def _expert_ids(names) -> list[str]:
    names = [str(n) for n in names]
    if all(n in PIPELINE_NAME_TO_ID for n in names):
        return [PIPELINE_NAME_TO_ID[n] for n in names]
    if all(n in EXPERT_IDS for n in names):
        return names
    raise ValueError(
        f"Unrecognised expert names {names}; expected pipeline names "
        f"{list(PIPELINE_NAME_TO_ID)} or ids {EXPERT_IDS}."
    )


def load_dumps(pattern: str) -> dict:
    """Concatenate the per-fold dumps.

    Returns a dict with
      fold (N,), y (N,), S (N, 5) columns in E1..E5 order,
      W[pool] = (N, M_pool) with columns ordered as ids[pool],
      ids[pool] = list of expert ids for that pool,
      alpha[pool], beta[pool] = per-fold arrays.
    """
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No file matches {pattern!r}")
    parts = [np.load(f, allow_pickle=True) for f in files]
    exp_ids = _expert_ids(parts[0]["expert_names"])
    order = [exp_ids.index(e) for e in EXPERT_IDS]
    out = {
        "files": files,
        "fold": np.concatenate([np.full(len(p["y"]), int(p["fold"])) for p in parts]),
        "y": np.concatenate([p["y"] for p in parts]),
        "S": np.concatenate([p["S"][:, order] for p in parts]),
        "W": {},
        "ids": {},
        "alpha": {},
        "beta": {},
    }
    for pool in POOLS:
        k = pool["key"]
        if f"W_{k}" not in parts[0].files:
            continue
        out["ids"][k] = _expert_ids(parts[0][f"names_{k}"])
        out["W"][k] = np.concatenate([p[f"W_{k}"] for p in parts])
        out["alpha"][k] = np.array([float(p[f"alpha_{k}"]) for p in parts])
        out["beta"][k] = np.array([float(p[f"beta_{k}"]) for p in parts])
    return out


def tables_from_dumps(d: dict) -> tuple[dict, dict, dict]:
    """Recompute (weight %, ratio, mean confidence %) from the per-image data."""
    weight, ratio = {}, {}
    for pool in POOLS:
        k, M = pool["key"], pool["M"]
        if k not in d["W"]:
            continue
        mean_w = d["W"][k].mean(axis=0)
        weight[k] = {e: 100.0 * float(mean_w[j]) for j, e in enumerate(d["ids"][k])}
        ratio[k] = {e: float(mean_w[j]) * M for j, e in enumerate(d["ids"][k])}
    conf = {e: 100.0 * float(d["S"][:, i].mean()) for i, e in enumerate(EXPERT_IDS)}
    return weight, ratio, conf


def compare_with_published(weight, ratio, conf, tol_pct=0.15, tol_ratio=0.011) -> list[str]:
    """Readable differences between recomputed and published numbers."""
    msgs = []
    for pool in POOLS:
        k = pool["key"]
        if k not in weight:
            continue
        for e in pool["experts"]:
            dw = weight[k][e] - PUB_WEIGHT[k][e]
            dr = ratio[k][e] - PUB_RATIO[k][e]
            flag = "  <-- differs" if abs(dw) > tol_pct or abs(dr) > tol_ratio else ""
            msgs.append(
                f"{k:9s} {e}: weight {weight[k][e]:6.2f} % (published {PUB_WEIGHT[k][e]:5.1f}), "
                f"ratio {ratio[k][e]:.3f} (published {PUB_RATIO[k][e]:.2f}){flag}"
            )
    for e in EXPERT_IDS:
        dc = conf[e] - PUB_CONF[e]
        flag = "  <-- differs" if abs(dc) > 0.15 else ""
        msgs.append(f"mean confidence {e}: {conf[e]:5.2f} % (published {PUB_CONF[e]:.1f}){flag}")
    return msgs
