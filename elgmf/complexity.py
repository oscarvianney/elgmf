"""
ELGMF - Module 9 : Analyse de complexite et runtime
"""

import time, os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from elgmf.config import *


class RuntimeProfiler:
    """Profileur de temps d'execution pour chaque composant."""

    def __init__(self):
        self.records = {}

    def record(self, name, elapsed, n_samples=1):
        if name not in self.records:
            self.records[name] = []
        self.records[name].append({
            'elapsed':    elapsed,
            'n_samples':  n_samples,
            'ms_per_img': elapsed / max(n_samples, 1) * 1000,
        })

    def summary(self):
        rows = []
        for name, entries in self.records.items():
            total_time = sum(e['elapsed'] for e in entries)
            total_imgs = sum(e['n_samples'] for e in entries)
            rows.append({
                'Component':      name,
                'Total_Time_s':   round(total_time, 2),
                'N_Samples':      total_imgs,
                'ms_per_image':   round(total_time/max(total_imgs,1)*1000, 2),
            })
        return pd.DataFrame(rows)


def measure_inference_time(func, *args, n_repeats=3, **kwargs):
    """Mesure le temps d'inference moyen sur n_repeats."""
    times = []
    for _ in range(n_repeats):
        t0 = time.time()
        result = func(*args, **kwargs)
        times.append(time.time() - t0)
    return np.mean(times), np.std(times), result


def compute_theoretical_complexity(n_classes, img_size=IMG_SIZE,
                                   n_experts=5, class_names=CLASS_NAMES):
    """Calcule et affiche la complexite theorique de chaque composant."""
    H = W = img_size
    rows = [
        {'Component': 'LBP extraction',
         'Complexity': 'O(HxW)',
         'Approx':     f'O({H}x{W}) = O({H*W:,})'},
        {'Component': 'GLCM extraction',
         'Complexity': 'O(HxWxDxA)',
         'Approx':     f'O({H}x{W}x{len(GLCM_DISTANCES)}x{len(GLCM_ANGLES)}) '
                       f'= O({H*W*len(GLCM_DISTANCES)*len(GLCM_ANGLES):,})'},
        {'Component': 'CNN feature extraction',
         'Complexity': 'O(F_i) per backbone',
         'Approx':     'MobileNetV2~3.4M, EfficientNet-B0~5.3M, SqueezeNet~1.2M FLOPs'},
        {'Component': 'KNN inference',
         'Complexity': 'O(N_train x d)',
         'Approx':     f'O(N_train x d_LBP)'},
        {'Component': 'MLP inference',
         'Complexity': 'O(d x h + h x C)',
         'Approx':     f'O(d_GLCM x 256 + 256 x {n_classes})'},
        {'Component': 'SVM inference (RBF)',
         'Complexity': 'O(N_sv x d)',
         'Approx':     'Depends on # support vectors'},
        {'Component': 'ELGMF fusion',
         'Complexity': 'O(M x C)',
         'Approx':     f'O({n_experts} x {n_classes}) = O({n_experts*n_classes}) - negligible'},
        {'Component': 'Grad-CAM overhead',
         'Complexity': 'O(F_i) - 1 extra forward+backward',
         'Approx':     'Same order as CNN inference'},
        {'Component': 'Reject decision',
         'Complexity': 'O(C)',
         'Approx':     f'O({n_classes}) - negligible'},
    ]
    return pd.DataFrame(rows)


def plot_runtime_comparison(df_runtime, save_dir=FIG_DIR):
    """Figure 8 : comparaison des temps d'execution."""
    os.makedirs(save_dir, exist_ok=True)
    if df_runtime is None or len(df_runtime) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Total time
    df_sorted = df_runtime.sort_values('Total_Time_s', ascending=True)
    colors = sns.color_palette("Blues_d", len(df_sorted))
    axes[0].barh(df_sorted['Component'], df_sorted['Total_Time_s'],
                 color=colors)
    axes[0].set_title("Total Training/Inference Time (s)", fontweight='bold')
    axes[0].set_xlabel("Seconds")
    axes[0].grid(True, alpha=0.3, axis='x')

    # ms per image
    if 'ms_per_image' in df_sorted.columns:
        axes[1].barh(df_sorted['Component'], df_sorted['ms_per_image'],
                     color=colors)
        axes[1].set_title("Inference Time per Image (ms)", fontweight='bold')
        axes[1].set_xlabel("Milliseconds")
        axes[1].grid(True, alpha=0.3, axis='x')

    plt.suptitle("Computational Cost Analysis", fontweight='bold', fontsize=12)
    plt.tight_layout()
    path = os.path.join(save_dir, "fig8_runtime.png")
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  [Figure 8] Saved: {path}")
    return path
