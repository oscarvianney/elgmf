"""
ELGMF - Module 2 : Features handcrafted (LBP + GLCM)
"""

import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.color import rgb2gray
from joblib import Parallel, delayed
import os, time
from elgmf.dataset import load_image_as_gray, load_image_as_numpy
from elgmf.config import *


# -- LBP -----------------------------------------------------------------------

def extract_lbp_single(path, radius=LBP_RADIUS, n_points=LBP_N_POINTS,
                       block_size=LBP_BLOCK_SIZE, img_size=None):
    """
    Extrait le descripteur LBP uniforme patch-wise.

    L'image est divisee en blocs contigus non chevauchants de taille
    block_size x block_size pixels. Un histogramme LBP normalise est
    calcule independamment dans chaque bloc, puis tous les histogrammes
    sont concatenes en un seul vecteur.

    Cette approche preserve l'information spatiale contrairement a un
    histogramme global sur l'image entiere, et est standard dans la
    litterature LBP pour la classification d'images medicales.

    Avec block_size=32 et IMG_SIZE=224 :
      - 7x7 = 49 blocs
      - 49 x (n_points + 2) = 49 x 26 = 1274 features
    """
    img_gray = load_image_as_gray(path, size=img_size or IMG_SIZE)
    img_uint8 = (img_gray * 255).astype(np.uint8)

    # Calculer la carte LBP sur toute l'image
    lbp_map = local_binary_pattern(img_uint8, n_points, radius, method='uniform')
    n_bins   = n_points + 2

    H, W = img_uint8.shape
    descriptors = []

    # Decouper en blocs contigus non chevauchants
    for row_start in range(0, H - block_size + 1, block_size):
        for col_start in range(0, W - block_size + 1, block_size):
            block = lbp_map[row_start:row_start + block_size,
                            col_start:col_start + block_size]
            hist, _ = np.histogram(block.ravel(), bins=n_bins,
                                   range=(0, n_bins), density=True)
            descriptors.append(hist)

    # Concatener tous les histogrammes de blocs
    return np.concatenate(descriptors).astype(np.float32)


def extract_lbp_batch(paths, radius=LBP_RADIUS, n_points=LBP_N_POINTS,
                      block_size=LBP_BLOCK_SIZE, n_jobs=-1, img_size=None):
    """Extrait LBP patch-wise pour un batch d'images (parallele)."""
    t0 = time.time()
    feats = Parallel(n_jobs=n_jobs)(
        delayed(extract_lbp_single)(p, radius, n_points, block_size, img_size)
        for p in paths
    )
    elapsed = time.time() - t0
    feats = np.stack(feats)
    n_blocks = ((img_size or IMG_SIZE) // block_size) ** 2
    print(f"  LBP features: {feats.shape} "
          f"({n_blocks} blocs x {n_points+2} bins), "
          f"elapsed={elapsed:.1f}s")
    return feats


# -- GLCM ----------------------------------------------------------------------

GLCM_PROPS = ['contrast', 'correlation', 'energy',
              'homogeneity', 'dissimilarity', 'ASM']

def extract_glcm_single(path,
                        distances=GLCM_DISTANCES,
                        angles=GLCM_ANGLES, img_size=None):
    """Extrait les statistiques GLCM d'une image."""
    img_gray = load_image_as_gray(path, size=img_size or IMG_SIZE)
    img_uint8 = (img_gray * 255).astype(np.uint8)
    # Quantifier en 64 niveaux pour stabilite
    img_q = (img_uint8 // 4).astype(np.uint8)
    glcm = graycomatrix(img_q, distances=distances, angles=angles,
                        levels=64, symmetric=True, normed=True)
    feats = []
    for prop in GLCM_PROPS:
        vals = graycoprops(glcm, prop)  # shape (n_dist, n_angles)
        feats.extend(vals.ravel().tolist())
    return np.array(feats, dtype=np.float32)

def extract_glcm_batch(paths, distances=GLCM_DISTANCES,
                       angles=GLCM_ANGLES, n_jobs=-1, img_size=None):
    """Extrait GLCM pour un batch d'images (parallele)."""
    t0 = time.time()
    feats = Parallel(n_jobs=n_jobs)(
        delayed(extract_glcm_single)(p, distances, angles, img_size) for p in paths
    )
    elapsed = time.time() - t0
    feats = np.stack(feats)
    print(f"  GLCM features: {feats.shape}, elapsed={elapsed:.1f}s")
    return feats


# -- Sauvegarde/Chargement features --------------------------------------------

def save_features(feats, name, fold_idx, save_dir=FEAT_DIR):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{name}_fold{fold_idx}.npy")
    np.save(path, feats)
    return path

def load_features(name, fold_idx, save_dir=FEAT_DIR):
    path = os.path.join(save_dir, f"{name}_fold{fold_idx}.npy")
    if os.path.exists(path):
        return np.load(path)
    return None


# -- Extraction complete pour un fold ------------------------------------------

def extract_handcrafted_for_fold(all_paths, fold_dict, fold_idx,
                                 force=False):
    """
    Extrait LBP et GLCM pour tous les splits d'un fold.
    Sauvegarde et charge depuis le cache si disponible.
    Retourne un dict: {split: {lbp: array, glcm: array}}
    """
    results = {}
    for split_name in ['train', 'val_calib', 'val_tune', 'test']:
        idx = fold_dict[split_name]
        paths = all_paths[idx]
        lbp_cache  = os.path.join(FEAT_DIR,
                                  f"lbp_{split_name}_fold{fold_idx}.npy")
        glcm_cache = os.path.join(FEAT_DIR,
                                  f"glcm_{split_name}_fold{fold_idx}.npy")

        if not force and os.path.exists(lbp_cache):
            lbp_feats = np.load(lbp_cache)
            print(f"  [Cache] LBP {split_name} fold{fold_idx}: {lbp_feats.shape}")
        else:
            print(f"  Extracting LBP {split_name} fold{fold_idx}...")
            lbp_feats = extract_lbp_batch(paths)
            np.save(lbp_cache, lbp_feats)

        if not force and os.path.exists(glcm_cache):
            glcm_feats = np.load(glcm_cache)
            print(f"  [Cache] GLCM {split_name} fold{fold_idx}: {glcm_feats.shape}")
        else:
            print(f"  Extracting GLCM {split_name} fold{fold_idx}...")
            glcm_feats = extract_glcm_batch(paths)
            np.save(glcm_cache, glcm_feats)

        results[split_name] = {'lbp': lbp_feats, 'glcm': glcm_feats}

    return results


if __name__ == "__main__":
    from elgmf.dataset import load_dataset, make_folds
    print("=== Test features handcrafted ===")
    paths, lbls, cls, _ = load_dataset()
    folds = make_folds(paths, lbls)
    fold = folds[0]
    test_paths = paths[fold['test'][:5]]

    lbp = extract_lbp_batch(test_paths, n_jobs=1)
    print("LBP shape:", lbp.shape)

    glcm = extract_glcm_batch(test_paths, n_jobs=1)
    print("GLCM shape:", glcm.shape)
