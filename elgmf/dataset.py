"""
ELGMF - Module 1 : Chargement du dataset BT-dataset-4-class
Fusionne Training/ et Testing/ avant le k-fold stratifie.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from elgmf.config import *


# -- Dataset PyTorch ------------------------------------------------------------

class BrainMRIDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# -- Transforms ----------------------------------------------------------------

def get_train_transform():
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5))], p=0.3),
    ])

def get_val_transform():
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# -- Chargement d'un dossier source --------------------------------------------

def _load_from_dir(root_dir, class_names, source_label=""):
    """Charge toutes les images d'un dossier racine (Training ou Testing)."""
    image_paths, labels = [], []
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}

    for cls_idx, cls_name in enumerate(class_names):
        cls_dir = Path(root_dir) / cls_name
        if not cls_dir.exists():
            # Recherche insensible a la casse
            candidates = [d for d in Path(root_dir).iterdir()
                         if d.is_dir() and d.name.lower() == cls_name.lower()]
            if candidates:
                cls_dir = candidates[0]
            else:
                print(f"  [WARN] '{cls_name}' non trouve dans {root_dir}")
                continue

        imgs = [str(p) for p in cls_dir.rglob('*')
                if p.suffix.lower() in exts]
        if not imgs:
            print(f"  [WARN] Aucune image dans {cls_dir}")
            continue

        image_paths.extend(imgs)
        labels.extend([cls_idx] * len(imgs))
        if source_label:
            print(f"    [{source_label}] {cls_name}: {len(imgs)} images")

    return image_paths, labels


# -- Chargement complet du dataset ---------------------------------------------

def load_dataset(class_names=CLASS_NAMES):
    """
    Load and merge Training/ and Testing/ of the BT-dataset-4-class dataset.

    Strategy (USE_TRAIN_TEST_SPLIT=False, the paper):
        - everything is merged -> stratified k-fold on the whole set
    Strategy (USE_TRAIN_TEST_SPLIT=True):
        - Testing/ becomes a fixed test set, k-fold on Training/ only

    If splits/image_list.csv exists (written by scripts/export_splits.py), the images are read in
    exactly that order, so that the fold indices are identical on every machine (Windows, Linux,
    Kaggle). Set ELGMF_USE_SAVED_SPLITS=0 to scan the folders instead.

    Returns: (image_paths, labels, class_names, df_summary)
    """
    print(f"\nLoading dataset: {DATASET_NAME}")
    print(f"  Root: {DATASET_ROOT}")

    all_paths, all_labels = [], []
    saved = None
    if os.environ.get("ELGMF_USE_SAVED_SPLITS", "1") != "0" and not USE_TRAIN_TEST_SPLIT:
        from elgmf.splits import load_saved_image_list
        saved = load_saved_image_list(DATASET_ROOT, class_names)

    if saved is not None:
        all_paths, all_labels = list(saved[0]), list(saved[1])
        print(f"  Image list read from splits/image_list.csv ({len(all_paths)} images)")
    else:
        # -- Training/
        if os.path.exists(TRAINING_DIR):
            print("  Folder Training/")
            p, l = _load_from_dir(TRAINING_DIR, class_names, "Train")
            all_paths.extend(p)
            all_labels.extend(l)
        else:
            print(f"  [WARN] Training/ not found: {TRAINING_DIR}")

        # -- Testing/ (merged or kept apart, depending on the configuration)
        if os.path.exists(TESTING_DIR):
            if not USE_TRAIN_TEST_SPLIT:
                print("  Folder Testing/ (merged with Training for the k-fold)")
                p, l = _load_from_dir(TESTING_DIR, class_names, "Test+merge")
                all_paths.extend(p)
                all_labels.extend(l)
            else:
                print("  Folder Testing/ (kept as a fixed test set)")
        else:
            print(f"  [WARN] Testing/ not found: {TESTING_DIR}")

    if not all_paths:
        raise RuntimeError(
            f"No image found in {DATASET_ROOT}.\n"
            f"Put the dataset in data/{DATASET_NAME}/ (with Training/ and Testing/ inside) "
            f"or set the environment variable ELGMF_DATA_DIR."
        )

    all_paths  = np.array(all_paths)
    all_labels = np.array(all_labels, dtype=np.int64)

    # -- Summary
    df = pd.DataFrame({'class': [class_names[l] for l in all_labels],
                       'label': all_labels, 'path': all_paths})
    df_summary = df.groupby('class').size().reset_index(name='count')
    df_summary['percentage'] = (
        df_summary['count'] / len(df) * 100).round(1)
    order = {c: i for i, c in enumerate(class_names)}
    df_summary['_order'] = df_summary['class'].map(order)
    df_summary = df_summary.sort_values('_order').drop('_order', axis=1)

    print(f"\n  Total: {len(all_paths)} images, "
          f"{len(set(all_labels))} classes")
    print(df_summary.to_string(index=False))

    return all_paths, all_labels, class_names, df_summary


# -- Test set fixe (si USE_TRAIN_TEST_SPLIT=True) ------------------------------

def load_fixed_test_set(class_names=CLASS_NAMES):
    """Charge uniquement Testing/ comme test set fixe."""
    if not os.path.exists(TESTING_DIR):
        return None, None
    print("\nChargement du test set fixe (Testing/)...")
    p, l = _load_from_dir(TESTING_DIR, class_names, "Test")
    return np.array(p), np.array(l, dtype=np.int64)


# -- Generation des folds ------------------------------------------------------

def make_folds(image_paths, labels, n_folds=N_FOLDS, seed=SEED):
    """
    Genere les indices de folds stratifies avec subdivision Val-Calib/Val-Tune.

    Par fold :
        train      -> entrainement des experts
        val_calib  -> calibration des probabilites
        val_tune   -> tuning alpha, beta, theta, r0
        test       -> evaluation finale (jamais vu)
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []

    for train_val_idx, test_idx in skf.split(image_paths, labels):
        # Extraire une portion de train_val pour la validation
        skf_inner = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed)
        for rem_idx, val_idx in skf_inner.split(
                train_val_idx, labels[train_val_idx]):
            actual_train_idx = train_val_idx[rem_idx]
            actual_val_idx   = train_val_idx[val_idx]
            break   # on ne prend que le premier split interne

        # Subdiviser val en calib / tune (50/50 stratifie)
        np.random.seed(seed)
        perm      = np.random.permutation(len(actual_val_idx))
        n_calib   = max(int(len(actual_val_idx) * VAL_CALIB_RATIO), 1)
        calib_idx = actual_val_idx[perm[:n_calib]]
        tune_idx  = actual_val_idx[perm[n_calib:]]

        folds.append({
            'train':     actual_train_idx,
            'val_calib': calib_idx,
            'val_tune':  tune_idx,
            'test':      test_idx,
        })

    # Saved folds (splits/folds.json) take precedence: they are the folds of the paper
    from elgmf.splits import load_saved_folds
    saved = load_saved_folds(len(labels), n_folds)
    if saved is not None:
        same = all(np.array_equal(folds[k][r], saved[k][r])
                   for k in range(n_folds) for r in ('train', 'val_calib', 'val_tune', 'test'))
        if same:
            print("  [OK] folds identical to splits/folds.json")
        else:
            print("  [WARN] the recomputed folds differ from splits/folds.json "
                  "(library version?): the saved folds are used.")
            folds = saved

    # Summary
    f0 = folds[0]
    print(f"\nFolds generes ({n_folds}-fold stratifie) :")
    print(f"  train={len(f0['train'])}  val_calib={len(f0['val_calib'])}"
          f"  val_tune={len(f0['val_tune'])}  test={len(f0['test'])}"
          f"  (fold 0, a titre indicatif)")

    return folds


# -- Utilitaires image ---------------------------------------------------------

def load_image_as_numpy(path, size=IMG_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size))
    return np.array(img, dtype=np.float32) / 255.0

def load_image_as_gray(path, size=IMG_SIZE):
    img = Image.open(path).convert("L").resize((size, size))
    return np.array(img, dtype=np.float32) / 255.0

def get_dataloader(image_paths, labels, transform,
                   batch_size=32, shuffle=False, num_workers=None):
    if num_workers is None:
        num_workers = NUM_WORKERS
    ds = BrainMRIDataset(image_paths, labels, transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False)


# -- Figure A : distribution des classes --------------------------------------

def plot_dataset_summary(df_summary, class_names, labels,
                         save_dir=FIG_DIR):
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = sns.color_palette("Blues_d", len(df_summary))

    axes[0].bar(df_summary['class'], df_summary['count'], color=colors)
    axes[0].set_title("Class Distribution", fontweight='bold')
    axes[0].set_xlabel("Class"); axes[0].set_ylabel("Number of images")
    for i, (cnt, pct) in enumerate(
            zip(df_summary['count'], df_summary['percentage'])):
        axes[0].text(i, cnt + 20, f'{cnt}\n({pct}%)',
                     ha='center', fontsize=9)
    axes[0].tick_params(axis='x', rotation=15)

    axes[1].pie(df_summary['count'], labels=df_summary['class'],
                autopct='%1.1f%%', colors=colors, startangle=90)
    axes[1].set_title("Class Proportion", fontweight='bold')

    plt.suptitle(f"Dataset: {DATASET_NAME}", fontweight='bold', fontsize=12)
    plt.tight_layout()
    path = os.path.join(save_dir, "figA_dataset_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [Figure A] Saved: {path}")
    return path


def save_dataset_table(df_summary, folds, labels, save_dir=RESULT_DIR):
    os.makedirs(save_dir, exist_ok=True)
    df_summary.to_csv(
        os.path.join(save_dir, "table1_dataset_summary.csv"), index=False)
    print("  [Table 1] Dataset summary saved")
    return df_summary


# -- Test standalone ------------------------------------------------------------

if __name__ == "__main__":
    print("=== Test chargement dataset ===")
    paths, lbls, cls, df = load_dataset()
    folds = make_folds(paths, lbls)
    plot_dataset_summary(df, cls, lbls)
    save_dataset_table(df, folds, lbls)
    print("\nv Dataset charge avec succes")
