"""
ELGMF - central configuration.

Every hyper-parameter of the paper is defined here. The default values reproduce the paper.
Paths are resolved from the repository root. A few settings can be overridden with environment
variables (used by the smoke tests and by the Kaggle / Colab instructions); none of them is needed
to reproduce the paper:

    ELGMF_DATA_DIR         folder that contains Training/ and Testing/ (default: data/BT-dataset-4-class)
    ELGMF_ROOT             project root (default: the folder that contains this package)
    ELGMF_DEVICE           cpu or cuda (default: cuda when available)
    ELGMF_NUM_WORKERS      DataLoader workers (default 0; use 2 to 4 on Linux with a GPU)
    ELGMF_USE_SAVED_SPLITS 0 to ignore splits/image_list.csv and scan the folders instead

Test-only overrides (the paper uses the defaults): ELGMF_IMG_SIZE, ELGMF_N_FOLDS,
ELGMF_FINETUNE_EPOCHS, ELGMF_FINETUNE_BATCH, ELGMF_PRETRAINED=0 (no ImageNet download).
"""

import os
from pathlib import Path
import numpy as np


def _env_int(name, default):
    v = os.environ.get(name)
    return int(v) if v not in (None, "") else default


# -- Paths ----------------------------------------------------------------------
ROOT       = Path(os.environ.get("ELGMF_ROOT", Path(__file__).resolve().parents[1]))
BASE_DIR   = str(ROOT)

FEAT_DIR   = str(ROOT / "features")
MODEL_DIR  = str(ROOT / "models")
RESULT_DIR = str(ROOT / "results")
FIG_DIR    = str(ROOT / "figures")
LOG_DIR    = str(ROOT / "logs")
SPLIT_DIR  = str(ROOT / "splits")

# -- Dataset --------------------------------------------------------------------
# Expected structure (the Kaggle "Brain Tumor MRI Dataset" has exactly this layout):
#   <DATASET_ROOT>/Training/{glioma,meningioma,notumor,pituitary}/*.jpg
#   <DATASET_ROOT>/Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
# Training/ and Testing/ are merged before the stratified k-fold (7,023 images).

DATASET_NAME = "BT-dataset-4-class"


def _find_dataset_root():
    env = os.environ.get("ELGMF_DATA_DIR")
    if env:
        return env
    for cand in (ROOT / "data" / DATASET_NAME, ROOT / DATASET_NAME):
        if cand.is_dir():
            return str(cand)
    return str(ROOT / "data" / DATASET_NAME)


DATASET_ROOT = _find_dataset_root()
DATA_DIR     = DATASET_ROOT          # alias used by run_pipeline.py
TRAINING_DIR = os.path.join(DATASET_ROOT, "Training")
TESTING_DIR  = os.path.join(DATASET_ROOT, "Testing")

# False = merge Training+Testing and run the full k-fold (paper)
# True  = keep Testing as a fixed test set, k-fold on Training only
USE_TRAIN_TEST_SPLIT = False

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# -- Pre-processing ---------------------------------------------------------------
IMG_SIZE      = _env_int("ELGMF_IMG_SIZE", 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# -- Cross-validation -------------------------------------------------------------
N_FOLDS         = _env_int("ELGMF_N_FOLDS", 5)
RANDOM_STATE    = 42
VAL_CALIB_RATIO = 0.5

# -- CNN fine-tuning --------------------------------------------------------------
CNN_BACKBONES     = ["mobilenet_v2", "efficientnet_b0", "squeezenet1_0"]
FINETUNE_EPOCHS   = _env_int("ELGMF_FINETUNE_EPOCHS", 15)
FINETUNE_LR       = 1e-4
FINETUNE_BATCH    = _env_int("ELGMF_FINETUNE_BATCH", 32)
FINETUNE_PATIENCE = 4
PRETRAINED        = os.environ.get("ELGMF_PRETRAINED", "1") != "0"
NUM_WORKERS       = _env_int("ELGMF_NUM_WORKERS", 0)

# -- Handcrafted features ---------------------------------------------------------
LBP_RADIUS     = 1    # radius 1: standard choice for MRI texture
LBP_N_POINTS   = 8    # P = 8 neighbours, uniform patterns -> 10 bins per block
LBP_BLOCK_SIZE = 32   # patch-wise: 32x32 blocks -> 7x7 = 49 blocks -> 49 x 10 = 490 features
GLCM_DISTANCES = [1, 2]
GLCM_ANGLES    = [0, 0.785, 1.571, 2.356]

# -- Classifiers ------------------------------------------------------------------
SVM_C_VALUES = [0.1, 1.0, 10.0, 100.0]
SVM_KERNEL   = "rbf"
KNN_K_VALUES = [3, 5, 7, 11, 15]
MLP_HIDDEN   = (256, 128)
MLP_MAX_ITER = 500
MLP_LR       = 1e-3

# -- ELGMF fusion -----------------------------------------------------------------
ALPHA_VALUES = [0.0, 0.5, 1.0, 2.0, 5.0]
BETA_VALUES  = [0.0, 0.5, 1.0, 2.0, 5.0]
GRAD_CAM_EPS = 1e-6

# -- Clinical cost matrix ---------------------------------------------------------
# C(y, c) = cost of predicting c when the true class is y.
# Predicting "notumor" for a tumour costs 6; predicting a tumour for "notumor" costs 3.
COST_MATRIX = {
    #                glioma  meningioma  notumor  pituitary
    "glioma":     [0,      1,          6,       1],
    "meningioma": [1,      0,          6,       1],
    "notumor":    [3,      3,          0,       3],
    "pituitary":  [1,      1,          6,       0],
}
LAMBDA1 = 1.0
LAMBDA2 = 0.5

# -- Reject threshold -------------------------------------------------------------
THETA_VALUES = np.linspace(0.3, 0.95, 14).tolist()   # 14 evenly spaced thresholds
MIN_COVERAGE = 0.70

# -- Grad-CAM ---------------------------------------------------------------------
GRADCAM_N_EXAMPLES = 6

# -- Statistics -------------------------------------------------------------------
ALPHA_STAT = 0.05

# -- Reproducibility --------------------------------------------------------------
SEED = 42
