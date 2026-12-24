"""Unit tests use the paper's default configuration: remove the test-only overrides before importing elgmf."""
import os
import sys
from pathlib import Path

for _k in ("ELGMF_IMG_SIZE", "ELGMF_N_FOLDS", "ELGMF_FINETUNE_EPOCHS", "ELGMF_FINETUNE_BATCH", "ELGMF_PRETRAINED",
           "ELGMF_USE_SAVED_SPLITS", "ELGMF_DATA_DIR", "ELGMF_ROOT"):
    os.environ.pop(_k, None)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
