"""
Check that the dataset is where the code expects it, and that it is the one used in the paper.

Usage:
    python scripts/check_dataset.py

Expected layout (the Kaggle "Brain Tumor MRI Dataset" has exactly this layout):

    data/BT-dataset-4-class/
        Training/{glioma,meningioma,notumor,pituitary}/*.jpg
        Testing/{glioma,meningioma,notumor,pituitary}/*.jpg

The folder can be anywhere: set ELGMF_DATA_DIR to the folder that contains Training/ and Testing/.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from elgmf.config import DATASET_ROOT, CLASS_NAMES   # noqa

SPLITS = ["Training", "Testing"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
# image counts of the dataset used in the paper (7,023 images)
PAPER = {"Training": [1321, 1339, 1595, 1457], "Testing": [300, 306, 405, 300]}


def check_structure():
    print("=" * 60)
    print("  Dataset check")
    print("=" * 60)
    print(f"\n  Expected location: {DATASET_ROOT}")
    if not os.path.isdir(DATASET_ROOT):
        print("\n  x folder not found")
        return False
    total, ok, same_as_paper = 0, True, True
    for split in SPLITS:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.isdir(split_dir):
            print(f"  x {split}/ is missing")
            ok = False
            continue
        print(f"\n  {split}/")
        for i, cls in enumerate(CLASS_NAMES):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                print(f"    x {cls}/ is missing")
                ok = False
                continue
            n = sum(1 for p in Path(cls_dir).rglob("*") if p.suffix.lower() in EXTS)
            total += n
            flag = "" if n == PAPER[split][i] else f"   (paper: {PAPER[split][i]})"
            same_as_paper &= (n == PAPER[split][i])
            print(f"    {cls:<12}: {n:>5} images{flag}")
    print(f"\n  Total: {total} images (paper: 7,023)")
    if ok and total == 0:
        print("  x no image found")
        ok = False
    if ok and not same_as_paper:
        print("  ! the counts differ from the paper: you are not using the same version of the dataset.")
    return ok


if __name__ == "__main__":
    if check_structure():
        print("\n  OK. Next: python scripts/run_pipeline.py\n")
    else:
        print(f"\n  Put the dataset in data/BT-dataset-4-class/ (with Training/ and Testing/ inside),")
        print("  or set ELGMF_DATA_DIR to the folder that contains Training/ and Testing/.\n")
        sys.exit(1)
