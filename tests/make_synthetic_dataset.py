"""
Create a tiny synthetic stand-in for the brain-MRI dataset, for smoke tests only.

The images are NOT medical images: they are noisy discs on a smooth background whose position, size
and texture depend on the class, so that the four classes are separable but not trivially so. They
let the whole pipeline run in a few minutes on a laptop CPU, which is what the tests need.

    python tests/make_synthetic_dataset.py OUT_DIR [--per-class 120] [--seed 0]

OUT_DIR gets the same layout as the real dataset (Training/ and Testing/ with the four class folders).
"""
import argparse
import os

import numpy as np
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def make_image(cls, rng, size):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    bg = 0.25 + 0.15 * (xx + yy) + rng.normal(0, 0.03, (size, size))
    img = bg.copy()
    if cls == 0:      # glioma: large irregular bright blob, strong texture
        cx, cy, r = rng.uniform(0.35, 0.65, 2).tolist() + [rng.uniform(0.18, 0.28)]
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
        img[m] += 0.35 + rng.normal(0, 0.12, m.sum())
    elif cls == 1:    # meningioma: round, smooth bright disc near the border
        ang = rng.uniform(0, 2 * np.pi)
        cx, cy, r = 0.5 + 0.32 * np.cos(ang), 0.5 + 0.32 * np.sin(ang), rng.uniform(0.10, 0.17)
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
        img[m] += 0.45 + rng.normal(0, 0.02, m.sum())
    elif cls == 3:    # pituitary: small bright disc at the centre-bottom
        cx, cy, r = 0.5 + rng.normal(0, 0.03), 0.68 + rng.normal(0, 0.03), rng.uniform(0.05, 0.09)
        m = ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
        img[m] += 0.5 + rng.normal(0, 0.04, m.sum())
    # class 2 (notumor): background only
    img += rng.normal(0, 0.02, (size, size))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--per-class", type=int, default=120, help="images per class (Training + Testing)")
    ap.add_argument("--test-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.RandomState(a.seed)
    n_test = int(round(a.per_class * a.test_fraction))
    total = 0
    for split, n in (("Training", a.per_class - n_test), ("Testing", n_test)):
        for ci, cname in enumerate(CLASSES):
            d = os.path.join(a.out_dir, split, cname)
            os.makedirs(d, exist_ok=True)
            tag = "Tr" if split == "Training" else "Te"
            for i in range(n):
                size = int(rng.choice([96, 112, 128]))        # several sizes, like the real data
                Image.fromarray(make_image(ci, rng, size)).convert("RGB").save(
                    os.path.join(d, f"{tag}-{cname[:2]}_{i:04d}.jpg"), quality=92)
                total += 1
    print(f"{total} synthetic images written under {a.out_dir}")


if __name__ == "__main__":
    main()
