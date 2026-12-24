"""
Preview of the 21 degradations of the stress test on one image of the dataset (no model, no torch needed).

    python scripts/show_corruptions.py --image path/to/one_image_of_the_dataset.jpg
    python scripts/show_corruptions.py --image ... --out results/stress_preview.png --tile 256

Writes a PNG with the original image and the 21 conditions (3 severities of each of the 7 families), so that you can check
with your own eyes that the degradations look like what a scanner or an archive can produce before the long run starts.
The random draws are the ones the stress test uses for this image if you give its index with --key (default 0).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from elgmf import corruptions as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default=os.path.join("results", "stress_preview.png"))
    ap.add_argument("--tile", type=int, default=256, help="side of one tile in pixels")
    ap.add_argument("--key", type=int, default=0, help="image index used for the random draws")
    a = ap.parse_args()

    with Image.open(a.image) as im:
        arr = np.asarray(im.convert("L"))
    tiles = [("original", arr)]
    for c in C.CONDITIONS:
        fam, lv = C.parse_condition(c)
        tiles.append((f"{c}  {C.SPEC[fam]['params'][lv - 1]}", C.corrupt_array(arr, fam, lv, a.key)))
    cols, t, h = 8, a.tile, 16
    rows = int(np.ceil(len(tiles) / cols))
    canvas = Image.new("L", (cols * t, rows * (t + h)), 255)
    draw = ImageDraw.Draw(canvas)
    for i, (name, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(img).resize((t, t), Image.BICUBIC), (c * t, r * (t + h) + h))
        draw.text((c * t + 4, r * (t + h) + 2), name, fill=0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    canvas.save(a.out)
    print(f"Written: {a.out}  ({len(tiles) - 1} conditions)")


if __name__ == "__main__":
    main()
