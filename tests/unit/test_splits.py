import json

import numpy as np

from elgmf import splits as S
from elgmf.config import CLASS_NAMES


def test_relative_paths_use_forward_slashes(tmp_path):
    root = tmp_path / "ds"
    p = root / "Training" / "glioma" / "a.jpg"
    assert S.relative_paths([str(p)], str(root)) == ["Training/glioma/a.jpg"]


def test_checksum_depends_on_order_and_labels():
    a = S.checksum(["x", "y"], [0, 1])
    assert a == S.checksum(["x", "y"], [0, 1])
    assert a != S.checksum(["y", "x"], [1, 0])
    assert a != S.checksum(["x", "y"], [0, 2])


def test_export_and_reload_roundtrip(tmp_path, monkeypatch):
    root = tmp_path / "ds"
    paths, labels = [], []
    for c, name in enumerate(CLASS_NAMES):
        d = root / "Training" / name
        d.mkdir(parents=True)
        for i in range(3):
            f = d / f"{i}.jpg"
            f.write_bytes(b"x")
            paths.append(str(f))
            labels.append(c)
    n = len(paths)
    fold = {"train": np.arange(0, 6), "val_calib": np.arange(6, 8), "val_tune": np.arange(8, 10), "test": np.arange(10, 12)}
    out = tmp_path / "splits"
    csv_path, json_path = S.export_splits(paths, np.array(labels), [fold] * 2, str(root), out_dir=str(out))
    got_paths, got_labels = S.load_saved_image_list(str(root), csv_path=csv_path)
    assert list(got_labels) == labels and [str(p) for p in got_paths] == [str(p) for p in paths]
    meta = json.load(open(json_path))
    assert meta["n_images"] == n and meta["n_folds"] == 2
    saved = S.load_saved_folds(n, 2, json_path=json_path)
    assert all(np.array_equal(saved[0][r], fold[r]) for r in fold)
    assert S.load_saved_folds(n + 1, 2, json_path=json_path) is None          # other dataset: ignored
