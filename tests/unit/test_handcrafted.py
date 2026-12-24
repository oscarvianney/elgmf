import numpy as np
from PIL import Image

from elgmf.features_handcrafted import extract_glcm_single, extract_lbp_single


def _image(path, size=100, seed=0):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (size, size), dtype=np.uint8)).convert("RGB").save(path)
    return str(path)


def test_paper_descriptor_sizes(tmp_path):
    p = _image(tmp_path / "a.png")
    assert extract_lbp_single(p).shape == (490,)          # 7 x 7 blocks x 10 uniform patterns
    assert extract_glcm_single(p).shape == (48,)          # 2 distances x 4 angles x 6 properties


def test_input_size_argument_keeps_the_grid(tmp_path):
    p = _image(tmp_path / "a.png")
    for size in (112, 336):
        v = extract_lbp_single(p, block_size=size // 7, img_size=size)
        assert v.shape == (490,)
        assert np.isclose(v[:10].sum(), 1.0, atol=1e-3)   # each block histogram is normalised
