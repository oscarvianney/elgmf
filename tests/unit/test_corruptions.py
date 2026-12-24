import numpy as np
import pytest
from PIL import Image

from elgmf import corruptions as C


def phantom(n=256, seed=0):
    """A smooth bright disc with some texture on a dark background (not a medical image)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n
    disc = ((yy - 0.5) ** 2 + (xx - 0.5) ** 2) < 0.16
    tex = 0.5 + 0.2 * np.sin(14 * xx) * np.cos(11 * yy) + 0.05 * rng.normal(size=(n, n))
    return np.clip(np.where(disc, tex, 0.02), 0, 1)


def u8(x):
    return np.clip(np.rint(x * 255), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("cond", C.CONDITIONS)
def test_every_condition_keeps_shape_and_type(cond):
    a = u8(phantom())
    fam, lv = C.parse_condition(cond)
    b = C.corrupt_array(a, fam, lv, key=5)
    assert b.shape == a.shape and b.dtype == np.uint8
    assert not np.array_equal(a, b)


def test_severity_increases_the_change():
    """On average over images and random draws (one draw of a bias field can come out weaker at a higher level)."""
    imgs = [u8(phantom(seed=s)) for s in range(3)]
    for fam in C.FAMILIES:
        err = [np.mean([np.abs(C.corrupt_array(a, fam, lv, key=k).astype(float) - a).mean() for a in imgs for k in range(6)])
               for lv in C.LEVELS]
        assert err[0] < err[1] < err[2], (fam, err)


def test_same_key_same_pixels_other_key_other_pixels():
    a = u8(phantom())
    x, y, z = (C.corrupt_array(a, "noise", 2, key=k) for k in (7, 7, 8))
    assert np.array_equal(x, y) and not np.array_equal(x, z)


def test_rician_background_has_the_theoretical_mean():
    bg = np.zeros((400, 400), np.uint8)
    for lv, s in zip(C.LEVELS, C.SPEC["noise"]["params"]):
        m = C.corrupt_array(bg, "noise", lv, key=1).mean() / 255.0
        assert abs(m - s * np.sqrt(np.pi / 2)) < 0.003


def test_grey_stays_grey_in_rgb():
    a = u8(phantom())
    rgb = np.stack([a, a, a], -1)
    for fam in C.FAMILIES:
        out = C.corrupt_array(rgb, fam, 2, key=3)
        assert np.array_equal(out[..., 0], out[..., 1]) and np.array_equal(out[..., 1], out[..., 2])
        assert np.array_equal(out[..., 0], C.corrupt_array(a, fam, 2, key=3))


def test_resolution_is_scaled_with_the_image_size():
    small, big = u8(phantom(128)), u8(phantom(512))
    # a blur of sigma 3 for a 512-pixel image is a blur of sigma 0.75 for a 128-pixel image: same relative change
    d_small = np.abs(C.corrupt_array(small, "blur", 2, key=1).astype(float) - small).mean()
    d_big = np.abs(C.corrupt_array(big, "blur", 2, key=1).astype(float) - big).mean()
    assert 0.3 < d_small / d_big < 3.0


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_identity_png_is_lossless_and_keeps_the_mode(tmp_path, mode):
    a = u8(phantom())
    im = Image.fromarray(a) if mode == "L" else Image.fromarray(np.stack([a, a, a], -1))
    src, dst = str(tmp_path / "a.jpg"), str(tmp_path / "a.png")
    im.save(src, quality=90)
    C.corrupt_file(src, dst, "identity", 0, key=1)
    with Image.open(src) as o, Image.open(dst) as n:
        assert n.mode == o.mode == mode and n.format == "PNG"
        assert np.array_equal(np.asarray(o), np.asarray(n))
    assert not (tmp_path / "a.png.part").exists()


def test_conditions_are_parsed_and_unknown_ones_refused():
    assert C.parse_condition("noise_2") == ("noise", 2) and C.parse_condition("identity") == ("identity", 0)
    assert len(C.CONDITIONS) == 21
    for bad in ("noise_4", "noise", "fog_1", "noise_0"):
        with pytest.raises(ValueError):
            C.parse_condition(bad)
