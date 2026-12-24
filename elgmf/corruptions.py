"""
ELGMF - controlled acquisition shifts for the stress test (scripts/run_corruption_stress.py).

Seven families of degradations, three severities each, applied to the grey-level image of a slice. They imitate what
changes when the same kind of image comes from another scanner, another protocol or another archive:

    noise    Rician noise: magnitude of a signal with Gaussian noise on the real and the imaginary part
    blur     Gaussian blur (loss of in-plane resolution)
    motion   patient motion: phase errors on a block of k-space lines, which gives ghosts and blur
    gamma    monotone remapping of the intensities (another window/level or another detector response)
    bias     smooth multiplicative bias field (coil sensitivity)
    lowres   low-resolution acquisition: the image is reduced then enlarged again
    jpeg     lossy JPEG compression

Each function takes a float image in [0, 1] of shape (H, W) and a numpy Generator and returns a float image in [0, 1].
Parameters that are lengths in pixels are given for a 512-pixel image and scaled with min(H, W) / 512, so that the
same condition means the same thing for the 225-pixel and the 630-pixel images of the dataset.

The pixels are a function of (family, level, image key) only: the same condition gives the same image on every machine,
in every fold and in every run. The corrupted image is stored as an 8-bit PNG (lossless), in the mode of the original
(grey or RGB), so that the extractors of the paper read it exactly as they read the original files.

The family "identity" writes the decoded pixels unchanged. It is used by the self-test of the stress script to prove that
reading a PNG written here gives the probabilities saved by run_pipeline.py.
"""
import io
import os
import zlib

import numpy as np
from PIL import Image
from scipy import ndimage

_RES = getattr(Image, "Resampling", Image)
BICUBIC = _RES.BICUBIC

FAMILIES = ("noise", "blur", "motion", "gamma", "bias", "lowres", "jpeg")
LEVELS = (1, 2, 3)

# params[level - 1] is the value of the parameter at that severity
SPEC = {
    "noise":  dict(title="Rician noise", unit="sigma, as a fraction of the full intensity range",
                   params=(0.03, 0.06, 0.12)),
    "blur":   dict(title="Gaussian blur", unit="sigma in pixels of a 512-pixel image",
                   params=(1.5, 3.0, 6.0)),
    "motion": dict(title="Motion ghosting", unit="(translation in pixels of a 512-pixel image, fraction of the k-space lines)",
                   params=((2.0, 0.25), (4.0, 0.40), (8.0, 0.50))),
    "gamma":  dict(title="Intensity remapping", unit="gamma of x -> x ** gamma",
                   params=(1.5, 2.2, 3.2)),
    "bias":   dict(title="Bias field", unit="standard deviation of the log gain",
                   params=(0.25, 0.5, 0.9)),
    "lowres": dict(title="Low resolution", unit="side in pixels of the reduced image (the networks read 224)",
                   params=(112, 64, 40)),
    "jpeg":   dict(title="JPEG compression", unit="JPEG quality",
                   params=(25, 10, 4)),
}

CONDITIONS = [f"{f}_{lv}" for f in FAMILIES for lv in LEVELS]


def parse_condition(name):
    """'noise_2' -> ('noise', 2); 'identity' -> ('identity', 0)."""
    if name == "identity":
        return "identity", 0
    fam, _, lv = name.rpartition("_")
    if fam not in SPEC or not lv.isdigit() or int(lv) not in LEVELS:
        raise ValueError(f"unknown condition {name!r}; known: identity, " + ", ".join(CONDITIONS))
    return fam, int(lv)


def describe(name):
    fam, lv = parse_condition(name)
    if fam == "identity":
        return "identity (pixels unchanged, PNG)"
    s = SPEC[fam]
    return f"{s['title']}, level {lv}: {s['params'][lv - 1]} ({s['unit']})"


# -- the seven degradations -------------------------------------------------------------------------

def noise(x, rng, sigma):
    n1 = rng.normal(0.0, sigma, x.shape)
    n2 = rng.normal(0.0, sigma, x.shape)
    return np.clip(np.sqrt((x + n1) ** 2 + n2 ** 2), 0.0, 1.0)


def blur(x, rng, sigma):
    s = sigma * min(x.shape) / 512.0
    return np.clip(ndimage.gaussian_filter(x, s, mode="nearest"), 0.0, 1.0)


def motion(x, rng, shift, frac):
    """One rigid translation during the acquisition of a block of consecutive k-space lines (the phase-encoding lines).
    The phase of those lines is multiplied by the ramp of a translation of `shift` pixels in a random direction; the
    magnitude of the inverse transform is the image with ghosts."""
    H, W = x.shape
    m = shift * min(H, W) / 512.0
    axis = int(rng.integers(0, 2))
    n = x.shape[axis]
    k = max(1, int(round(frac * n)))
    start = int(rng.integers(0, n - k + 1))
    ang = float(rng.uniform(0.0, 2.0 * np.pi))
    dy, dx = m * np.cos(ang), m * np.sin(ang)
    F = np.fft.fftshift(np.fft.fft2(x.astype(np.float64)))
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    ramp = np.exp(-2j * np.pi * (fy * dy + fx * dx))
    sel = np.zeros((H, W), bool)
    if axis == 0:
        sel[start:start + k, :] = True
    else:
        sel[:, start:start + k] = True
    F = np.where(sel, F * ramp, F)
    return np.clip(np.abs(np.fft.ifft2(np.fft.ifftshift(F))), 0.0, 1.0)


def gamma(x, rng, g):
    return np.power(np.clip(x, 0.0, 1.0), g)


def bias(x, rng, amp):
    """exp(field) with a smooth random field (4 x 4 control values, bicubic), standard deviation `amp` in the log; the
    level of the 99.5th percentile is restored so that the change is the spatial inhomogeneity, not a global dimming."""
    H, W = x.shape
    g = rng.normal(size=(4, 4)).astype(np.float32)
    f = np.asarray(Image.fromarray(g).resize((W, H), BICUBIC), np.float64)
    f = (f - f.mean()) / (f.std() + 1e-8) * amp
    out = x * np.exp(f)
    p_in, p_out = np.percentile(x, 99.5), np.percentile(out, 99.5)
    if p_out > 1e-6 and p_in > 1e-6:
        out = out * (p_in / p_out)
    return np.clip(out, 0.0, 1.0)


def lowres(x, rng, side):
    H, W = x.shape
    im = Image.fromarray(np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8))
    small = im.resize((int(side), int(side)), BICUBIC)
    return np.asarray(small.resize((W, H), BICUBIC), np.float64) / 255.0


def jpeg(x, rng, quality):
    im = Image.fromarray(np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), np.float64) / 255.0


_FUNCS = {"noise": noise, "blur": blur, "motion": motion, "gamma": gamma, "bias": bias, "lowres": lowres, "jpeg": jpeg}


def seed_for(family, level, key):
    """Seed of the random generator of one image under one condition (independent of the fold and of the run order)."""
    return zlib.crc32(f"{family}|{level}|{key}".encode("utf-8")) & 0xFFFFFFFF


def corrupt_channel(x, family, level, key):
    """x: float array (H, W) in [0, 1]. Returns the degraded image, float in [0, 1]."""
    rng = np.random.default_rng(seed_for(family, level, key))
    p = SPEC[family]["params"][level - 1]
    args = p if isinstance(p, tuple) else (p,)
    return _FUNCS[family](np.asarray(x, np.float64), rng, *args)


def corrupt_array(a, family, level, key):
    """a: uint8 array (H, W) or (H, W, 3). Returns a uint8 array of the same shape. The channels get the same random
    numbers, so an RGB image whose three channels are equal stays grey."""
    if family == "identity":
        return a.copy()
    if a.ndim == 2:
        out = corrupt_channel(a / 255.0, family, level, key)
    else:
        out = np.stack([corrupt_channel(a[..., c] / 255.0, family, level, key) for c in range(a.shape[2])], axis=-1)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def corrupt_file(src, dst, family, level, key):
    """Read an image file, degrade it and write a lossless PNG in the same mode (L or RGB).
    The file is written under a temporary name and renamed at the end, so a stopped run never leaves a truncated PNG."""
    with Image.open(src) as im:
        if im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
        a = np.asarray(im)
    part = dst + ".part"
    Image.fromarray(corrupt_array(a, family, level, key)).save(part, format="PNG", compress_level=1)
    os.replace(part, dst)
