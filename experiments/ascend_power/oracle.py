"""CPU complex128 covariance oracle, independent of the device moment and readout code."""

from concurrent.futures import ProcessPoolExecutor

# ruff: noqa: E402
from pathlib import Path
import sys
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "sky_validation"),
    str(HERE.parent / "power_domain"),
    str(HERE.parent / "power_domain/eda23"),
]
from sky import exact_field, directions
from wide import transferred, CAP
from physical_weights import highpass
from eda23 import after_sun


def covariance(v):
    x, y = v.astype(complex).transpose(2, 0, 1)
    return np.array([a.T @ b.conj() / len(v) for a, b in ((x, x), (y, y), (x, y))])


def project(f, r):
    cols = [np.sum((f @ c) * f.conj(), axis=1) for c in r]
    if len(cols) == 3:
        return np.array([cols[0].real, cols[1].real, cols[2].real, cols[2].imag])
    return np.array(cols).real


def periodic(ap):
    base = np.zeros((len(ap.weights), 128, 128), complex)
    y, x = np.divmod(ap.cells(), 64)
    base[np.arange(len(x))[:, None], y, x] = ap.weights
    return np.fft.ifft2(base, norm="forward").reshape(len(x), -1).T.copy()


def oracle_moments(f, r, z):
    dz = z[:, None] - z
    cov = r.copy()
    for a in cov:
        np.fill_diagonal(a, 0)
    terms = [project(f, cov * w) for w in (1, 2j * np.pi * dz, dz**2)]
    return np.array(terms).reshape(3, -1, 128, 128)


def smooth(u, spacing, size, idx, sigma=None):
    k = np.fft.fftfreq(128) * 128 * spacing
    spec = np.fft.fft2(u, norm="forward")
    spec[..., 64, :] = 0
    spec[..., :, 64] = 0
    if sigma is not None:
        spec *= np.exp(-0.5 * (k[:, None] ** 2 + k**2) / sigma**2)
    pad = (size - 128) // 2
    big = np.pad(np.fft.fftshift(spec, axes=(-2, -1)), ((0, 0), (pad, pad), (pad, pad)))
    im = np.fft.ifft2(np.fft.ifftshift(big, axes=(-2, -1)), norm="forward").real
    return np.fft.fftshift(im, axes=(-2, -1)).reshape(len(u), -1)[:, idx].T


def spectral(ap, lm, idx, moments, f, matched, size, sigma):
    g = (abs(f) ** 2).mean(1).reshape(128, 128).clip(min=1e-6)
    c2 = ap.inverse(lm)[:, None] ** 2
    gc2 = (abs(matched) ** 2).mean(1)[:, None]
    axis = np.fft.fftfreq(128) / ap.spacing
    D = np.sqrt((1 - axis[:, None] ** 2 - axis**2).clip(min=0)) - 1
    d = np.sqrt(1 - (lm**2).sum(1))[:, None] - 1
    u, h, j = moments / g

    def b(a):
        return smooth(a, ap.spacing, size, idx, sigma)

    uniform = c2 * smooth(moments[0], ap.spacing, size, idx)
    plain = uniform - c2 * b(moments[0])
    window = uniform - gc2 * b(u)
    first = window + gc2 * (b(D * h) - d * b(h))
    smooth_j = b(j)
    vertical = gc2 * smooth_j / (2 * sigma**2)
    phase = 2 * np.pi**2 * gc2 * (d**2 * smooth_j - 2 * d * b(D * j) + b(D**2 * j))
    return dict(
        plain=plain,
        window=window,
        first=first,
        vertical=first + vertical,
        phase=first + phase,
        second=first + vertical + phase,
    )


def reference(args):
    root, name = args
    with np.load(root / "kit/data" / (name + ".npz")) as a:
        x, v, model = a["xyz"], a["v"], a["model"]
    ap = transferred(x, 55, budget=CAP)
    lm, idx = directions(256, ap.spacing, 55)
    f = periodic(ap)
    matched = ap.response(lm)
    exact = exact_field(x, lm)
    values = {}
    if name == "eda23":
        with np.load(root / "eda23.npz") as data:
            r = after_sun(data)[0]["cov"]
            values["valid"] = data["valid"].T
    else:
        cov = covariance(v)
        if name in ("first", "tail12"):
            values["all4"] = oracle_moments(f, cov, x[:, 2])
        r = cov[:2] - np.array([np.outer(b, b.conj()) for b in model.T])
        values["valid"] = np.any(v != 0, axis=0)
    for a in r:
        np.fill_diagonal(a, 0)
    moments = oracle_moments(f, r, x[:, 2])
    values.update(
        moments=moments, uniform=project(exact, r).T, matched=project(matched, r).T
    )
    h = values["valid"]
    pairs = h.sum(0) * (h.sum(0) - 1)
    for s in (2.5, 5):
        w = highpass(x, s)
        m = spectral(ap, lm, idx, moments, f, matched, 256, s)
        m.update(
            exact=project(exact, r * w).T,
            goal=project(matched, r * w).T,
            gain=pairs / (h * (w @ h)).sum(0),
        )
        values.update({f"{key}_{s}": a for key, a in m.items()})
    np.savez(root / "oracle" / (name + ".npz"), **values)
    return name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    (a.root / "oracle").mkdir(exist_ok=True)
    names = json.loads((a.root / "kit/data/inputs.json").read_text())
    with ProcessPoolExecutor(a.workers) as pool:
        for n in pool.map(reference, [(a.root, n) for n in names]):
            print(n, flush=True)
