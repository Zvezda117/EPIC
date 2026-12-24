"""Vary aperture support only or refit shared window using true heights.

Directions, antenna masks, covariances, dense FP64 goals and moment order stay fixed.
"""

from ablation import (
    CAP,
    R,
    SIG,
    axis,
    coherent,
    direction,
    directions,
    exact_field,
    highpass,
    iterate,
    low,
    moments,
    power,
    save,
    transferred,
)
import numpy as np
from field_kernel import _basis
from bounded_window import _features, R as REF_R
from scipy.optimize import lsq_linear
from functools import lru_cache


def phase(points, mode):
    r = np.sum(points * points, axis=1)
    if mode in ("true", "legacy") or (isinstance(mode, int) and mode >= 55):
        return direction(points)
    if mode == "quartic":
        return -r * (0.5 + 0.2 * r)
    if mode == "taylor":
        return -r * (0.5 + 0.125 * r)
    return -r * float(mode)


def steer(xyz, lm, mode):
    if mode in ("true", "legacy") or (isinstance(mode, int) and mode >= 55):
        return exact_field(xyz, lm)
    return np.exp(2j * np.pi * np.column_stack((lm, phase(lm, mode))) @ xyz.T)


def grid(sz):
    u = np.arange(-(sz // 2), sz // 2 + 1)
    return np.stack(np.meshgrid(u, -u), -1).reshape(-1, 2)


@lru_cache(maxsize=16)
def basis(sz, step, mode):
    off = grid(sz)
    extended = isinstance(mode, int) and mode >= 55
    radius = np.sin(np.deg2rad(mode)) if extended else R
    lm = _basis(0.5, 45, 7.0)[0] * radius / REF_R
    M = len(off) // 2
    side = np.arange(len(off)) != M
    A = np.exp(2j * np.pi * step * lm @ off[side].T) - 1
    if mode == "legacy":
        w = transferred(np.zeros((1, 3)), 55, budget=CAP).window
    else:
        d = step * np.arange(-2, 3) / 5
        x = np.stack(np.meshgrid(d, d, [-0.075, 0, 0.075]), axis=-1).reshape(-1, 3)
        target = steer(x, lm, mode)
        phi = _features(lm * REF_R / radius, False)
        inv = np.exp(7 * step**2 * np.sum(lm * lm, 1))[:, None]
        q, _ = np.linalg.qr(A * inv, mode="reduced")

        def residual(k):
            y = inv * (target * phi[:, k, None] - float(k == 0))
            return (y - q @ (q.conj().T @ y)).ravel()

        arr = np.stack([residual(k) for k in range(phi.shape[1])], axis=1)
        z = np.linalg.qr(np.r_[arr.real, arr.imag], mode="r")
        opts = {}
        if extended:
            z = z / np.linalg.norm(z)
            opts = dict(max_iter=200, tol=1e-12)
        c = lsq_linear(
            z[:, 1:], -z[:, 0], bounds=(CAP**-0.5, 1.0), method="bvls", **opts
        )
        assert c.success
        coeff = np.r_[1.0, c.x]

        def w(lm):
            return _features(lm * REF_R / radius, False) @ coeff

    inv = 1 / w(lm)[:, None]
    pinv = np.linalg.pinv(A * inv, rcond=1e-12)
    return lm, inv, pinv, off, side, w


def fit(x, step, sz, mode="legacy"):
    lm, inv, pinv, off, side, w = basis(sz, step, mode)
    o = np.floor(x[:, :2] / step + 32).astype(int)
    g = o[:, None, :] + off[None]
    assert g.min() >= 0 and g.max() < 64
    delta = x.copy()
    delta[:, :2] -= (o - 32 + 0.5) * step
    a = np.empty((len(x), len(off)), complex)
    a[:, side] = (pinv @ (steer(delta, lm, mode) - inv)).T
    a[:, ~side] = 1 - a[:, side].sum(1, keepdims=True)
    return g, a, w


def get_maps(x, step, sz, mode, lm):
    g, a, w = fit(x, step, sz, mode)
    off = grid(sz)
    p = 2j * np.pi * step * lm
    b = (
        (np.exp(p @ off.T) @ a.T)
        * np.exp(p @ (g[:, len(off) // 2, :] - 32).T)
        / w(lm)[:, None]
    )
    arr = np.zeros((len(x), 128, 128), complex)
    arr[np.arange(len(x))[:, None], g[:, :, 1], g[:, :, 0]] = a
    f = np.fft.ifft2(arr, norm="forward").reshape(len(x), -1).T
    return b, f, g


def support(g):
    from scipy.signal import fftconvolve

    a = np.zeros((64, 64))
    a[g[:, :, 1], g[:, :, 0]] = 1
    diff = fftconvolve(a, a[::-1, ::-1]) > 0.5
    return int(diff.sum())


def calc(name, x, good, r, choices, *, split=False):
    for a in r:
        np.fill_diagonal(a, 0)
    z = x[:, 2]
    ap = transferred(x, 55, budget=CAP)
    step = ap.spacing
    lm, idx = directions(256, step, 55)
    d = direction(lm)
    edge = np.sum(lm * lm, 1) > np.sin(np.deg2rad(45)) ** 2
    q = axis(step)
    outside = (np.sum(q * q, 1) > R * R + 1e-12).reshape(128, 128)
    e = exact_field(x, lm)
    spectra = []
    for s in SIG:
        w = highpass(x, s)
        n = good.sum(0)
        weights = n * (n - 1) / (good * (w @ good)).sum(0) / 2
        c = np.tensordot(weights, r, axes=1)
        target = power(e, c * w)
        spectra.append((s, w, weights, c, target))
    del e
    rows = []
    for sz, mode in choices:
        u, f, g = get_maps(x, step, sz, mode, lm)
        gain = (abs(u) ** 2).mean(1)
        supp = support(g)
        m0 = moments(f, r, z) / (abs(f) ** 2).mean(1).reshape(128, 128).clip(min=1e-6)
        D = phase(q, mode).reshape(128, 128)
        shifts = [("", 0.0, 0.0)]
        if split:
            residual = d - phase(lm, mode)
            dz = np.subtract.outer(z, z)
        else:
            qshift = coherent(f, x, q).reshape(128, 128)
            shifts.extend(
                [
                    ("both_", coherent(u, x, lm), qshift),
                    ("outer_", 0.0, qshift * outside),
                ]
            )
        del f

        def readout(c):
            if not split:
                return power(u, c)
            return (
                power(u, c)
                + residual * power(u, c * (2j * np.pi * dz))
                - 2 * np.pi**2 * residual**2 * power(u, c * dz**2)
            )

        raw = np.array([readout(c) for c in r])
        for s, w, weights, c, target in spectra:
            matched = readout(c * w)
            norm = np.linalg.norm(target)

            def write(key, y):
                rows.append(
                    dict(
                        name=name,
                        sigma=s,
                        size=sz,
                        window=mode,
                        mode=key,
                        exact=np.linalg.norm(y - target) / norm,
                        kernel=np.linalg.norm(y - matched) / np.linalg.norm(matched),
                        edge=np.linalg.norm((y - target)[edge])
                        / np.linalg.norm(target[edge]),
                        inner=np.linalg.norm((y - target)[~edge])
                        / np.linalg.norm(target[~edge]),
                        support=supp,
                    )
                )

            write("matched", matched)
            m = np.einsum("i,jikl->jkl", weights, m0)
            top = weights @ raw
            for k, dp, dq in shifts:
                base = top - gain * low(m, step, idx, s, d + dp, D + dq)
                for key, y in zip(["first", "vertical", "second"], base):
                    write(k + key, y)
        print(
            name,
            sz,
            mode,
            supp,
            " ".join(
                f"{k}: "
                + "/".join(
                    f"{a['exact']*1e4:.3f}"
                    for a in rows
                    if (a["size"], a["window"], a["mode"]) == (sz, mode, k)
                )
                for k in (
                    ["matched", "first", "vertical", "second"]
                    if split
                    else ["matched", "first", "second", "both_second", "outer_second"]
                )
            ),
            flush=True,
        )
        del u
    return rows


def run(table, choices, *, split=False):
    rows = []
    for xyz in iterate(["first", "eda23"]):
        rows.extend(calc(*xyz, choices=choices, split=split))
        save(table, rows)


if __name__ == "__main__":
    run("support.csv", [(k, w) for k in (5, 7, 9) for w in ("legacy", "true")])
