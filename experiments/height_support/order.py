"""Measure Taylor truncation separately by converging an FP64 reference in height order.

The high-order series is only a diagnostic. It retains the same 128^2 integration,
the same FFT Nyquist mask and the same 256^2 output sampling as the tested reader.
"""

import numpy as np
from ablation import (
    CAP,
    PI2,
    SIG,
    axis,
    direction,
    directions,
    exact_field,
    highpass,
    iterate,
    power,
    ref,
    save,
    transferred,
)
from support_window import fit_wide
from math import comb, factorial


def powers(f, r, z, order):
    # Normalize Δz to avoid an ill-scaled expansion. The interval is [-1, 1].
    h = np.subtract.outer(z, z) / np.ptp(z)
    v = np.stack((np.ones_like(h), 1j * h))
    values = []
    for n in range(order + 1):
        if n >= 2 and n % 2 == 0:
            v *= h * h
        values.append([power(f, c * v[n % 2]).reshape(128, 128) for c in r])
    return np.array(values)


def smooth_all(m, step, sigma, D, d, idx, zmax):
    """For each total degree, apply all monomials in d(p) - D(q) and 1/sigma."""
    pieces = []
    for n, u in enumerate(m):
        coeff = np.zeros((n + 1, 128, 128))
        for j in range(n // 2 + 1):
            k = n - 2 * j
            fac = (
                (-1 / (2 * sigma**2)) ** j
                / factorial(j)
                * (-1) ** (k // 2)
                * PI2**k
                / factorial(k)
                * zmax**n
            )
            for i in range(k + 1):
                coeff[i] += fac * comb(k, i) * (-D) ** (k - i)
        b = ref.smooth(u * coeff, step, 256, idx, sigma)
        pieces.append((b * d[:, None] ** np.arange(n + 1)).sum(1))
    return np.cumsum(pieces, axis=0)


def study(name, x, good, r):
    for a in r:
        np.fill_diagonal(a, 0)
    z = x[:, 2]
    zmax = np.ptp(z)
    ap = transferred(x, 55, budget=CAP)
    step = ap.spacing
    lm, idx = directions(256, step, 55)
    q = axis(step)
    D = direction(q).reshape(128, 128)
    d = direction(lm)
    e = exact_field(x, lm)
    rows = []
    ideal = np.exp(2j * np.pi * np.column_stack((q, D.ravel())) @ x.T)
    for mode, plan in [("ideal", None), ("fit5", ap), ("fit9", fit_wide(x))]:
        f = ideal if plan is None else ref.periodic(plan)
        u = e if plan is None else plan.response(lm)
        gain = (abs(u) ** 2).mean(1)
        m = powers(f, r, z, 12) / (abs(f) ** 2).mean(1).clip(min=1e-6).reshape(128, 128)
        for s in SIG:
            w = highpass(x, s)
            n = good.sum(0)
            t = n * (n - 1) / (good * (w @ good)).sum(0) / 2
            c = np.einsum("i,ijk->jk", t, r)
            target = power(e, c * w)
            top = power(u, c)
            v = np.einsum("i,jikl->jkl", t, m)
            series = top - gain * smooth_all(v, step, s, D, d, idx, zmax)
            norm = np.linalg.norm(target)
            residual2 = series[2] - target
            trunc = series[2] - series[-1]
            conv = np.linalg.norm(series[-1] - series[-3]) / norm
            assert conv < 1e-7
            rows.append(
                dict(
                    name=name,
                    sigma=s,
                    mode=mode,
                    l2_2=np.linalg.norm(residual2) / norm,
                    l2_12=np.linalg.norm(series[-1] - target) / norm,
                    change=np.linalg.norm(trunc) / norm,
                    signed=(residual2 @ trunc) / (residual2 @ residual2),
                    conv=conv,
                )
            )
            print(
                name,
                mode,
                s,
                *(f"{rows[-1][k]*1e4:.5f}" for k in ["l2_2", "l2_12", "change"]),
                flush=True,
            )
        del f, u
    return rows


if __name__ == "__main__":
    rows = []
    for xyz in iterate(["first", "eda23", "tail12"]):
        rows.extend(study(*xyz))
        save("order.csv", rows)
