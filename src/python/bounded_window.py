"""Common voltage windows on the finite 45-degree disk, with a power budget.

The fit uses no observed voltage, visibility, feed mask or sky brightness.
The aperture subclass can go directly into the existing FieldImager.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np
from scipy.optimize import brentq, lsq_linear

from field_kernel import Aperture, OFFSETS, SIDE, _basis, exact_field

SPACING = 0.5
RADIUS = 45.0
R = np.sin(np.deg2rad(RADIUS))
DEGREE = 5
# Beatty et al. (2005), width 5, oversampling alpha = 1/(2*s*R).
BETA = np.pi * np.sqrt((5 * (1 - SPACING * R)) ** 2 - 0.8)


def _features(lm, radial):
    """Nonnegative partition of unity on u+v<=1, tied under u <-> v."""
    u, v = (lm / R).T ** 2
    t = np.clip(u + v, 0, 1)
    d = DEGREE
    cols = []
    for k in range(d + 1):
        factor = comb(d, k) * (1 - t) ** (d - k)
        if radial:
            cols.append(factor * t**k)
        else:
            for j in range(k // 2 + 1):
                val = u**j * v ** (k - j)
                if j != k - j:
                    val = val + v**j * u ** (k - j)
                cols.append(factor * comb(k, j) * val)
    return np.column_stack(cols)


def _kb(lm, beta):
    # Normalized continuous Fourier transform of the separable kernel.
    q = np.sqrt(beta**2 - (5 * np.pi * SPACING * lm) ** 2)
    return np.prod((np.sinh(q) / q) / (np.sinh(beta) / beta), axis=1)


# Find the shape giving a power correction of six at the axis intercept.
BETA6 = brentq(lambda b: _kb(np.array([[R, 0.0]]), b)[0] ** -2 - 6.0, BETA, 40.0)


def _stencil(lm):
    return np.exp(2j * np.pi * SPACING * (lm @ OFFSETS[SIDE].T)) - 1


@lru_cache(maxsize=32)
def window_coefficients(radial=False, budget=6.0, edge=False):
    """Eliminate per-antenna complex weights, then solve a small real box LS."""
    if not np.isfinite(budget) or budget <= 1:
        raise ValueError("power budget must exceed one")
    lm, inv, _ = _basis(SPACING, RADIUS, 7.0)
    if edge:
        phi = np.arange(360) * (2 * np.pi / 360)
        ring = R * np.column_stack((np.cos(phi), np.sin(phi)))
        lm = np.vstack((lm, ring))
        inv = np.exp(7 * SPACING**2 * np.sum(lm**2, axis=1))[:, None]
    delta = SPACING * np.arange(-2, 3) / 5
    d = np.stack(np.meshgrid(delta, delta, [-0.075, 0.0, 0.075]), axis=-1).reshape(
        -1, 3
    )
    target = exact_field(d, lm)
    basis = _features(lm, radial)
    q, _ = np.linalg.qr(inv * _stencil(lm), mode="reduced")

    # b0 = 1 - sum(b_side), hence the affine constant "-1".
    # Center control value c0=1, all remaining c_j real and bounded.
    def residual(k):
        y = inv * (target * basis[:, k, None] - float(k == 0))
        return (y - q @ (q.conj().T @ y)).ravel()

    z = np.stack([residual(k) for k in range(basis.shape[1])], axis=1)
    system = np.concatenate((z.real, z.imag))
    # Orthogonal compression preserves the objective, without squaring conditioning.
    reduced = np.linalg.qr(system, mode="r")
    fit = lsq_linear(
        reduced[:, 1:], -reduced[:, 0], bounds=(budget**-0.5, 1.0), method="bvls"
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return (1.0, *fit.x.tolist())


@dataclass(frozen=True)
class Window:
    kind: str
    coeff: tuple

    def __call__(self, lm):
        lm = np.asarray(lm, dtype=float)
        if lm.ndim != 2 or lm.shape[1] != 2:
            raise ValueError("expected an (n, 2) direction array")
        if not np.isfinite(lm).all() or np.any(np.sum(lm**2, axis=1) > R**2 + 1e-13):
            raise ValueError("outside fitted field")
        if self.kind.startswith("kb"):
            return _kb(lm, BETA6 if self.kind.startswith("kb6") else BETA)
        return _features(lm, self.kind == "radial") @ self.coeff


@dataclass
class WindowAperture(Aperture):
    window: Window

    def inverse(self, lm):
        return 1 / self.window(lm)


@lru_cache(maxsize=32)
def _refit(window, edge):
    lm = _basis(SPACING, RADIUS, 7.0)[0]
    if edge:
        phi = np.arange(360) * (2 * np.pi / 360)
        lm = np.vstack((lm, R * np.column_stack((np.cos(phi), np.sin(phi)))))
    inv = 1 / window(lm)[:, None]
    return lm, inv, np.linalg.pinv(inv * _stencil(lm), rcond=1e-12)


def design_window(xyz, kind="square", *, budget=6.0, edge=False):
    """Planar KB, height-aware KB-window LS, radial or square-symmetric fit.

    Fixed experiment grid of 64^2 at 0.5 wavelengths. Using the same integer
    origins as field_kernel.design is essential for a fair footprint comparison.
    """
    xyz = np.asarray(xyz, dtype=float)
    if kind not in ("kb", "kb_ls", "kb6", "kb6_ls", "radial", "square"):
        raise ValueError("unknown window family")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("need finite xyz[N,3]")
    pos = xyz[:, :2] / SPACING + 32
    if np.any((pos < 2) | (pos >= 62)):
        raise ValueError("footprint exceeds grid")
    origins = np.floor(pos).astype(int)
    subcell = pos - origins - 0.5
    coeff = (
        ()
        if kind.startswith("kb")
        else window_coefficients(kind == "radial", budget, edge)
    )
    window = Window(kind, coeff)
    if kind in ("kb", "kb6"):
        beta = BETA6 if kind == "kb6" else BETA
        x = (OFFSETS[None] - subcell[:, None]) / 2.5
        weights = np.prod(np.i0(beta * np.sqrt(np.maximum(0, 1 - x * x))), axis=2)
        weights = (weights / weights.sum(1, keepdims=True)).astype(complex)
    else:
        d = np.column_stack((SPACING * subcell, xyz[:, 2]))
        lm, inv, pinv = _refit(window, edge)
        weights = np.empty((len(xyz), 25), complex)
        weights[:, SIDE] = (pinv @ (exact_field(d, lm) - inv)).T
        weights[:, 12] = 1 - weights[:, SIDE].sum(1)
    return WindowAperture(64, SPACING, RADIUS, 0.0, origins, weights, window)


def pair_metrics(z, left, right):
    """Mean point gain, relative operator error and white-noise RMS ratio.

    z = modeled field times conjugate ideal field [direction, antenna].
    Factor ordered, off-diagonal sums in O(antennas) per direction.
    """
    z = np.asarray(z, dtype=complex)
    left, right = np.asarray(left, bool), np.asarray(right, bool)
    if z.ndim != 2 or left.shape != (z.shape[1],) or left.shape != right.shape:
        raise ValueError("need two physical-antenna masks")
    both = left & right
    count = left.sum() * right.sum() - both.sum()
    if count <= 0:
        raise ValueError("no valid cross pairs")

    def average(a):
        return (
            a[:, left].sum(1) * a[:, right].sum(1).conj()
            - np.sum(abs(a[:, both]) ** 2, axis=1)
        ) / count

    gain = average(z)
    power = average(abs(z) ** 2)
    error = np.sqrt(np.maximum(0, power + 1 - 2 * gain.real))
    return gain, error, np.sqrt(np.maximum(0, power))
