"""Finite-aperture fit for a 55-degree cap on a 64x64 aperture.

Import with EPIC/src/python on sys.path. No backend or sky inputs required.
Only the half-cell residual uses antenna coordinates. Height samples in the
window solve are fixed in wavelengths independently of the observation.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import lsq_linear

from bounded_window import R, _features, design_window
from field_kernel import Aperture, _basis, exact_field

RADIUS = np.sin(np.deg2rad(55))
STEP = np.sqrt(0.125) / RADIUS


@lru_cache(maxsize=3)
def _common(width):
    if width not in (5, 7, 9):
        raise ValueError("choose a 5, 7, or 9 cell stencil")
    u = np.arange(-(width // 2), width // 2 + 1)
    offsets = np.stack(np.meshgrid(u, -u), axis=-1).reshape(-1, 2)
    side = np.any(offsets != 0, axis=1)
    cap = design_window(np.zeros((1, 3)), "kb_ls").inverse(np.array([[R, 0.0]]))[0] ** 2
    lm = _basis(0.5, 45, 7.0)[0] * RADIUS / R
    stencil = np.exp(2j * np.pi * STEP * lm @ offsets[side].T) - 1
    sub = STEP * np.arange(-2, 3) / 5
    delta = np.stack(np.meshgrid(sub, sub, [-0.075, 0.0, 0.075]), axis=-1).reshape(
        -1, 3
    )
    target = exact_field(delta, lm)
    phi = _features(lm * R / RADIUS, False)
    weight = np.exp(7 * STEP**2 * np.sum(lm * lm, 1))[:, None]
    q, _ = np.linalg.qr(stencil * weight, mode="reduced")

    # Eliminate complex side taps in the orthogonal complement.
    def residual(k):
        y = weight * (target * phi[:, k, None] - float(k == 0))
        return (y - q @ (q.conj().T @ y)).ravel()

    a = np.stack([residual(k) for k in range(phi.shape[1])], axis=1)
    z = np.linalg.qr(np.r_[a.real, a.imag], mode="r")
    fit = lsq_linear(z[:, 1:], -z[:, 0], bounds=(cap**-0.5, 1.0), method="bvls")
    if not fit.success:
        raise ArithmeticError(fit.message)
    coeff = np.r_[1.0, fit.x]
    inv = 1 / (phi @ coeff)[:, None]
    pinv = np.linalg.pinv(stencil * inv, rcond=1e-12)
    return lm, inv, pinv, offsets, side, coeff


@dataclass
class WideAperture(Aperture):
    width: int

    @property
    def offsets(self):
        return _common(self.width)[3]

    def cells(self):
        xy = self.origins[:, None] + self.offsets
        return xy[..., 1] * self.size + xy[..., 0]

    def inverse(self, lm):
        lm = np.asarray(lm, dtype=float)
        if (
            lm.ndim != 2
            or lm.shape[1] != 2
            or not np.all(np.sum(lm**2, axis=1) <= RADIUS**2 + 1e-12)
        ):
            raise ValueError("need physical directions inside 55 degree cap")
        return 1 / (_features(lm * R / RADIUS, False) @ _common(self.width)[5])

    def response(self, lm):
        phase = 2j * np.pi * self.spacing * lm
        return (
            self.inverse(lm)[:, None]
            * np.exp(phase @ (self.origins - 32).T)
            * (np.exp(phase @ self.offsets.T) @ self.weights.T)
        )

    def self_terms(self):
        """Order (east,north) lags in row-major order with north outermost."""
        lim = self.width - 1
        axis = np.arange(-lim, lim + 1)
        lags = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
        out = np.zeros((len(lags), len(self.weights)), complex)
        dx, dy = (self.offsets[:, None] - self.offsets).reshape(-1, 2).T
        product = self.weights[:, :, None] * self.weights[:, None, :].conj()
        np.add.at(
            out,
            len(axis) * (dy + lim) + dx + lim,
            product.reshape(len(self.weights), -1).T,
        )
        return lags, out


def fit_wide(xyz, width=9):
    """Use physical station coordinates in wavelengths, centered on the array."""
    xyz = np.array(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("finite [antennas,3] coordinates required")
    lm, inv, pinv, offsets, side, _ = _common(width)
    origin = np.floor(xyz[:, :2] / STEP + 32).astype(int)
    if np.any(origin < width // 2) or np.any(origin >= 64 - width // 2):
        raise ValueError("aperture exceeds 64x64")
    xyz[:, :2] -= (origin - 32 + 0.5) * STEP
    a = np.empty((len(xyz), len(offsets)), complex)
    a[:, side] = (pinv @ (exact_field(xyz, lm) - inv)).T
    a[:, ~side] = 1 - a[:, side].sum(1, keepdims=True)
    return WideAperture(64, STEP, 55.0, 0.0, origin, a, width)
