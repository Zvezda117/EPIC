"""Finite-field voltage gridding on EPIC's existing 5 by 5 cell addresses."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


C = 299792458.0
DX, DY = np.meshgrid(np.arange(-2, 3), np.arange(2, -3, -1))
OFFSETS = np.stack((DX.ravel(), DY.ravel()), axis=1)
SIDE = np.arange(25) != 12


def directions(size, spacing, radius_deg):
    """FFT pixels in shifted (north row, east column) order and their flat indices."""
    if not isinstance(size, (int, np.integer)) or size < 6 or size % 2:
        raise ValueError("need an even grid of at least six cells")
    if not np.isfinite(spacing) or spacing <= 0 or not 0 < radius_deg < 90:
        raise ValueError("invalid spacing or radius")
    radius = np.sin(np.deg2rad(radius_deg))
    if spacing * radius >= 0.5:
        raise ValueError("field exceeds unaliased FFT region")
    axis = np.arange(-size // 2, size // 2) / (size * spacing)
    lm = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    idx = np.flatnonzero(np.sum(lm**2, axis=1) <= radius**2)
    return lm[idx], idx


def exact_field(xyz, lm):
    """Positive steering. xyz is in wavelengths and lm are direction cosines."""
    r2 = np.sum(lm**2, axis=1)
    if np.any(r2 > 1):
        raise ValueError("outside unit disk")
    return np.exp(2j * np.pi * (np.column_stack((lm, np.sqrt(1 - r2) - 1)) @ xyz.T))


@lru_cache(maxsize=16)
def _basis(spacing, radius_deg, taper):
    # Fit between FFT samples. Scale the design disk with the requested field.
    radius = np.sin(np.deg2rad(radius_deg))
    u = (np.arange(-23, 23) + 0.5) * (radius / (16 * np.sqrt(2)))
    lm = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    lm = lm[(lm * lm).sum(1) <= radius * radius]
    inv = np.exp(taper * spacing**2 * (lm * lm).sum(1))[:, None]
    # Eliminate the centre coefficient analytically. This enforces unit
    # complex gain, even for non-zero heights, without a penalty parameter.
    basis = inv * (np.exp(2j * np.pi * spacing * (lm @ OFFSETS[SIDE].T)) - 1)
    return lm, inv, np.linalg.pinv(basis, rcond=1e-12)


@dataclass
class Aperture:
    size: int
    spacing: float
    radius_deg: float
    taper: float
    origins: np.ndarray
    weights: np.ndarray

    def cells(self):
        xy = self.origins[:, None] + OFFSETS
        return xy[..., 1] * self.size + xy[..., 0]

    def inverse(self, lm):
        r2 = (lm * lm).sum(1)
        if np.any(r2 > np.sin(np.deg2rad(self.radius_deg)) ** 2 + 1e-13):
            raise ValueError("outside fitted field")
        return np.exp(self.taper * self.spacing**2 * r2)

    def response(self, lm):
        """Compensated field with common origin phase removed."""
        base = self.origins - self.size // 2
        k = 2j * np.pi * self.spacing * lm
        return (
            self.inverse(lm)[:, None]
            * np.exp(k @ base.T)
            * (np.exp(k @ OFFSETS.T) @ self.weights.T)
        )


def design(xyz, size=64, spacing=0.5, radius_deg=45.0, *, use_w=True, taper=7.0):
    """Fit a kernel per stand, sharing one pseudoinverse across all stations.

    Input is [stand, 3] in wavelengths in the phase-centre frame. Callers
    choose a common phase origin. The half-cell shift is common to all stands
    and cancels in every product. The current design uses no time samples.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected finite positions [N,3]")
    directions(size, spacing, radius_deg)
    if not 0 <= taper <= 7:
        raise ValueError("expected taper between zero and seven")
    pos = xyz[:, :2] / spacing + size // 2
    if (pos < 2).any() or (pos >= size - 2).any():
        raise ValueError("5x5 footprint falls outside aperture")
    origins = np.floor(pos).astype(int)
    d = np.column_stack(
        ((pos - origins - 0.5) * spacing, xyz[:, 2] if use_w else np.zeros(len(pos)))
    )
    lm, inv, pinv = _basis(spacing, radius_deg, taper)
    weights = np.empty((len(pos), 25), complex)
    weights[:, SIDE] = (pinv @ (exact_field(d, lm) - inv)).T
    weights[:, 12] = 1 - weights[:, SIDE].sum(axis=1)
    return Aperture(size, spacing, radius_deg, taper, origins, weights)
