"""Undo the mean power taper of a separable voltage interpolation kernel."""

import numpy as np


def power_correction(l, m, spacing, aperture):
    """Average the phase-referenced single-axis field over a uniform subcell.

    This is an ensemble approximation, independent of station layout and sky.
    Restrict use to the native FFT range. No antenna beam is divided out.
    """
    if aperture not in ("bilinear", "cubic"):
        raise ValueError("expected bilinear or cubic voltage interpolation")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("expected positive finite grid spacing")

    def average(axis):
        axis = np.asarray(axis, float)
        x, index = np.unique(axis.ravel() * spacing, return_inverse=True)
        if not np.all(np.abs(x) <= 0.5):
            raise ValueError("outside native FFT range")
        # Fourier transform of the linear hat is sinc^2. The four-point
        # Lagrange kernel adds a factor depending on the spatial frequency.
        if aperture == "bilinear":
            values = np.sinc(x) ** 2
        else:
            # Integrate over the fractional grid position with fixed quadrature.
            nodes, weights = np.polynomial.legendre.leggauss(16)
            f = (nodes + 1) / 2
            offsets = np.arange(-1, 3)
            kernel = np.array(
                [
                    np.prod([(f - j) / (k - j) for j in offsets if j != k], axis=0)
                    for k in offsets
                ]
            )
            phase = 2 * np.pi * x[:, None, None] * (offsets[:, None] - f)
            values = (np.cos(phase) * kernel).sum(1) @ (weights / 2)
        return values[index].reshape(axis.shape)

    return (average(l) * average(m)) ** -2
