"""FP64 control for smoothing a band-limited periodic power image on finer grids."""

import numpy as np


def interpolate(values, side):
    """Unshifted real trigonometric interpolation for lags −63 through +63."""
    raw = np.asarray(values, dtype=float)
    if raw.shape[-2:] != (128, 128) or side not in (128, 256, 512):
        raise ValueError("expected real 128² input and side 128, 256 or 512")
    sp = np.fft.fft2(raw, norm="forward")
    sp[..., 64, :] = 0
    sp[..., :, 64] = 0
    if side > 128:
        out = np.zeros((*raw.shape[:-2], side, side), complex)
        for y in (slice(None, 64), slice(-64, None)):
            for x in (slice(None, 64), slice(-64, None)):
                out[..., y, x] = sp[..., y, x]
        sp = out
    return np.fft.ifft2(sp, norm="forward").real


def mean_taper(weights):
    """Mean power response of the 25 taps, without any central cell phases."""
    offsets = np.arange(-2, 3)
    x, y = np.meshgrid(offsets, offsets[::-1])
    dx = np.subtract.outer(x.ravel(), x.ravel())
    dy = np.subtract.outer(y.ravel(), y.ravel())
    h = np.zeros((128, 128), complex)
    np.add.at(h, (dy, dx), weights.T @ weights.conj() / len(weights))
    return np.fft.ifft2(h, norm="forward").real


class Reader:
    """Read 256² output from an unchanged set of three moments on a 128² grid."""

    def __init__(self, moments, spacing, weights, inv, lm, side, phase_shift=0.0):
        if not np.isfinite(moments).all() or moments.shape != (3, 2, 128, 128):
            raise ValueError("expected finite parallel-hand moments")
        self.side = side
        address = lm * spacing * 256
        if not np.allclose(address, address.round(), atol=1e-11, rtol=0):
            raise ValueError("directions must be on the 256² output lattice")
        x, y = address.round().astype(int).T
        taper = mean_taper(weights)
        t_out = interpolate(taper, 256)[y, x]
        t_in = interpolate(taper, side).clip(min=1e-6)
        factor = inv[:, None] ** 2
        self.gain = factor * t_out[:, None]
        self.uniform = factor * interpolate(moments[0], 256)[:, y, x].T
        stride = max(side // 256, 1)
        self.indices = (stride * y, stride * x)
        axis = np.fft.fftfreq(side) / spacing
        D = np.sqrt((1 - axis[:, None] ** 2 - axis**2).clip(min=0)) - 1 + phase_shift
        self.d = np.sqrt(1 - np.sum(lm**2, 1))[:, None] - 1
        u, h, j = interpolate(moments, side) / t_in
        self.spec = np.fft.fft2(
            np.stack([u, h, h * D, j, j * D, j * D**2]), norm="forward"
        )
        i = side // 2
        self.spec[..., i, :] = 0
        self.spec[..., :, i] = 0
        k = np.fft.fftfreq(side) * side * spacing
        self.k2 = k[:, None] ** 2 + k**2

    def images(self, sigma):
        if not 0 < sigma < np.inf:
            raise ValueError("sigma must be positive and finite")
        spec = self.spec * np.exp(-0.5 * self.k2 / sigma**2)
        if self.side == 128:
            # Same zero padding as the archive. Upsample the filtered result.
            full = interpolate(np.fft.ifft2(spec, norm="forward").real, 256)
        else:
            full = np.fft.ifft2(spec, norm="forward").real
        y, x = self.indices
        u, h, dh, j, dj, d2j = full[:, :, y, x].transpose(0, 2, 1)
        d = self.d
        first = self.uniform - self.gain * (u + d * h - dh)
        second = first + self.gain * (
            j / (2 * sigma**2) + 2 * np.pi**2 * (d**2 * j - 2 * d * dj + d2j)
        )
        return first, second


def phase_residual(periodic, xyz, spacing):
    """Station-average apparent phase slope after removing the ideal 3-D phase.

    The numerator is the quadrature covariance of height and the residual
    voltage. Dividing by mean power downweights incoherent directions.
    """
    xyz = np.asarray(xyz, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or periodic.shape != (128**2, len(xyz)):
        raise ValueError("expected N×3 geometry and 128²×N periodic response")
    z = xyz[:, 2] - xyz[:, 2].mean()
    axis = np.fft.fftfreq(128) / spacing
    xy = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    r2 = (xy**2).sum(1)
    outside = (r2 > np.sin(np.deg2rad(55)) ** 2 + 1e-12).reshape(128, 128)
    if np.ptp(z) == 0:
        return np.zeros_like(outside, float), outside
    d = np.sqrt(np.maximum(1 - r2, 0)) - 1
    residual = periodic * np.exp(-2j * np.pi * (np.column_stack((xy, d)) @ xyz.T))
    power = (abs(residual) ** 2).mean(1).clip(min=1e-6)
    cross = (residual @ z / len(z)) * residual.mean(1).conj()
    delta = cross.imag / (2 * np.pi * np.mean(z**2) * power)
    return delta.reshape(128, 128), outside


def residual_change(first, second, goal, exact):
    """Decompose squared relative error with a single common denominator."""
    if not all(
        np.isfinite(y).all() and y.ndim == 1 and y.shape == first.shape
        for y in [first, second, goal, exact]
    ):
        raise ValueError("expected four finite equal-length vectors")
    norm2 = exact @ exact
    if not norm2 > 0:
        raise ValueError("zero reference power")
    e = first - goal
    k = goal - exact
    t = second - first
    filter_delta = (2 * e + t) @ t / norm2
    interaction = 2 * k @ t / norm2
    change = (
        (second - exact) @ (second - exact) - (first - exact) @ (first - exact)
    ) / norm2
    np.testing.assert_allclose(
        filter_delta + interaction, change, atol=2e-16, rtol=1e-9
    )
    return dict(
        kernel_l2=np.sqrt(k @ k / norm2),
        step_l2=np.sqrt(t @ t / norm2),
        filter_delta=filter_delta,
        interaction=interaction,
        total_delta=change,
    )
