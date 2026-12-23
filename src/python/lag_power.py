"""Periodic power of a compact 5 by 5 electric-field grid, before deapodization.

Each integrated coherency image is a finite trigonometric polynomial. We store
its Fourier coefficients and remove the physical autocorrelations once. Every
reader can then choose its own set of directions on the same fitted cap.
"""

from functools import lru_cache
import numpy as np
from field_kernel import OFFSETS


def shifts():
    """(east,north) signed tap differences in row-major order."""
    return np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)), axis=2).reshape(
        -1, 2
    )


def self_terms(w):
    """81 x N matrix. Tap offsets are shared but complex kernels are per feed location."""
    dx, dy = (OFFSETS[:, None] - OFFSETS[None, :]).reshape(-1, 2).T
    table = np.zeros((81, len(w)), complex)
    outer = w[:, :, None] * w[:, None, :].conj()
    np.add.at(table, 9 * (dy + 4) + dx + 4, outer.reshape(len(w), -1).T)
    return table


@lru_cache(maxsize=6)
def _fit(size, taps):
    k = np.arange(-63, 64)
    offsets = np.arange(taps) - taps // 2 + 1
    a = np.exp(2j * np.pi / size * np.outer(k, offsets))

    # Approximate the smooth coefficient functions on one cell, not the sky.
    # The largest phase over half a cell is <0.52 rad for the default geometry.
    def response(t):
        phase = (2j * np.pi / size) * np.outer(k, (t + 1) / 2)
        return (np.linalg.pinv(a) @ np.exp(phase)).real.T

    z = np.polynomial.chebyshev.chebpts1(16)
    return np.polynomial.chebyshev.chebfit(z, response(z), 15)


def coefficients(u, size, taps):
    """Small real stencil fitting all signed lags -63..63 at a fractional address."""
    poly = _fit(size, taps)
    pos = np.asarray(u) * size
    ij = np.floor(pos)
    delta = pos - ij
    coeff = np.polynomial.chebyshev.chebvander(2 * delta - 1, 15) @ poly
    return ij.astype(np.int32) - taps // 2 + 1, coeff


def _gpu_imports():
    # The Fourier identities and their CPU tests do not require Torch or Triton.
    import torch

    return torch


class Accumulator:
    """One unwindowed 128 x 128 spectrum per real plane. Input shape (T,N,2)."""

    def __init__(self, ap, device):
        from dataclasses import replace
        from bounded_cuda import CudaImager, _packed

        torch = _gpu_imports()
        if ap.size != 64 or ap.weights.shape[1] != 25:
            raise ValueError("expected a 64 by 64 aperture with 5 by 5 footprints")
        p = 128
        self.device = torch.device(device)
        self.n = len(ap.weights)
        self.ap = ap

        def tensor(x, dtype):
            return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)

        # Share the CUDA electric-field and integration kernels with CudaImager.
        # Full periodic output needs no direction table or per-pixel auto table.
        class Grid:
            _block = CudaImager._block
            _sum = CudaImager._sum
            _transform = CudaImager._transform

        g = self.grid = Grid()
        g.device = self.device
        g.size = p
        g.steering = None
        g.n = self.n
        g.npix = p * p
        g.pixels = torch.arange(p * p, device=device, dtype=torch.int32)
        if np.any(ap.origins < 2) or np.any(ap.origins >= 62):
            raise ValueError("aperture footprint exceeds 64 by 64")
        rows, ids, w = _packed(replace(ap, size=p, origins=ap.origins + 32))
        g.row = tensor(rows, torch.int32)
        g.index = tensor(ids.T, torch.int32)
        g.weight = torch.view_as_real(tensor(w.T, torch.complex64))
        self.kernel = tensor(self_terms(ap.weights), torch.complex64)
        x, y = shifts().T
        self.indices = tensor((y % p) * p + (x % p), torch.long)
        self.lags = torch.as_tensor(
            np.fft.fftfreq(p) * p, device=device, dtype=torch.float32
        )

    def __call__(self, voltage):
        torch = _gpu_imports()
        voltage = np.ascontiguousarray(voltage, dtype="c8")
        if (
            voltage.ndim != 3
            or voltage.shape[1:] != (self.n, 2)
            or not len(voltage)
            or not np.isfinite(voltage).all()
        ):
            raise ValueError("expected finite voltage[T,N,2]")
        with torch.cuda.device(self.device):
            v = torch.as_tensor(voltage, device=self.device)
            power = diag = None
            for block in v.split(1024):
                b, d = self.grid._block(block)
                power = b if power is None else power + b
                diag = d if diag is None else diag + d
            spectrum = torch.fft.fft2(power.T.reshape(4, 128, 128), norm="forward")
            corr = (self.kernel @ diag.to(torch.complex64)).T
            spectrum.flatten(1)[:, self.indices] -= corr
            spectrum[:, 64, :] = 0
            spectrum[:, :, 64] = 0
            return spectrum / len(voltage)


def _lag_grid(lag, width):
    """Evaluate the unshifted periodic power grid. Aliases must add for width 64."""
    torch = _gpu_imports()
    if width == 64:
        return torch.fft.ifft2(
            lag.reshape(4, 2, 64, 2, 64).sum((1, 3)), norm="forward"
        ).real
    if width < 128:
        raise ValueError("choose 64 or >=128")
    if width != 128:
        full = torch.zeros((4, width, width), device=lag.device, dtype=lag.dtype)
        for i in [slice(0, 64), slice(-64, None)]:
            for j in [slice(0, 64), slice(-64, None)]:
                full[:, i, j] = lag[:, i, j]
        lag = full
    return torch.fft.ifft2(lag, norm="forward").real


class Reader:
    """An exact regular FFT readout, or a compact nonuniform interpolation."""

    def __init__(self, ap, uv, size, idx, device, *, intermediate=384, taps=12):
        torch = _gpu_imports()
        self.device = torch.device(device)
        self.size = size
        self.index = None
        self.corr = torch.as_tensor(
            ap.inverse(uv) ** 2, device=device, dtype=torch.float32
        )
        if idx is not None:
            y, x = np.divmod(idx, size)
            loc = np.column_stack((x, y)) - size // 2
            if not np.allclose(loc / size, uv * ap.spacing, rtol=0, atol=1e-12):
                raise ValueError("irregular output needs idx=None")
            self.index = torch.as_tensor(
                ((y + size // 2) % size) * size + (x + size // 2) % size,
                device=device,
                dtype=torch.long,
            )
        else:
            self.size = intermediate
            self.taps = taps
            ix, wx = coefficients(uv[:, 0] * ap.spacing, intermediate, taps)
            iy, wy = coefficients(uv[:, 1] * ap.spacing, intermediate, taps)
            self.origin = torch.as_tensor(
                np.stack((ix, iy)) % intermediate, device=device, dtype=torch.int32
            )
            self.table = torch.as_tensor(
                np.ascontiguousarray(np.stack((wx.T, wy.T))),
                device=device,
                dtype=torch.float32,
            )

    def __call__(self, lag):
        power = _lag_grid(lag, self.size)
        if self.index is not None:
            return power.flatten(1).index_select(1, self.index).T * self.corr[:, None]
        from lag_triton import interpolate

        return interpolate(power, self.origin, self.table, self.corr)


class GaussianBank:
    """Read several physical high-pass approximations from a shared lag spectrum.

    No sensitivity normalization is applied. Divide the ungated periodic image
    by the station-average power taper before smoothing. The final subtraction
    is done on the requested grid to avoid aliasing the high-frequency sky.
    """

    def __init__(self, acc, reader, sigmas, *, compensate=True):
        torch = _gpu_imports()
        self.reader = reader
        self.compensate = compensate
        if not len(sigmas) or not np.all(np.isfinite(sigmas)) or min(sigmas) <= 0:
            raise ValueError("expected positive finite scales in wavelengths")
        u = (acc.lags * acc.ap.spacing) ** 2
        d2 = u[:, None] + u
        self.filters = [torch.exp((-0.5 / s**2) * d2) for s in sigmas]
        if compensate:
            avg = torch.zeros((4, 128, 128), device=acc.device, dtype=torch.complex64)
            avg.flatten(1)[:, acc.indices] = acc.kernel.mean(1)
            self.taper = _lag_grid(avg, 128)[:1].clamp_min(1e-6)
            self.gain = reader(avg)[:, :1] / reader.corr[:, None]

    def __call__(self, lag, *, include_uniform=False):
        torch = _gpu_imports()
        if not self.compensate:
            out = [self.reader(lag * (1 - g)) for g in self.filters]
            if include_uniform:
                out.insert(0, self.reader(lag))
        else:
            f = torch.fft.fft2(_lag_grid(lag, 128) / self.taper, norm="forward")
            uniform = self.reader(lag)
            out = [uniform] if include_uniform else []
            out.extend(uniform - self.gain * self.reader(f * g) for g in self.filters)
        return torch.stack(out)
