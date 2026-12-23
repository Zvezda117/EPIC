"""Equivalent evaluation orders for one calibrated channel of EPIC voltages.

Call field_imager.configure(device) once first. Inputs are complex64 [T,N,2]
on the host or contiguous FP32 [T,N,2,2] (last axis real/imag) on device.
The optional frames argument returns [T/frames,P,4] without mixing exposures.
The four outputs are XX, YY, Re(XY*), Im(XY*) in direction order.
"""

from pathlib import Path
import sys
import numpy as np
import torch

from field_imager import _packed
from field_kernel import directions


def _sum(x, u, y, v):
    """Integrate two complex fields x+iu, y+iv with time on the penultimate axis."""
    return torch.stack(
        (
            (x * x + u * u).sum(-2),
            (y * y + v * v).sum(-2),
            (x * y + u * v).sum(-2),
            (u * y - x * v).sum(-2),
        ),
        -1,
    )


def _map(matrix, interleave):
    """V @ matrix, with V's real/imaginary parts interleaved by antenna."""
    n, p = matrix.shape
    out = np.empty((2 * n, 2 * p), np.float32)
    r, i = (out[:, 0::2], out[:, 1::2]) if interleave else (out[:, :p], out[:, p:])
    r[::2], r[1::2] = matrix.real, -matrix.imag
    i[::2], i[1::2] = matrix.imag, matrix.real
    return out


def _windows(raw, frames):
    if frames is None:
        return 1, len(raw)
    if type(frames) is not int or frames < 1 or len(raw) % frames:
        raise ValueError("frames must divide the sample count exactly")
    return len(raw) // frames, frames


def _feeds(raw):
    return raw.permute(2, 0, 1, 3).contiguous().flatten(0, 1).flatten(1)


class _Imager:
    needs_auto = True

    def __init__(self, response, device):
        if (
            response.ndim != 2
            or not min(response.shape)
            or not np.isfinite(response).all()
        ):
            raise ValueError("expect a finite nonempty [P,N] response")
        self.p, self.n = response.shape
        self.device = device
        self.auto = self._tensor(abs(response) ** 2) if self.needs_auto else None

    def _tensor(self, a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def upload(self, voltage):
        v = np.ascontiguousarray(voltage, dtype=np.complex64)
        if (
            v.ndim != 3
            or v.shape[1:] != (self.n, 2)
            or not len(v)
            or not np.isfinite(v.view(np.float32)).all()
        ):
            raise ValueError("expect finite nonempty voltage [T,N,2]")
        return self._tensor(v.view(np.float32).reshape(*v.shape, 2))

    def image(self, voltage, **kw):
        out = self.compute(self.upload(voltage), **kw).cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("nonfinite image")
        return out

    def _subtract(self, power, raw, remove_auto, frames):
        w, t = _windows(raw, frames)
        if remove_auto:
            q = raw.permute(2, 3, 0, 1).contiguous().view(4, w, t, self.n)
            autos = _sum(*q.unbind())
            power = power - self.auto @ autos
        result = power / t
        return result[0] if frames is None else result


class ElectricImager(_Imager):
    """Apply the entire static sky response directly, without an FFT or baselines."""

    def __init__(self, response, device):
        super().__init__(response, device)
        self.operator = self._tensor(_map(response.T, False))

    def compute(self, raw, remove_auto=True, frames=None):
        w, t = _windows(raw, frames)
        field = (_feeds(raw) @ self.operator).view(2, w, t, 2, self.p)
        # Materialize the four planes once before the same slices are reused.
        q = field.permute(0, 3, 1, 2, 4).contiguous().view(4, w, t, self.p)
        return self._subtract(_sum(*q.unbind()), raw, remove_auto, frames)


class CorrelationImager(_Imager):
    """FX control. Compute a real Gram and project all three correlations together."""

    needs_auto = False

    def __init__(self, response, device):
        super().__init__(response, device)
        self.a = self._tensor(np.concatenate([response.real, response.imag], 1))
        self.mask = self._tensor(1 - np.eye(self.n))

    def compute(self, raw, remove_auto=True, frames=None):
        w, t = _windows(raw, frames)
        v = raw.permute(0, 2, 3, 1).contiguous().view(w, t, 4 * self.n)
        gram = (v.transpose(1, 2) @ v).view(w, 4, self.n, 4, self.n)
        if remove_auto:
            gram = gram * self.mask[None, None, :, None, :]
        r, i = [], []
        for a, b in ((0, 0), (2, 2), (0, 2)):
            r.append(gram[:, a, :, b] + gram[:, a + 1, :, b + 1])
            i.append(gram[:, a + 1, :, b] - gram[:, a, :, b + 1])
        rr = torch.cat(r, -1)
        ri = torch.cat(i, -1)
        cov = torch.cat((torch.cat((rr, ri), -1), torch.cat((-ri, rr), -1)), -2)
        z = (self.a @ cov).view(w, self.p, 2, 3, self.n)
        ar, ai = self.a.view(self.p, 2, 1, self.n).unbind(1)
        zr, zi = z.unbind(2)
        real = (zr * ar + zi * ai).sum(-1)
        imag = (zi[:, :, 2:] * ar - zr[:, :, 2:] * ai).sum(-1)
        out = torch.cat((real, imag), -1) / t
        return out[0] if frames is None else out


class SplitFXImager(_Imager):
    """Control using separate XX, YY and XY baselines with batched windows.

    Stack time and quadratures for two real GEMMs per complex correlation.
    This avoids forming the conjugate YX group or a 4N by 4N real Gram.
    """

    needs_auto = False

    def __init__(self, response, device):
        super().__init__(response, device)
        self.ar = self._tensor(response.real)
        self.ai = self._tensor(response.imag)
        self.mask = self._tensor(1 - np.eye(self.n))

    def compute(self, raw, remove_auto=True, frames=None):
        w, t = _windows(raw, frames)
        xr, xi, yr, yi = (
            raw.permute(2, 3, 0, 1).contiguous().view(4, w, t, self.n).unbind()
        )
        x = torch.cat((xr, xi), 1)
        y = torch.cat((yr, yi), 1)
        ix = torch.cat((xi, -xr), 1)
        iy = torch.cat((yi, -yr), 1)
        planes = []
        for left, rot, right in ((x, ix, x), (y, iy, y), (x, ix, y)):
            rr = left.transpose(1, 2) @ right
            ri = rot.transpose(1, 2) @ right
            if remove_auto:
                rr = rr * self.mask
                ri = ri * self.mask
            zr = self.ar @ rr - self.ai @ ri
            zi = self.ar @ ri + self.ai @ rr
            planes.append((zr * self.ar + zi * self.ai).sum(-1))
        planes.append((zi * self.ar - zr * self.ai).sum(-1))
        result = torch.stack(planes, -1) / t
        return result[0] if frames is None else result


class FFTImager(_Imager):
    """5x5 voltage gridding and positive 2-D FFT. Use as a context manager on NPU.

    The sparse path gathers whole time strips. The optional dense path stores
    a real 2N by 2G grid operator, intended only for small apertures.
    """

    def __init__(self, ap, device, *, grid="sparse", reuse=True):
        self.lm, idx = directions(ap.size, ap.spacing, ap.radius_deg)
        super().__init__(ap.response(self.lm), device)
        self.size = s = ap.size
        self.correction = self._tensor(ap.inverse(self.lm)[:, None] ** 2)
        x, y = ((a + s // 2) % s for a in (idx % s, idx // s))
        self.pixels = self._tensor(y * s + x, torch.long)
        self.grid = grid
        if grid == "dense":
            matrix = np.zeros((self.n, s * s), complex)
            np.add.at(matrix, (np.arange(self.n)[:, None], ap.cells()), ap.weights)
            self.operator = self._tensor(_map(matrix, True))
        elif grid == "sparse":
            rows, ant, weight = _packed(ap)
            self.rows = self._tensor(rows, torch.long)
            self.ant = self._tensor(ant.ravel(), torch.long)
            self.wr = self._tensor(weight.real[..., None, None])
            self.wi = self._tensor(weight.imag[..., None, None])
        else:
            raise ValueError("unknown grid method")
        self.reuse = reuse
        self.plans = {}
        if device.startswith("npu"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ascend"))
            from fft_plan import FFTPlan

            self.plan_type = FFTPlan

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        while self.plans:
            self.plans.popitem()[1].close()

    def _grid(self, raw):
        t, s = len(raw), self.size
        if self.grid == "dense":
            return (_feeds(raw) @ self.operator).view(2, t, s, s, 2)
        strips = raw.permute(1, 3, 2, 0).contiguous().index_select(0, self.ant)
        a, b = strips.view(*self.wr.shape[:2], 2, 2, t).unbind(2)
        r = (a * self.wr - b * self.wi).sum(1)
        i = (a * self.wi + b * self.wr).sum(1)
        full = raw.new_zeros((s * s, 2, 2, t))
        full.index_copy_(0, self.rows, torch.stack((r, i), 1))
        return full.permute(2, 3, 0, 1).contiguous().view(2, t, s, s, 2)

    def _fft(self, data):
        if data.device.type != "npu":
            z = torch.fft.ifft2(torch.view_as_complex(data), norm="forward")
            return torch.view_as_real(z)
        # On our 910C, a raw 1024-transform batch intermittently returned
        # values from index i-1000 at i>=1000. Preserve feed/time order and
        # keep every native invocation within the tested boundary.
        src = data.flatten(0, 1)
        dst = torch.empty(src.shape, dtype=src.dtype, device=src.device)
        for k in range(0, len(src), 1000):
            self._part(src[k : k + 1000], dst[k : k + 1000])
        return dst.view_as(data)

    def _part(self, data, out):
        t = len(data)
        if not self.reuse:
            plan = self.plan_type(data)
            try:
                return plan(data, out)
            finally:
                plan.close()
        if t not in self.plans:
            # Normally one full batch and one tail. Bound workspace across calls.
            if len(self.plans) >= 2:
                self.plans.pop(next(iter(self.plans))).close()
            self.plans[t] = self.plan_type(data)
        return self.plans[t](data, out)

    def _power(self, raw, w):
        z = self._fft(self._grid(raw)).flatten(2, 3)
        q = z.permute(0, 3, 1, 2).contiguous().view(4, w, len(raw) // w, self.size**2)
        return _sum(*q.unbind())

    def compute(self, raw, block=None, remove_auto=True, frames=None):
        """One image (optional time blocking) or a batch of equal exposures."""
        w, t = _windows(raw, frames)
        if block is None:
            block = len(raw)
        if type(block) is not int or block <= 0:
            raise ValueError("block must be a positive integer")
        if w > 1 and block < len(raw):
            raise ValueError("split the input between exposures for a smaller batch")
        power = None
        for j in range(0, len(raw), block):
            p = self._power(raw[j : j + block], w)
            power = p if power is None else power + p
        # Select once per exposure, instead of gathering 4TP values per exposure.
        power = power.reshape(-1, 4) if w == 1 else power
        power = power.index_select(power.ndim - 2, self.pixels) * self.correction
        return self._subtract(power.view(w, self.p, 4), raw, remove_auto, frames)
