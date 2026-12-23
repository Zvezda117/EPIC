"""Periodic electric-field moments and separable readout on CPU or Ascend.

Units: positions, height and Gaussian sigma in wavelengths. Use configure()
before construction, then keep the operator on one device and stream.
The public output is unnormalized [P,4] in field_kernel.directions order.
"""

from pathlib import Path
import sys
import numpy as np
import torch

from field_compute import _map, _feeds, _sum
from field_kernel import directions
from lag_power import self_terms, shifts

L = 128


def _beam_products(a, b):
    """Four real components of A B*, with time reduced and XY convention fixed."""
    x, u, y, v = a
    r, i, s, j = b
    return torch.stack(
        [
            (x * r + u * i).sum(0),
            (y * s + v * j).sum(0),
            (x * s + u * j).sum(0),
            (u * s - x * j).sum(0),
        ]
    )


def _derivative(a, h):
    x, u, y, v = a
    r, i, s, j = h
    return (2 * np.pi) * torch.stack(
        [
            2 * (u * r - x * i).sum(0),
            2 * (v * s - y * j).sum(0),
            (u * s - x * j - i * y + r * v).sum(0),
            (r * y + i * v - x * s - u * j).sum(0),
        ]
    )


def interpolation(size, spacing, sigma=None):
    """Axis operator for real periodic input with signed support -63..63."""
    k = np.arange(-63, 64)
    q = np.arange(L) / L
    p = np.arange(-size // 2, size // 2) / size
    weights = 1.0 if sigma is None else np.exp(-0.5 * (spacing * k / sigma) ** 2)
    return (
        (np.exp(2j * np.pi * np.outer(p, k)) * weights)
        @ np.exp(-2j * np.pi * np.outer(k, q))
    ).real / L


class DeviceDecoder:
    """Factored length-M DFT followed by a support gather and a real 2-D inverse."""

    def __init__(self, plan, tensor, device):
        m = plan.length
        q = max(k for k in range(1, int(np.sqrt(m)) + 1) if m % k == 0)
        p = m // q
        self.p, self.q = p, q

        def dft(n):
            return np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)

        a = dft(p) / p
        self.first = tensor(np.hstack([a.real, a.imag]))
        phase = np.exp(-2j * np.pi * np.outer(np.arange(q), np.arange(p)) / m)
        self.cos, self.sin = tensor(phase.real), tensor(phase.imag)
        self.second = tensor(_map(dft(q) / q, True))
        # j = u + p*v. The second matrix leaves the spectrum in (u,v) order.
        table = np.full((L, L), m, dtype=np.int64)
        j = plan.residues
        table[plan.v % L, plan.u % L] = (j % p) * q + j // p
        self.indices = torch.as_tensor(table.ravel(), device=device)
        backward = _map(dft(L).conj(), True)
        self.rows = tensor(backward)
        self.cols = tensor(backward[:, ::2])

    def __call__(self, power):
        p, q = self.p, self.q
        # Input time index r*q+c. Transform r first, then rotate and transform c.
        t = power.view(-1, p, q).transpose(1, 2).reshape(-1, p) @ self.first
        real, imag = t.view(-1, q, 2 * p).chunk(2, dim=-1)
        z = torch.stack(
            (real * self.cos - imag * self.sin, imag * self.cos + real * self.sin),
            dim=-1,
        )
        w = z.transpose(1, 2).reshape(-1, 2 * q) @ self.second
        w = w.view(-1, p * q, 2)
        w = torch.cat([w, w.new_zeros((len(w), 1, 2))], dim=1)
        spectrum = w.index_select(1, self.indices)
        rows = (spectrum.view(-1, 2 * L) @ self.rows).view(-1, L, L, 2)
        cols = rows.transpose(1, 2).reshape(-1, 2 * L) @ self.cols
        return cols.view(-1, L, L).transpose(1, 2).reshape(len(power), 4, -1)


class MomentImager:
    """Stream time blocks to 128², optionally via the native ASDSIP FFT.

    order=0,1,2 accumulate 1, 2, 3 field pairs. 'difference' computes the
    CUDA algebra (A, A+iπH, A-iπH) in one batch for a three-field control.
    """

    def __init__(
        self,
        ap,
        z,
        device,
        backend="fft",
        block=160,
        *,
        cyclic=None,
        decode_on_device=False,
    ):
        self.device = device
        self.n = len(ap.weights)
        self.ap = ap
        z = np.asarray(z, float)
        if (
            ap.size != 64
            or ap.weights.shape != (self.n, 25)
            or self.n == 0
            or not np.isfinite(ap.weights).all()
            or (ap.origins < 2).any()
            or (ap.origins >= 62).any()
            or z.shape != (self.n,)
            or not np.isfinite(z).all()
            or type(block) is not int
            or block < 1
            or (backend == "fft" and block > 166)
        ):
            raise ValueError(
                "invalid aperture, heights or block (max 166 frames for FFT)"
            )
        self.z = self.tensor(z - z.mean())
        self.block = block  # <=996 ASDSIP transforms, including the three-field case
        self.backend = backend
        self.plans = {}
        self.closed = False
        y, x = np.divmod(ap.cells(), 64)
        self.cyclic = cyclic
        if decode_on_device and cyclic is None:
            raise ValueError("device decoder requires a cyclic plan")
        self.decoder = None
        if cyclic is not None:
            if backend != "matrix":
                raise ValueError("cyclic sampling requires matrix projection")
            # Prove injectivity on this aperture, including every cross-tap lag.
            from scipy.signal import fftconvolve

            occupied = np.zeros((64, 64))
            occupied[y, x] = 1
            v, u = (
                np.array(np.where(fftconvolve(occupied, occupied[::-1, ::-1]) > 0.5))
                - 63
            )
            j = cyclic.indices(u, v)
            if (
                not np.array_equal(cyclic.u, u)
                or not np.array_equal(cyclic.v, v)
                or not np.array_equal(cyclic.residues, j)
                or len(np.unique(j)) != len(j)
            ):
                raise ValueError("cyclic plan aliases or omits aperture lags")
            if decode_on_device:
                self.decoder = DeviceDecoder(cyclic, self.tensor, self.device)
            w = np.zeros((self.n, cyclic.length), complex)
            w[np.arange(self.n)[:, None], cyclic.indices(x, y)] = ap.weights
            w = np.fft.ifft(w, norm="forward")
        else:
            w = np.zeros((self.n, L, L), complex)
            w[np.arange(self.n)[:, None], y + 32, x + 32] = ap.weights
            if backend == "matrix":
                w = np.fft.ifft2(w, norm="forward")
            elif backend != "fft":
                raise ValueError("expected fft or matrix")
        self.operator = self.tensor(_map(w.reshape(self.n, -1), backend == "fft"))
        terms = self_terms(ap.weights).T
        self.coeff = self.tensor(np.hstack([terms.real, terms.imag]))
        q = np.arange(L) / L
        grid = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
        phase = np.exp(2j * np.pi * (shifts() @ grid.T))
        self.basis = self.tensor(np.vstack([phase.real, -phase.imag]))
        if backend == "fft" and device.startswith("npu"):
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ascend"))
            from fft_plan import FFTPlan

            self.plan_type = FFTPlan

    def tensor(self, a):
        return torch.as_tensor(
            np.ascontiguousarray(a, dtype=np.float32), device=self.device
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        while self.plans:
            self.plans.popitem()[1].close()
        self.closed = True

    def _fields(self, v, count, difference):
        t = len(v)
        a = _feeds(v)
        if count > 1:
            h = a.view(2 * t, self.n, 2) * self.z[:, None]
            if difference:
                r, i = h.unbind(-1)
                b = np.pi * torch.stack((-i, r), -1).flatten(1)
                a = torch.cat([a, a + b, a - b])
            elif count == 3:
                a = torch.cat([a, h.flatten(1), (h * self.z[:, None]).flatten(1)])
            else:
                a = torch.cat([a, h.flatten(1)])
        field = a @ self.operator
        if self.backend == "fft":
            src = field.view(-1, L, L, 2)
            if src.device.type == "npu":
                batch = len(src)
                if batch not in self.plans:
                    if len(self.plans) >= 6:
                        self.plans.pop(next(iter(self.plans))).close()
                    self.plans[batch] = self.plan_type(src)
                f = self.plans[batch](src)
            else:
                f = torch.view_as_real(
                    torch.fft.ifft2(torch.view_as_complex(src), norm="forward")
                )
            arr = f.view(count, 2, t, L * L, 2).permute(0, 1, 4, 2, 3)
        else:
            arr = field.view(count, 2, t, 2, -1).permute(0, 1, 3, 2, 4)
        return arr.contiguous().view(count, 4, t, -1)

    def _statistics(self, voltage, order):
        if order not in (0, 1, 2, "difference") or self.closed:
            raise ValueError("invalid moment order or closed imager")
        v = np.ascontiguousarray(voltage, dtype=np.complex64)
        if (
            v.ndim != 3
            or not len(v)
            or v.shape[1:] != (self.n, 2)
            or not np.isfinite(v.view("f4")).all()
        ):
            raise ValueError("expected finite [time,N,2] voltages")
        raw = self.tensor(v.view("f4").reshape(*v.shape, 2))
        total = None
        difference = order == "difference"
        for block in raw.split(self.block):
            f = self._fields(block, 3 if difference else order + 1, difference)
            a = f[0].unbind()
            terms = [_sum(*a).T]
            if difference:
                terms.append((_sum(*f[1].unbind()) - _sum(*f[2].unbind())).T)
            elif order:
                h = f[1].unbind()
                terms.append(_derivative(a, h))
                if order == 2:
                    b = f[2].unbind()
                    terms.append(
                        _beam_products(a, b) + _beam_products(b, a) - 2 * _sum(*h).T
                    )
            batch = torch.stack(terms)
            total = batch if total is None else total + batch
        feeds = raw.permute(2, 3, 0, 1).contiguous().view(4, len(v), self.n)
        diag = _sum(*feeds.unbind()).T
        return total, diag, len(v)

    def accumulate(self, voltage, order=1, *, subtract=None):
        """Accumulate a signed power difference before decoding.

        subtract is an independent [time,N,2] series of calibrated model
        voltages. Its mean coherency is removed, including cross hands.
        With parallel-hand-only input, ignore the formal XY result.
        """
        total, diag, n = self._statistics(voltage, order)
        if subtract is not None:
            model, self_model, length = self._statistics(subtract, order)
            total = total - model * (n / length)
            diag = diag - self_model * (n / length)
        if self.decoder is not None:
            total = self.decoder(total)
        elif self.cyclic is not None:
            # Hybrid boundary: transfer once per integration, never per frame.
            from scipy import fft

            folded = total.cpu().numpy()[..., None, :]
            full = self.cyclic.unfold(folded, L)
            total = self.tensor(
                fft.ifft2(full, norm="forward").real.reshape(len(total), 4, -1)
            )
        # Δz and Δz² both vanish on the physical diagonal, including XY.
        total[0] -= (diag @ self.coeff) @ self.basis
        return total.view(-1, 4, L, L) / n


class SeparableReader:
    """Fixed regular field of view. One transfer matrix per axis and scale."""

    def __init__(self, ap, size, sigmas, device):
        self.lm, idx = directions(size, ap.spacing, ap.radius_deg)
        if size < L or any(not np.isfinite(s) or s <= 0 for s in sigmas):
            raise ValueError("expected output size >=128 and finite positive scales")

        def tensor(a):
            return torch.as_tensor(
                np.ascontiguousarray(a, dtype=np.float32), device=device
            )

        self.size = size
        self.index = torch.as_tensor(idx, dtype=torch.long, device=device)
        self.c2 = tensor(ap.inverse(self.lm) ** 2)
        k = self_terms(ap.weights).mean(1)

        def taper(uv):
            return (k @ np.exp(2j * np.pi * (shifts() @ uv.T))).real

        self.gain = tensor(taper(self.lm * ap.spacing))
        q = np.fft.fftfreq(L)
        uv = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
        self.inv = tensor(1 / taper(uv).reshape(L, L).clip(min=1e-6))
        self.d = tensor(
            np.sqrt((1 - (uv**2).sum(1) / ap.spacing**2).clip(min=0)).reshape(L, L) - 1
        )
        self.p = tensor(np.sqrt(1 - (self.lm**2).sum(1)) - 1)
        self.maps = {
            s: tensor(interpolation(size, ap.spacing, s)) for s in (None, *sigmas)
        }

    def project(self, x, sigma=None):
        m = self.maps[sigma]
        # Two real GEMMs. Zero Nyquist defines the same output for every scale.
        z = (x.reshape(-1, L) @ m.T).view(-1, L, self.size)
        v = (z.transpose(1, 2).reshape(-1, L) @ m.T).view(-1, self.size, self.size)
        return (
            v.transpose(1, 2)
            .flatten(1)
            .index_select(1, self.index)
            .view(-1, 4, len(self.lm))
        )

    def read(self, moments, sigma=None, plain=False):
        u = moments[0]
        raw = self.project(u)[0]
        if sigma is None:
            return (raw * self.c2).T
        if plain:
            return ((raw - self.project(u, sigma)[0]) * self.c2).T
        patches = [u * self.inv]
        if len(moments) > 1:
            h = moments[1] * self.inv
            patches[0] = patches[0] - self.d * h
            patches.append(h)
        if len(moments) > 2:
            j = moments[2] * self.inv
            patches[0] = patches[0] - (0.5 / sigma**2 + 2 * np.pi**2 * self.d**2) * j
            patches[1] = patches[1] + 4 * np.pi**2 * self.d * j
            patches.append(-2 * np.pi**2 * j)
        b = self.project(torch.stack(patches), sigma)
        smooth = b[-1]
        for i in reversed(range(len(b) - 1)):
            smooth = b[i] + self.p * smooth
        return ((raw - self.gain * smooth) * self.c2).T

    def image(self, moments, sigma=None, plain=False):
        result = self.read(moments, sigma, plain).contiguous().cpu().numpy()
        if not np.isfinite(result).all():
            raise ArithmeticError("non-finite image")
        return result
