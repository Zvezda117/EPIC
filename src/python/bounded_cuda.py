"""Single-channel, single-GPU research backend. Requires Torch, Triton and cuFFT."""

import numpy as np
import torch
import triton
import triton.language as tl

from field_imager import _packed
from field_kernel import directions, exact_field


@triton.jit
def _grid(
    V,
    Index,
    Weight,
    Row,
    Out,
    T,
    N: tl.constexpr,
    P: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    # One writer for every occupied cell. The two feeds share the lookup.
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    mask = (c[None, :] < M) & (t[:, None] < T)
    xr = tl.full((BT, BC), 0.0, tl.float32)
    xi = tl.full((BT, BC), 0.0, tl.float32)
    yr = tl.full((BT, BC), 0.0, tl.float32)
    yi = tl.full((BT, BC), 0.0, tl.float32)
    for k in range(K):
        a = tl.load(Index + k * M + c, c < M, 0)
        wr = tl.load(Weight + 2 * (k * M + c), c < M, 0.0)
        wi = tl.load(Weight + 2 * (k * M + c) + 1, c < M, 0.0)
        off = 4 * (t[:, None] * N + a[None, :])
        x = tl.load(V + off, mask, 0.0)
        u = tl.load(V + off + 1, mask, 0.0)
        y = tl.load(V + off + 2, mask, 0.0)
        v = tl.load(V + off + 3, mask, 0.0)
        xr += x * wr[None, :] - u * wi[None, :]
        xi += x * wi[None, :] + u * wr[None, :]
        yr += y * wr[None, :] - v * wi[None, :]
        yi += y * wi[None, :] + v * wr[None, :]
    col = tl.load(Row + c, c < M, 0)
    dst = 2 * (2 * t[:, None] * P + col[None, :])
    tl.store(Out + dst, xr, mask)
    tl.store(Out + dst + 1, xi, mask)
    tl.store(Out + dst + 2 * P, yr, mask)
    tl.store(Out + dst + 2 * P + 1, yi, mask)


@triton.jit
def _integrate(
    V,
    Pixels,
    Out,
    T,
    P: tl.constexpr,
    M: tl.constexpr,
    AUTO: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    mask = (c[None, :] < M) & (t[:, None] < T)
    if AUTO:
        off = 4 * (t[:, None] * P + c[None, :])
        delta = 2
    else:
        col = tl.load(Pixels + c, c < M, 0)
        off = 2 * (2 * t[:, None] * P + col[None, :])
        delta = 2 * P
    x = tl.load(V + off, mask, 0.0)
    u = tl.load(V + off + 1, mask, 0.0)
    y = tl.load(V + off + delta, mask, 0.0)
    v = tl.load(V + off + delta + 1, mask, 0.0)
    dst = 4 * (tl.program_id(1) * M + c)
    tl.store(Out + dst, tl.sum(x * x + u * u, axis=0), c < M)
    tl.store(Out + dst + 1, tl.sum(y * y + v * v, axis=0), c < M)
    tl.store(Out + dst + 2, tl.sum(x * y + u * v, axis=0), c < M)
    tl.store(Out + dst + 3, tl.sum(u * y - x * v, axis=0), c < M)


class CudaImager:
    """Voltage -> auto-subtracted host image. Call configure('cuda:N') first.

    exact_xyz selects dense exact voltage steering instead of the gridded FFT.
    Both paths produce the same four-plane convention and use the same reducer.
    """

    def __init__(self, ap, device, *, exact_xyz=None):
        self.device = torch.device(device)
        self.size = ap.size
        self.n = len(ap.weights)
        self.lm, idx = directions(ap.size, ap.spacing, ap.radius_deg)
        self.npix = len(idx)

        def tensor(x, dtype):
            return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)

        self.steering = None
        if exact_xyz is not None:
            if np.shape(exact_xyz) != (self.n, 3) or not np.isfinite(exact_xyz).all():
                raise ValueError("expected finite positions")
            self.steering = tensor(exact_field(exact_xyz, self.lm).T, torch.complex64)
            self.pixels = tensor(np.arange(self.npix), torch.int32)
            return
        p = ap.size
        a, b = np.divmod(idx, p)
        self.pixels = tensor(((a + p // 2) % p) * p + (b + p // 2) % p, torch.int32)
        self.corr = tensor(ap.inverse(self.lm)[:, None] ** 2, torch.float32)
        self.auto = tensor(abs(ap.response(self.lm)) ** 2, torch.float32)
        row, index, weight = _packed(ap)
        if np.any(row < 0) or np.any(row >= p * p):
            raise ValueError("invalid footprint")
        self.row = tensor(row, torch.int32)
        self.index = tensor(index.T, torch.int32)
        self.weight = torch.view_as_real(tensor(weight.T, torch.complex64))

    def _sum(self, v, auto):
        t = len(v)
        m = self.n if auto else self.npix
        p = self.n if auto else v.shape[2]
        bt = 64
        shape = (triton.cdiv(m, 32), triton.cdiv(t, bt))
        partial = torch.empty((shape[1], m, 4), device=self.device, dtype=torch.float32)
        _integrate[shape](
            torch.view_as_real(v), self.pixels, partial, t, p, m, auto, bt, 32
        )
        return partial.sum(0) if shape[1] > 1 else partial[0]

    def _transform(self, grid):
        return torch.fft.ifft2(grid, norm="forward")

    def _block(self, v):
        t = len(v)
        if self.steering is not None:
            a = v.transpose(1, 2).contiguous().reshape(-1, self.n)
            field = (a @ self.steering).reshape(t, 2, -1)
        else:
            p = self.size
            grid = torch.zeros((t, 2, p, p), device=self.device, dtype=torch.complex64)
            k, m = self.index.shape
            _grid[(triton.cdiv(m, 32), triton.cdiv(t, 8))](
                torch.view_as_real(v),
                self.index,
                self.weight,
                self.row,
                torch.view_as_real(grid),
                t,
                self.n,
                p * p,
                m,
                k,
                8,
                32,
            )
            field = self._transform(grid).flatten(2).contiguous()
        return self._sum(field, False), self._sum(v, True)

    def image(self, voltage):
        x = np.ascontiguousarray(voltage, dtype=np.complex64)
        if (
            x.ndim != 3
            or x.shape[1:] != (self.n, 2)
            or not len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("expected finite voltage[T,N,2]")
        with torch.cuda.device(self.device):
            v = torch.as_tensor(x, device=self.device)
            # Cap per-block storage and keep pointer arithmetic within int32.
            power = autos = None
            for block in v.split(1024):
                s, a = self._block(block)
                power = s if power is None else power + s
                autos = a if autos is None else autos + a
            if self.steering is None:
                out = power * self.corr - self.auto @ autos
            else:
                out = power - autos.sum(0)
            result = (out / len(v)).cpu().numpy()
            if not np.isfinite(result).all():
                raise ValueError("nonfinite output")
            return result
