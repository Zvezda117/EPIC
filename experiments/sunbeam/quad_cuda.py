"""One GPU dispatch of all aperture taps into four subarrays per hand."""

from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sky_validation"))
from wide import transferred, directions
from imaging import padded, configure
from injection import quadrants
from bounded_cuda import _grid, _packed
from power_resample import PowerSampler


@triton.jit
def _between(X, Out, T, P: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """Integrate 2 Re(sum_{i<j} F_i F_j*) without materializing any pairs."""
    x = tl.program_id(0) * BC + tl.arange(0, BC)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    pol = tl.program_id(2)
    mask = (x[None, :] < P) & (t[:, None] < T)
    start = 2 * ((2 * t[:, None] + pol) * 4 * P + x[None, :])
    sr = tl.load(X + start, mask, 0.0)
    si = tl.load(X + start + 1, mask, 0.0)
    total = tl.full((BT, BC), 0, tl.float32)
    for q in tl.static_range(1, 4):
        r = tl.load(X + start + 2 * P * q, mask, 0.0)
        i = tl.load(X + start + 2 * P * q + 1, mask, 0.0)
        total += r * sr + i * si
        sr += r
        si += i
    dst = (2 * tl.program_id(1) + pol) * P + x
    tl.store(Out + dst, 2 * tl.sum(total, axis=0), x < P)


class Quadrant:
    """55-degree parallel-hand benchmark. Supply already masked complex data."""

    def __init__(self, ap, xyz, valid, device):
        self.n = len(xyz)
        self.device = device
        self.p = p = 2 * ap.size
        group = quadrants(xyz)
        enlarged = padded(ap, p)
        cells = enlarged.cells() + p * p * group[:, None]
        packed = SimpleNamespace(cells=lambda: cells, weights=ap.weights)
        row, ids, w = _packed(packed)

        def tensor(x, dtype=torch.float32):
            return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype)

        self.rows = tensor(row, torch.int32)
        self.ids = tensor(ids.T, torch.int32)
        self.w = torch.view_as_real(tensor(w.T, torch.complex64))
        self.lm, _ = directions(256, ap.spacing, ap.radius_deg)
        self.sample = PowerSampler(p, ap.spacing, self.lm, device)
        count = np.array([valid[group == g].sum(0) for g in range(4)])
        n = count.sum(0)
        cross = n**2 - (count**2).sum(0)
        if np.any(cross <= 0):
            raise ValueError("no valid inter-group pairs")
        self.corr = tensor(ap.inverse(self.lm)[:, None] ** 2 * (n * (n - 1) / cross))

    def block(self, v):
        t = len(v)
        p = self.p
        grid = torch.zeros((t, 2, 4, p, p), dtype=torch.complex64, device=self.device)
        k, m = self.ids.shape
        _grid[(triton.cdiv(m, 32), triton.cdiv(t, 8))](
            torch.view_as_real(v),
            self.ids,
            self.w,
            self.rows,
            torch.view_as_real(grid),
            t,
            self.n,
            4 * p * p,
            m,
            k,
            8,
            32,
        )
        fields = torch.fft.ifft2(grid, norm="forward").contiguous()
        nb = triton.cdiv(t, 16)
        reduced = torch.empty((nb, 2, p, p), dtype=torch.float32, device=self.device)
        _between[(triton.cdiv(p * p, 64), nb, 2)](
            torch.view_as_real(fields), reduced, t, p * p, 16, 64
        )
        return reduced.sum(0)

    def image(self, v):
        with torch.cuda.device(self.device):
            tensor = torch.as_tensor(
                np.ascontiguousarray(v), device=self.device, dtype=torch.complex64
            )
            if tensor.shape[1:] != (self.n, 2) or not len(tensor):
                raise ValueError("expected voltage[T,N,2]")
            power = 0
            for block in tensor.split(256):
                power = power + self.block(block)
            return (self.sample(power) * self.corr / len(tensor)).cpu().numpy()
