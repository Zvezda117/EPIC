"""Batched equal-duration, zero-diagonal polarimetric imaging on one CUDA device."""

import numpy as np
import torch
import triton
import triton.language as tl

from bounded_cuda import CudaImager, _integrate
from field_kernel import exact_field


@triton.jit
def _contract(
    Y, A, Out, P: tl.constexpr, N: tl.constexpr, F: tl.constexpr, B: tl.constexpr
):
    row = tl.program_id(0)
    p = row % P
    plane = (row // P) % 3
    frame = row // (3 * P)
    k = tl.arange(0, B)
    i = 2 * (p * N + k)
    j = 2 * (row * N + k)
    ar = tl.load(A + i, k < N, 0.0)
    ai = tl.load(A + i + 1, k < N, 0.0)
    re = tl.load(Y + j, k < N, 0.0)
    im = tl.load(Y + j + 1, k < N, 0.0)
    dst = 4 * (frame * P + p)
    tl.store(Out + dst + plane, tl.sum(ar * re + ai * im, 0) / F)
    tl.store(Out + dst + 3, tl.sum(ar * im - ai * re, 0) / F, plane == 2)


class WindowsCuda(CudaImager):
    """Configure CUDA first. The host result has axes [image,pixel,XX/YY/ReXY/ImXY]."""

    def __init__(self, ap, xyz, device):
        super().__init__(ap, device)
        if np.shape(xyz) != (self.n, 3) or not np.isfinite(xyz).all():
            raise ValueError("invalid positions")
        self.a = torch.as_tensor(
            np.ascontiguousarray(exact_field(xyz, self.lm)),
            dtype=torch.complex64,
            device=device,
        )
        self.direct = torch.arange(self.npix, dtype=torch.int32, device=device)
        grid = np.zeros((self.n, self.size**2), np.complex64)
        grid[np.arange(self.n)[:, None], ap.cells()] = ap.weights
        self.dense = torch.as_tensor(grid, device=device)

    def _sum(self, v, auto):
        # Reuse the archived grid and transform. Integrate on window boundaries below.
        return v

    def _reduce(self, v, frames, auto, direct):
        t = len(v)
        m = self.n if auto else self.npix
        p = self.n if auto else v.shape[2]
        bt = min(frames, 64)
        partial = torch.empty((t // bt, m, 4), device=self.device, dtype=torch.float32)
        _integrate[(triton.cdiv(m, 32), t // bt)](
            torch.view_as_real(v),
            self.direct if direct else self.pixels,
            partial,
            t,
            p,
            m,
            auto,
            bt,
            32,
        )
        if bt == frames:
            return partial
        return partial.view(t // frames, -1, m, 4).sum(1)

    def _cov_images(self, v, frames, split):
        w = len(v) // frames
        n = self.n
        z = v.transpose(1, 2).contiguous().view(w, frames, 2 * n)
        if split:
            x, y = z.chunk(2, 2)
            r = torch.stack((x.mT @ x.conj(), y.mT @ y.conj(), x.mT @ y.conj()), 1)
        else:
            cov = z.mT @ z.conj()
            r = torch.stack((cov[:, :n, :n], cov[:, n:, n:], cov[:, :n, n:]), 1)
        r.diagonal(dim1=-2, dim2=-1).zero_()
        y = (self.a @ r.view(-1, n, n)).contiguous()
        out = torch.empty((w, self.npix, 4), device=self.device, dtype=torch.float32)
        _contract[(w * 3 * self.npix,)](
            torch.view_as_real(y),
            torch.view_as_real(self.a),
            out,
            self.npix,
            n,
            frames,
            triton.next_power_of_2(n),
        )
        return out

    def compute(self, v, frames, path="exact", group=None):
        """Device interface for contiguous c64 arrays. Limit block offsets to int32."""
        t = len(v)
        if (
            frames < 1
            or frames & (frames - 1)
            or t % frames
            or t < 1
            or v.shape[1:] != (self.n, 2)
            or v.device != self.device
            or v.dtype != torch.complex64
            or not v.is_contiguous()
            or 4 * t * max(self.n, self.size**2, self.npix) >= 2**31
        ):
            raise ValueError(
                "need complete power-of-two windows of contiguous complex64 [T,N,2]"
            )
        w = t // frames
        if path in ("fx", "split"):
            b = w if group is None else group
            if b < 1 or 6 * min(w, b) * self.n * max(self.npix, self.n) >= 2**31:
                raise ValueError("invalid FX group")
            if w > b:
                return torch.cat(
                    [
                        self._cov_images(part, frames, path == "split")
                        for part in v.split(b * frames)
                    ]
                )
            return self._cov_images(v, frames, path == "split")
        if path == "sparse":
            field, _ = self._block(v)
        elif path in ("exact", "dense"):
            flat = v.transpose(1, 2).contiguous().view(2 * t, self.n)
            if path == "exact":
                field = (flat @ self.a.T).view(t, 2, -1)
            else:
                grid = (flat @ self.dense).view(t, 2, self.size, self.size)
                field = self._transform(grid).flatten(2).contiguous()
        else:
            raise ValueError(path)
        raw = self._reduce(field, frames, False, path == "exact")
        diag = self._reduce(v, frames, True, False)
        if path == "exact":
            return (raw - diag.sum(1, keepdim=True)) / frames
        projected = diag.transpose(1, 2).reshape(w * 4, self.n) @ self.auto.T
        return (raw * self.corr - projected.view(w, 4, -1).transpose(1, 2)) / frames

    def image(self, voltage, frames, path="exact", group=None):
        v = np.ascontiguousarray(voltage, dtype=np.complex64)
        if v.ndim != 3 or not np.isfinite(v.view(np.float32)).all():
            raise ValueError("expected finite voltage[T,N,2]")
        with torch.cuda.device(self.device):
            result = (
                self.compute(
                    torch.as_tensor(v, device=self.device), frames, path, group
                )
                .cpu()
                .numpy()
            )
            if not np.isfinite(result).all():
                raise ValueError("nonfinite image")
            return result
