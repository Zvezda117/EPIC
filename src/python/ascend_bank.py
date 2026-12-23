"""Multiple Gaussian high-pass images per integration, on CPU or Ascend."""

import numpy as np
import torch

from ascend_power import L, SeparableReader
from field_compute import _Imager


def _scales(sigmas):
    values = tuple(float(s) for s in sigmas)
    if not values or not all(np.isfinite(s) and s > 0 for s in values):
        raise ValueError("need finite positive scales")
    return values


def output(a):
    result = a.contiguous().cpu().numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError("non-finite output")
    return result


class ScaleBank(SeparableReader):
    """Read an integrated [order+1,4,128,128] tensor at multiple physical scales.

    The first interpolation is shared across all scales. The remaining
    separable operators are applied in a batch indexed by scale.
    """

    def __init__(self, ap, size, sigmas, device, *, omit_curvature=()):
        self.scales = _scales(sigmas)
        super().__init__(ap, size, self.scales, device)
        self.filters = torch.stack([self.maps[s] for s in self.scales])
        self.alpha = torch.tensor(
            [0.5 / s**2 for s in self.scales], device=device, dtype=torch.float32
        )[:, None, None, None]
        self.curvature = (2 * np.pi**2) * self.d.square()
        self.cross = (4 * np.pi**2) * self.d
        disabled = set(omit_curvature)
        if not disabled.issubset(self.scales):
            raise ValueError("curvature mask specifies a missing scale")
        self.partial = None
        if disabled:
            mask = torch.tensor(
                [float(s not in disabled) for s in self.scales],
                device=device,
                dtype=torch.float32,
            )[:, None, None, None]
            # Statically fold the per-scale policy into the polynomial coefficients.
            self.partial = (
                self.alpha + mask * self.curvature,
                mask * self.cross,
                -2 * np.pi**2 * mask,
            )

    def _project_many(self, patches):
        n, size = len(self.scales), self.size
        # Each filter acts on every row of every plane within its scale.
        q = torch.bmm(patches.reshape(n, -1, L), self.filters.transpose(1, 2))
        q = q.view(n, -1, L, size).transpose(2, 3).reshape(n, -1, L)
        q = torch.bmm(q, self.filters.transpose(1, 2))
        q = q.view(n, -1, size, size).transpose(2, 3).flatten(2)
        return q.index_select(2, self.index).view(n, -1, 4, len(self.lm))

    def read_many(self, moments, *, vertical_only=False):
        if (
            moments.ndim != 4
            or moments.shape[1:] != (4, L, L)
            or len(moments) not in (1, 2, 3)
        ):
            raise ValueError("expected one to three integral moments with four planes")
        if vertical_only and len(moments) != 3:
            raise ValueError("vertical-only correction needs the second moment")
        u = moments[0]
        raw = self.project(u)[0]
        normalized = moments * self.inv
        p0 = normalized[0]
        if len(moments) >= 2:
            h = normalized[1]
            p0 = p0 - self.d * h
        n = len(self.scales)

        def repeat(z):
            return z[None].expand(n, -1, -1, -1)

        if len(moments) < 3:
            plans = [repeat(p0)]
            if len(moments) == 2:
                plans.append(repeat(h))
        else:
            j = normalized[2]
            if vertical_only:
                plans = [p0 - self.alpha * j, repeat(h)]
            elif self.partial is not None:
                a, b, c = self.partial
                plans = [p0 - a * j, h + b * j, c * j]
            else:
                plans = [
                    p0 - (self.alpha + self.curvature) * j,
                    repeat(h + self.cross * j),
                    repeat((-2 * np.pi**2) * j),
                ]
        low = self._project_many(torch.stack(plans, dim=1))
        result = low[:, -1]
        for i in reversed(range(len(plans) - 1)):
            result = low[:, i] + self.p * result
        return ((raw - self.gain * result) * self.c2).transpose(1, 2)

    def images(self, moments, *, vertical_only=False):
        return output(self.read_many(moments, vertical_only=vertical_only))


class SharedFX(_Imager):
    """Exact 3D reference. Form XX, YY, XY once and apply each physical mask.

    'gram' forms the 4N real Gram; 'split' uses separate correlation
    products. With both methods the exact projection is common to all
    weights. Return [scale,pixel,XX/YY/ReXY/ImXY].
    """

    needs_auto = False

    def __init__(self, response, xyz, sigmas, device):
        super().__init__(response, device)
        xyz = np.asarray(xyz, float)
        if xyz.shape != (self.n, 3) or not np.isfinite(xyz).all():
            raise ValueError("expected [antenna,3] physical coordinates")
        self.scales = _scales(sigmas)
        dist2 = ((xyz[:, None, :] - xyz[None, :, :]) ** 2).sum(2)
        self.weights = self._tensor(
            np.stack([-np.expm1(-dist2 / (2 * s * s)) for s in self.scales])
        )
        self.a = self._tensor(np.concatenate((response.real, response.imag), axis=1))
        self.ar, self.ai = self.a.view(self.p, 2, 1, self.n).unbind(1)

    def correlate(self, raw, mode):
        n = self.n
        if mode == "gram":
            t = raw.permute(0, 2, 3, 1).contiguous().view(len(raw), 4 * n)
            g = (t.T @ t).view(4, n, 4, n)
            r, i = [], []
            for a, b in ((0, 0), (2, 2), (0, 2)):
                r.append(g[a, :, b] + g[a + 1, :, b + 1])
                i.append(g[a + 1, :, b] - g[a, :, b + 1])
        elif mode == "split":
            xr, xi, yr, yi = (
                raw.permute(2, 3, 0, 1).contiguous().view(4, len(raw), n).unbind()
            )
            x, y = torch.cat((xr, xi)), torch.cat((yr, yi))
            ix, iy = torch.cat((xi, -xr)), torch.cat((yi, -yr))
            r = [x.T @ x, y.T @ y, x.T @ y]
            i = [ix.T @ x, iy.T @ y, ix.T @ y]
        else:
            raise ValueError("unknown correlation mode")
        return torch.stack(r + i, dim=1)

    def project_weight(self, cov, w):
        z = (cov * w[:, None, :]).view(self.n, 6 * self.n)
        r, i = z.chunk(2, dim=1)
        matrix = torch.cat([z, torch.cat([-i, r], 1)], 0)
        zr, zi = (self.a @ matrix).view(self.p, 2, 3, self.n).unbind(1)
        re = (zr * self.ar + zi * self.ai).sum(2)
        im = (zi[:, 2:] * self.ar - zr[:, 2:] * self.ai).sum(2)
        return torch.cat((re, im), dim=1)

    def compute(self, raw, mode="gram"):
        cov = self.correlate(raw, mode)
        return torch.stack(
            [self.project_weight(cov, w) for w in self.weights.unbind()]
        ) / len(raw)

    def images(self, v, mode="gram"):
        return output(self.compute(self.upload(v), mode))
