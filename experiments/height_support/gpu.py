"""Three-field FP32 replay of the four physical high-pass maps on AAVS2 tail 12."""

import argparse, csv, time
from pathlib import Path
import numpy as np
import torch, triton
import triton.language as tl
from ablation import (
    DATA,
    RESULTS,
    iterate,
    exact_field,
    highpass,
    moments,
    axis,
    direction,
    SIG,
    power,
    ref,
    CAP,
    transferred,
    directions,
    save,
)
from support_window import fit_wide
from field_imager import configure, _packed
from bounded_cuda import _grid

DEVICE = "cuda:0"
P = 128**2


@triton.jit
def _reduce3(
    X, Out, T: tl.constexpr, PX: tl.constexpr, B: tl.constexpr, D: tl.constexpr
):
    h = tl.program_id(2)
    p = tl.program_id(0) * D + tl.arange(0, D)
    t = tl.program_id(1) * B + tl.arange(0, B)
    i = 2 * ((2 * t[:, None] + h) * PX + p[None, :])
    ok = t[:, None] < T
    k = 4 * T * PX
    a = tl.load(X + i, ok, 0.0)
    b = tl.load(X + i + 1, ok, 0.0)
    u = tl.load(X + i + k, ok, 0.0)
    v = tl.load(X + i + k + 1, ok, 0.0)
    q = tl.load(X + i + 2 * k, ok, 0.0)
    r = tl.load(X + i + 2 * k + 1, ok, 0.0)
    j = (tl.program_id(1) * 6 + h) * PX + p
    tl.store(Out + j, tl.sum(a * a + b * b, axis=0))
    tl.store(Out + j + 2 * PX, 12.566370614359172 * tl.sum(u * b - v * a, axis=0))
    tl.store(Out + j + 4 * PX, 2.0 * tl.sum(q * a + r * b - u * u - v * v, axis=0))


def tensor(x, kind="f4"):
    return torch.as_tensor(np.ascontiguousarray(x, dtype=kind), device=DEVICE)


def transfer(step, sigma):
    k = np.arange(-63, 64)
    weight = 1.0 if sigma is None else np.exp(-0.5 * (k * step / sigma) ** 2)
    return tensor(
        (
            (np.exp(2j * np.pi * np.outer(np.arange(-128, 128) / 256, k)) * weight)
            @ np.exp(-2j * np.pi * np.outer(k, np.arange(128) / 128))
        ).real
        / 128
    )


def geometry(x, good):
    step = np.sqrt(0.125) / np.sin(np.deg2rad(55))
    lm, idx = directions(256, step, 55)
    count = good.sum(0)
    filters = np.stack([highpass(x, s) for s in SIG])
    coef = np.stack(
        [0.5 * count * (count - 1) / (good * (w @ good)).sum(0) for w in filters]
    )
    return lm, idx, filters, coef


class Imager:
    def __init__(self, ap, x, good, solar):
        lm, idx, filters, coef = geometry(x, good)
        step = ap.spacing
        self.index = tensor(idx, "i8")
        self.coef = tensor(coef)
        self.z = tensor(
            np.stack([np.ones(len(x)), x[:, 2], x[:, 2] ** 2])[:, None, :, None], "c8"
        )
        f = ref.periodic(ap)
        response = abs(f) ** 2
        self.station = tensor(response.T)
        self.inv = tensor(1 / response.mean(1).clip(min=1e-6).reshape(128, 128))
        self.solar = tensor(moments(f, solar, x[:, 2]))
        self.c2 = tensor(ap.inverse(lm) ** 2)
        self.gain = tensor((abs(ap.response(lm)) ** 2).mean(1))
        self.d = tensor(direction(lm))
        self.D = tensor(direction(axis(step)).reshape(128, 128))
        self.maps = [transfer(step, s) for s in [None, *SIG]]
        row, ids, w = _packed(ap)
        y, xpos = np.divmod(row, 64)
        self.row = tensor(128 * y + xpos, "i4")
        self.ids = tensor(ids.T, "i4")
        self.w = torch.view_as_real(tensor(w.T, "c8"))
        self.hits = len(row)
        compressed = np.zeros((len(x), self.hits), complex)
        compressed[np.arange(len(x))[:, None], np.searchsorted(row, ap.cells())] = (
            ap.weights
        )
        self.dense = tensor(compressed, "c8")

    def integrate(self, v, path):
        n = v.shape[1]
        sums = []
        for part in v.split(256):
            t = len(part)
            raw = (self.z * part).view(3 * t, n, 2)
            grid = v.new_zeros((3 * t, 2, 128, 128))
            if path == "dense":
                field = raw.transpose(1, 2).contiguous().view(6 * t, n) @ self.dense
                grid.view(6 * t, P).index_copy_(1, self.row.long(), field)
            else:
                k, m = self.ids.shape
                _grid[(triton.cdiv(m, 32), triton.cdiv(3 * t, 8))](
                    torch.view_as_real(raw),
                    self.ids,
                    self.w,
                    self.row,
                    torch.view_as_real(grid),
                    3 * t,
                    n,
                    P,
                    m,
                    k,
                    8,
                    32,
                )
            y = torch.fft.ifft2(grid, norm="forward").contiguous()
            b = triton.cdiv(t, 64)
            dst = self.station.new_empty((b, 3, 2, P))
            _reduce3[(P // 32, b, 2)](torch.view_as_real(y), dst, t, P, 64, 32)
            sums.append(dst.sum(0))
        result = torch.stack(sums).sum(0)
        diag = torch.view_as_real(v).square().sum((0, 3)).T.contiguous()
        result[0] -= diag @ self.station
        return result.view(3, 2, 128, 128) / len(v) - self.solar

    def project(self, m, a):
        return (a @ m @ a.T).flatten(-2).index_select(-1, self.index)

    def read(self, m):
        # The four scales share the same three integrated images in each hand.
        top = self.project(m[0], self.maps[0]) * self.c2
        u, h, j = m * self.inv
        d = self.D
        out = []
        for s, op, w in zip(SIG, self.maps[1:], self.coef):
            terms = torch.stack(
                [
                    u - d * h - (0.5 / s**2 + 2 * np.pi**2 * d * d) * j,
                    h + 4 * np.pi**2 * d * j,
                    -2 * np.pi**2 * j,
                ]
            )
            a, b, c = self.project(terms, op)
            val = top - self.gain * (a + self.d * (b + self.d * c))
            out.append(w @ val)
        return torch.stack(out)


class FX:
    def __init__(self, x, good, solar):
        lm, _, filters, coef = geometry(x, good)
        self.a = tensor(exact_field(x, lm), "c8")
        self.solar = tensor(solar, "c8")
        self.coeff = tensor(coef, "c8")
        self.w = tensor(filters)

    def __call__(self, v):
        z = v.permute(2, 0, 1).contiguous()
        r = z.mT @ z.conj() / len(v) - self.solar
        r.diagonal(dim1=-2, dim2=-1).zero_()
        r = (self.coeff @ r.flatten(1)).view(4, len(r[0]), -1) * self.w
        return ((self.a @ r) * self.a.conj()).real.sum(-1)


def evaluate(v, op):
    if not np.isfinite(v.view("f4")).all():
        raise ValueError("invalid input")
    got = op(torch.as_tensor(v, device=DEVICE)).cpu().numpy()
    if not np.isfinite(got).all():
        raise ValueError("invalid image")
    return got


def run(rep):
    configure(DEVICE)
    _, x, good, r = next(iterate(["tail12"]))
    v = np.load(DATA / "inputs/aavs2-tail.npz")["voltage"][:, 12].copy()
    z = v.astype(complex).transpose(2, 0, 1)
    solar = z.transpose(0, 2, 1) @ z.conj() / len(v) - r
    for a in [*r, *solar]:
        np.fill_diagonal(a, 0)
    lm, idx, filters, coef = geometry(x, good)
    e = exact_field(x, lm)
    target = np.array(
        [power(e, np.einsum("i,ijk->jk", w, r) * k) for k, w in zip(filters, coef)]
    )
    del e
    jobs = {"fx": FX(x, good, solar)}
    stats = {}
    for size, ap in [(5, transferred(x, 55, budget=CAP)), (9, fit_wide(x))]:
        im = Imager(ap, x, good, solar)
        for path in ("dense", "sparse"):
            key = f"{path}{size}"
            jobs[key] = lambda v, im=im, path=path: im.read(im.integrate(v, path))
            stats[key] = (im.hits, im.ids.shape[0])
    oracle = {}
    with open(RESULTS / "band.csv") as fp:
        for row in csv.DictReader(fp):
            if row["name"] == "tail12" and row["mode"] == "second":
                for size, col in ((5, "old_second"), (9, "exact")):
                    oracle[size, float(row["sigma"])] = float(row[col])
    timings = []
    errors = []
    rng = np.random.default_rng(240216 + rep)
    stored = {}
    for j in range(-3, 9):
        for k in rng.permutation(list(jobs)):
            torch.cuda.synchronize()
            tick = time.perf_counter_ns()
            got = evaluate(v, jobs[k])
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - tick) / 1e6
            if k not in stored:
                stored[k] = got
                for i, s in enumerate(SIG):
                    l2 = np.linalg.norm(got[i] - target[i]) / np.linalg.norm(target[i])
                    want = oracle[int(k[-1]), s] if k != "fx" else 0.0
                    errors.append(
                        dict(
                            method=k,
                            sigma=s,
                            fp32=l2,
                            fp64=want,
                            occupied=stats.get(k, (0, 0))[0],
                            max_hits=stats.get(k, (0, 0))[1],
                        )
                    )
                    print(k, s, l2, want, flush=True)
                    if abs(l2 - want) > 2e-5:
                        raise ValueError(k)
            else:
                np.testing.assert_array_equal(got, stored[k])
            if j >= 0:
                timings.append(dict(rep=rep, method=k, round=j, ms=ms))
    if rep == 0:
        save("cuda_accuracy.csv", errors)
    save(f"cuda_times{rep}.csv", timings)


def summary():
    rows = []
    for rep in range(3):
        with open(RESULTS / f"cuda_times{rep}.csv") as file:
            rows.extend(csv.DictReader(file))
    for k in sorted(set(r["method"] for r in rows)):
        x = np.array(
            [
                [
                    float(r["ms"])
                    for r in rows
                    if r["method"] == k and int(r["rep"]) == i
                ]
                for i in range(3)
            ]
        )
        assert x.shape == (3, 9)
        print(k, np.median(x, axis=1), np.median(np.median(x, axis=1)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rep", choices=["0", "1", "2", "summary"])
    a = p.parse_args()
    if a.rep == "summary":
        summary()
    else:
        run(int(a.rep))
