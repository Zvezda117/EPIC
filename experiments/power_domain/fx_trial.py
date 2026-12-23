"""CUDA covariance-first FX and field-first power integration on the same calibrated input."""

from pathlib import Path
import argparse, time
import numpy as np
import torch, triton
import triton.language as tl
from density import (
    SIZES,
    inputs,
    transferred,
    CAP,
    directions,
    tangent,
    configure,
    exact_field,
    save_csv,
    Accumulator,
    Reader,
    compare,
    reference,
    raw_covariance,
)
from lag_power import GaussianBank
from bounded_cuda import CudaImager
from imaging import padded
from physical_weights import highpass
from north import zenith
from sky import eda_input
from eda import recorded


@triton.jit
def _contract(
    Y, A, Out, D: tl.constexpr, N: tl.constexpr, C: tl.constexpr, B: tl.constexpr
):
    p = tl.program_id(0)
    k = tl.arange(0, B)
    i = 2 * (p * N + k)
    a = tl.load(A + i, k < N, 0.0)
    b = tl.load(A + i + 1, k < N, 0.0)
    j = i + 2 * C * N * D
    x = tl.load(Y + j, k < N, 0.0)
    y = tl.load(Y + j + 1, k < N, 0.0)
    tl.store(Out + 4 * p + C, tl.sum(a * x + b * y, axis=0))
    if C == 2:
        tl.store(Out + 4 * p + 3, tl.sum(a * y - b * x, axis=0))


class FX:
    """One covariance per window. Three GEMMs project the coherency at every direction."""

    def __init__(self, xyz, lm, device):
        self.device = device
        self.a = torch.as_tensor(
            exact_field(xyz, lm), device=device, dtype=torch.complex64
        )
        self.weights = [
            torch.as_tensor(highpass(xyz, s), device=device, dtype=torch.float32)
            for s in [2.5, 5]
        ]

    def project(self, r):
        p, n = self.a.shape
        y = self.a @ r
        out = torch.empty((p, 4), device=self.device, dtype=torch.float32)
        for h in range(3):
            _contract[(p,)](
                torch.view_as_real(y),
                torch.view_as_real(self.a),
                out,
                p,
                n,
                h,
                triton.next_power_of_2(n),
            )
        return out

    def __call__(self, v, job):
        # Rearrange hands once to use one BLAS operation for all cross products.
        z = torch.as_tensor(v, device=self.device).transpose(1, 2).reshape(len(v), -1)
        n = self.a.shape[1]
        cv = z.T @ z.conj()
        r = torch.stack([cv[:n, :n], cv[n:, n:], cv[:n, n:]]) / len(v)
        r.diagonal(dim1=-2, dim2=-1).zero_()
        if job == "one":
            return self.project(r)[None]
        if job == "high":
            return self.project(r * self.weights[1])[None]
        return torch.stack(
            [self.project(r)] + [self.project(r * w) for w in self.weights]
        )


def bench(data, out, device, reps=9):
    configure(device)
    rng = np.random.default_rng(65871)
    trials = []
    summary = []
    out.mkdir(exist_ok=True, parents=True)
    for name in ["EDA2", "AAVS2", "LWA1"]:
        x, v, r, raw = inputs(data / "archive-search", data / "sky", name)
        lengths = [32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
        if name == "EDA2":
            lengths += [4096, 8192, 16384]
            gain = eda_input(data / "sky")[3]
            z = recorded(data / "sky")[0][: max(lengths)].copy()
            z *= gain
            np.testing.assert_allclose(z[:2048], v, rtol=2e-6, atol=1e-6)
            v = z
        if raw is None:
            ap, u = transferred(x, r, budget=CAP), v
        else:
            pos, _, radius = tangent(x, np.zeros((1, 2)))
            ap, u = transferred(pos, radius, budget=CAP), zenith(raw, pos)
        base = transferred(x, r, budget=CAP)
        step = np.sqrt(0.125) / np.sin(np.deg2rad(r))
        acc = Accumulator(ap, device)
        for size in SIZES:
            lm, idx = directions(size, step, r)
            reader = Reader(
                ap,
                lm if raw is None else tangent(x, lm)[1],
                size,
                idx if raw is None else None,
                device,
            )
            fx = FX(x, lm, device)
            dft = CudaImager(padded(base, size), device, exact_xyz=x)
            bank = GaussianBank(acc, reader, [2.5, 5])
            high = GaussianBank(acc, reader, [5])

            def lag(z, job):
                h = acc(z)
                if job == "one":
                    return reader(h)[None]
                if job == "high":
                    return high(h)
                return bank(h, include_uniform=True)

            def run(z, f, job):
                if f is dft:
                    return dft.image(z)[None]
                z = np.ascontiguousarray(z, dtype="c8")
                if not np.isfinite(z).all():
                    raise ValueError("input")
                y = f(z, job).cpu().numpy()
                if not np.isfinite(y).all():
                    raise ValueError("output")
                return y

            for n in lengths:
                methods = {"fx": (v[:n], fx), "lag": (u[:n], lag)}
                jobs = (
                    ["one", "high", "three"]
                    if size == 256 and n in [32, 256, 2048, 16384]
                    else ["one"]
                )
                for job in jobs:
                    if job == "one":
                        methods["dft"] = (v[:n], dft)
                    else:
                        methods.pop("dft", None)
                    answers = {}
                    times = {k: [] for k in methods}
                    for k, (z, fun) in methods.items():
                        for _ in range(2):
                            answers[k] = run(z, fun, job)
                    for repeat in range(reps):
                        for k in rng.permutation(list(methods)):
                            z, fun = methods[k]
                            start = time.perf_counter()
                            run(z, fun, job)
                            ms = 1000 * (time.perf_counter() - start)
                            times[k].append(ms)
                            trials.append(
                                dict(
                                    station=name,
                                    size=size,
                                    n=n,
                                    job=job,
                                    method=k,
                                    repeat=repeat,
                                    ms=ms,
                                )
                            )
                    rel = [compare(y, a) for y, a in zip(answers["lag"], answers["fx"])]
                    error = ""
                    if job == "three" or n == 2048:
                        sample = np.linspace(0, len(lm) - 1, 211, dtype=int)
                        field = exact_field(x, lm[sample])
                        cv = raw_covariance(v[:n])
                        scales = dict(one=[None], high=[5], three=[None, 2.5, 5])[job]
                        error = max(
                            compare(
                                a[sample],
                                reference(
                                    field, cv if s is None else cv * highpass(x, s)
                                ),
                            )[1]
                            for s, a in zip(scales, answers["fx"])
                        )
                        if error > 1e-4:
                            raise ArithmeticError(error)
                    a, b = [np.median(times[k]) for k in ("fx", "lag")]
                    c = np.median(times["dft"]) if job == "one" else ""
                    summary.append(
                        dict(
                            station=name,
                            size=size,
                            n=n,
                            job=job,
                            fx_ms=a,
                            lag_ms=b,
                            dft_ms=c,
                            ratio=a / b,
                            mean_error=max(i for i, j in rel),
                            worst=max(j for i, j in rel),
                            fx_fp64=error,
                        )
                    )
                if n in [32, 2048, 16384]:
                    print(name, size, n, job, round(a, 3), round(b, 3), flush=True)
            save_csv(out / "fx_trial.csv", summary)
            save_csv(out / "fx_times.csv", trials)
            del fx, dft, methods


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    bench(a.root, a.out, a.device)
