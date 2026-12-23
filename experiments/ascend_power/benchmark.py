"""Randomized single-image wall-clock from host voltages to all four host planes."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from device import load, configure, SeparableReader, MomentImager
from field_compute import CorrelationImager, SplitFXImager, _sum, _feeds, _map, _Imager
from field_kernel import exact_field


class Direct(_Imager):
    """Block over time. Exact steering is unit modulus, so autos are independent of p."""

    needs_auto = False

    def __init__(self, f, device):
        super().__init__(f, device)
        self.a = self._tensor(_map(f.T, False))

    def compute(self, raw):
        power = None
        for block in raw.split(256):
            z = (_feeds(block) @ self.a).view(2, len(block), 2, self.p)
            q = z.permute(0, 2, 1, 3).contiguous().view(4, len(block), self.p)
            b = _sum(*q.unbind())
            power = b if power is None else power + b
        v = raw.permute(2, 3, 0, 1).contiguous().view(4, len(raw), self.n)
        return (power - _sum(*v.unbind()).sum(0)) / len(raw)


def relative(y, x):
    return float(np.max(np.linalg.norm(y - x, axis=0) / np.linalg.norm(x, axis=0)))


def benchmark(data, out, device, repeats, seed):
    info = configure(device)
    out.mkdir(parents=True, exist_ok=True)
    info.update(
        device=device,
        torch=torch.__version__,
        numpy=np.__version__,
        repeats=repeats,
        seed=seed,
    )
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    rng = np.random.default_rng(seed)
    rows = []
    for size in (256, 512):
        ap, x, v, _ = load(data, "first", size)
        bank = SeparableReader(ap, size, [5], device)
        f = exact_field(x, bank.lm)
        direct = Direct(f, device)
        fx = CorrelationImager(f, device)
        split = SplitFXImager(f, device)
        weights = -np.expm1(-np.sum((x[:, None] - x) ** 2, axis=2) / 50)
        high = fx._tensor(weights)
        uniform = fx.mask
        with ExitStack() as stack:
            ops = {
                k: stack.enter_context(MomentImager(ap, x[:, 2], device, k))
                for k in ("matrix", "fft")
            }

            def run(method, voltage):
                op, task = method.split("/")
                if op == "direct":
                    return direct.image(voltage)
                if op in ("fx", "split"):
                    c = fx if op == "fx" else split
                    c.mask = uniform if task == "uniform" else high
                    return c.image(voltage)
                order = {
                    "uniform": 0,
                    "window": 0,
                    "first": 1,
                    "second": 2,
                    "difference": "difference",
                }[task]
                moments = ops[op].accumulate(voltage, order)
                return bank.image(moments, None if task == "uniform" else 5)

            names = [
                "direct/uniform",
                "fx/uniform",
                "split/uniform",
                "fx/high",
                "split/high",
                "fft/uniform",
                "fft/second",
            ] + [
                "matrix/" + k
                for k in ("uniform", "window", "first", "difference", "second")
            ]
            for n in (32, 128, 256, 512, 1024, 2048):
                voltage = v[:n]
                for _ in range(2):
                    warm = {method: run(method, voltage) for method in names}
                accuracy = {}
                for k, y in warm.items():
                    base = "uniform" if k.endswith("uniform") else "high"
                    accuracy[k] = relative(
                        y.astype(float), warm["fx/" + base].astype(float)
                    )
                    if not np.isfinite(y).all() or accuracy[k] > 0.03:
                        raise ArithmeticError((k, accuracy[k]))
                    if (k.startswith("split") or k.startswith("direct")) and accuracy[
                        k
                    ] > 1e-4:
                        raise ArithmeticError((k, accuracy[k]))
                for a, b in [
                    ("matrix/first", "matrix/difference"),
                    ("matrix/second", "fft/second"),
                    ("matrix/uniform", "fft/uniform"),
                ]:
                    if relative(warm[a], warm[b]) > 1e-4:
                        raise ArithmeticError((a, b))
                for iteration in range(repeats):
                    for position, k in enumerate(rng.permutation(names)):
                        t = time.perf_counter_ns()
                        y = run(k, voltage)
                        dt = (time.perf_counter_ns() - t) / 1e6
                        repeat_error = relative(y, warm[k])
                        if not np.isfinite(repeat_error) or repeat_error > 1e-4:
                            raise ArithmeticError((k, repeat_error))
                        rows.append(
                            dict(
                                size=size,
                                n=n,
                                method=k,
                                iteration=iteration,
                                position=position,
                                ms=dt,
                                worst_vs_fx=accuracy[k],
                                repeat_error=repeat_error,
                            )
                        )
                with (out / "samples.csv").open("w", newline="") as fp:
                    writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
                print(
                    size,
                    n,
                    [
                        round(
                            float(
                                np.median(
                                    [
                                        r["ms"]
                                        for r in rows
                                        if r["size"] == size
                                        and r["n"] == n
                                        and r["method"] == k
                                    ]
                                )
                            ),
                            3,
                        )
                        for k in names
                    ],
                    flush=True,
                )
        del run, f
        ops, fx, split, direct, bank = None, None, None, None, None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--seed", type=int, default=223910)
    benchmark(**vars(p.parse_args()))
