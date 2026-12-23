"""Multiscale correctness and randomized host-to-host timing on one device."""

from pathlib import Path
from contextlib import ExitStack
import csv
import json
import time
import argparse
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / x) for x in ("ascend_power", "ascend_lwa")]
from device import configure, load, MomentImager  # noqa: E402
import lattice  # noqa: E402
from ascend_bank import ScaleBank, SharedFX, output  # noqa: E402
from field_compute import CorrelationImager, SplitFXImager  # noqa: E402
from field_kernel import exact_field  # noqa: E402

SCALES = (1.25, 2.5, 5, 10)


def rel(a, b):
    # [scale, direction, plane]
    def norm(u):
        return np.einsum("spi,spi->si", u, u, dtype="float64")

    return float(np.sqrt(norm(a - b) / norm(b)).max())


def measure(fn):
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) * 1e-6


def imager(stack, ap, x, device, compact):
    plan = None
    if compact:
        square = lattice.design(ap)
        plan = lattice.cyclic(square.u, square.v)
    return stack.enter_context(
        MomentImager(
            ap,
            x[:, 2],
            device,
            "matrix",
            512 if compact else 160,
            cyclic=plan,
            decode_on_device=compact,
        )
    )


def sky(root, out, device):
    for name in ("first", "tail12", "eda23"):
        ap, x, v, b = load(root, name)
        bank = ScaleBank(ap, 256, SCALES, device)
        fx = SharedFX(exact_field(x, bank.lm), x, SCALES, device)
        arrays = {"exact": (fx.images(v) - fx.images(b[None]))[:, :, :2]}
        with ExitStack() as stack:
            for label, compact in (("full", False), ("cycle", True)):
                op = imager(stack, ap, x, device, compact)
                m = op.accumulate(v, 2) - op.accumulate(b[None], 2)
                for key, depth in (("first", 2), ("second", 3), ("vertical", 3)):
                    arrays[label + "_" + key] = bank.images(
                        m[:depth], vertical_only=key == "vertical"
                    )[:, :, :2]
        np.savez(out / (name + ".npz"), **arrays)
        print(name, arrays["exact"].shape, flush=True)


def case(root, device, name, size, scales, frames, rng, repeats, writer):
    ap, x, v, _ = load(root, name, size)
    bank = ScaleBank(ap, size, scales, device)
    f = exact_field(x, bank.lm)
    fx = SharedFX(f, x, scales, device)
    ref = CorrelationImager(f, device)
    split = SplitFXImager(f, device)
    del f
    with ExitStack() as stack:
        full = imager(stack, ap, x, device, False)
        thin = imager(stack, ap, x, device, True)
        for n in frames:
            z = v[:n]
            assert len(z) == n

            def many(op, order, vertical=False):
                return bank.images(op.accumulate(z, order), vertical_only=vertical)

            def separate(op):
                return np.stack([bank.image(op.accumulate(z, 2), s) for s in scales])

            def reuse(op):
                m = op.accumulate(z, 2)
                return output(torch.stack([bank.read(m, s) for s in scales]))

            def exact_repeat(op):
                q = []
                for w in fx.weights.unbind():
                    op.mask = w
                    q.append(op.image(z))
                return np.stack(q)

            modes = {
                "fx": lambda: fx.images(z),
                "split": lambda: fx.images(z, "split"),
                "matrix1": lambda: many(full, 1),
                "matrix2": lambda: many(full, 2),
                "cycle1": lambda: many(thin, 1),
                "cycle2": lambda: many(thin, 2),
                "vertical": lambda: many(thin, 2, True),
            }
            if len(scales) > 1:
                modes.update(
                    {
                        "loop": lambda: reuse(thin),
                        "repeat": lambda: separate(thin),
                        "fx_repeat": lambda: exact_repeat(ref),
                    }
                )
            else:
                modes.update(
                    {
                        "fx_single": lambda: exact_repeat(ref),
                        "split_single": lambda: exact_repeat(split),
                        "cycle_single": lambda: separate(thin),
                    }
                )
            # Compare to earlier independent high-pass projection in all cases.
            base = exact_repeat(ref)
            for _ in range(2):
                warm = {k: fn() for k, fn in modes.items()}
            accuracy = {k: rel(a, base) for k, a in warm.items()}
            for key, a in warm.items():
                if not np.isfinite(a).all() or not accuracy[key] < (
                    5e-5 if key.startswith(("fx", "split")) else 0.05
                ):
                    raise ArithmeticError((key, accuracy))
            eq = {}
            for a, b in [
                ("matrix1", "cycle1"),
                ("matrix2", "cycle2"),
                ("loop", "cycle2"),
                ("repeat", "cycle2"),
                ("cycle_single", "cycle2"),
            ]:
                if a in warm:
                    eq[a] = rel(warm[a], warm[b])
                    if not eq[a] < 1e-4:
                        raise ArithmeticError((a, b, eq[a]))
            times = {k: [] for k in modes}
            for rep in range(repeats):
                for pos, k in enumerate(rng.permutation(list(modes))):
                    a, dt = measure(modes[k])
                    delta = rel(a, warm[k])
                    if not delta < 5e-5:
                        raise ArithmeticError((k, delta))
                    times[k].append(dt)
                    writer.writerow(
                        dict(
                            dataset=name,
                            size=size,
                            n=n,
                            scales=len(scales),
                            method=k,
                            rep=rep,
                            position=pos,
                            ms=dt,
                            worst_vs_exact=accuracy[k],
                            repeat_error=delta,
                            vs_cycle=eq.get(k, ""),
                            samples=thin.cyclic.length,
                        )
                    )
            print(
                name,
                size,
                n,
                len(scales),
                {k: round(float(np.median(q)), 3) for k, q in times.items()},
                flush=True,
            )


def benchmark(root, out, device, seed, repeats, smoke):
    rng = np.random.default_rng(seed)
    with (out / "samples.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames="dataset size n scales method rep position ms worst_vs_exact repeat_error vs_cycle samples".split(),
            lineterminator="\n",
        )
        w.writeheader()
        if smoke:
            case(root, device, "first", 256, SCALES, [12], rng, 1, w)
            return
        for size in (256, 512):
            case(root, device, "first", size, SCALES, [128, 512, 2048], rng, repeats, w)
            f.flush()
        case(root, device, "first", 512, [5], [128, 512, 2048], rng, repeats, w)
        case(root, device, "first", 512, SCALES, [4100], rng, repeats, w)
        case(root, device, "tail12", 512, SCALES, [4092], rng, repeats, w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--seed", type=int, default=231290)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--sky", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    info = configure(a.device)
    a.out.mkdir(exist_ok=True, parents=True)
    info.update(
        device=a.device,
        torch=torch.__version__,
        numpy=np.__version__,
        seed=a.seed,
        repeats=a.repeats,
        scales=SCALES,
        sky=a.sky,
        smoke=a.smoke,
    )
    (a.out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)
    if a.sky:
        sky(a.root, a.out, a.device)
    else:
        benchmark(a.root, a.out, a.device, a.seed, a.repeats, a.smoke)
