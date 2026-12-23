"""Test compact power sampling on southern and northern real voltages."""

# ruff: noqa: E402
from pathlib import Path
import sys
import argparse
import time
import csv
from contextlib import ExitStack
import numpy as np

from device import configure, load, MomentImager, SeparableReader, Aperture

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / i) for i in ("ascend_lwa", "lwa_sky")]
import lattice


def prepare(data, root):
    import north
    from tilt import tangent

    lm, _ = north.directions(256, north.SPACING, north.RADIUS)
    meta, raw = north.channels(root / "lwa_1800.tbn", 1800)
    for ch, z in zip(north.BANDS, raw):
        xyz = north.coords(meta["enu"], meta["hz"][ch])
        local, uv, radius = tangent(xyz, lm)
        ap = north.transferred(local, radius, budget=north.CAP)
        v = north.zenith(z, local)
        np.savez(
            data / f"lwa{ch}.npz",
            v=v,
            xyz=local,
            uv=uv,
            radius=radius,
            spacing=ap.spacing,
            origins=ap.origins,
            weights=ap.weights,
            inv=ap.inverse(uv),
        )


def hybrid(data, out, device, compare=False, seed=230204):
    print(configure(device), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(seed)
    for name in ["first", "tail12", "lwa8", "lwa24"]:
        south = not name.startswith("lwa")
        if south:
            ap, x, v, _ = load(data, name, 512)
            reader = SeparableReader(ap, 512, [5], device)
        else:
            with np.load(data / (name + ".npz")) as a:
                ap = Aperture(
                    64,
                    a["spacing"].item(),
                    a["radius"].item(),
                    0.0,
                    a["origins"],
                    a["weights"],
                )
                x, v = a["xyz"], a["v"]
        square = lattice.design(ap)
        line = lattice.cyclic(square.u, square.v)
        with ExitStack() as stack:
            ops = {
                k: stack.enter_context(
                    MomentImager(
                        ap,
                        x[:, 2],
                        device,
                        "matrix",
                        block,
                        cyclic=plan,
                        decode_on_device=k.startswith("device"),
                    )
                )
                for k, plan, block in [
                    ("full", None, 160),
                    ("compact", line, 160),
                    ("full512", None, 512),
                    ("compact512", line, 512),
                    *(
                        [("device", line, 160), ("device512", line, 512)]
                        if compare
                        else []
                    ),
                ]
            }
            for order in [0, 2] if south else [0]:
                for n in [128, 512, 2048, len(v)] if name == "first" else [len(v)]:

                    def run(op):
                        m = op.accumulate(v[:n], order)
                        if south:
                            return reader.image(m, 5 if order else None)
                        return m[0].cpu().numpy()

                    for _ in range(2):
                        warm = {k: run(op) for k, op in ops.items()}
                    if not south:
                        np.savez(out / (name + ".npz"), **warm)
                    for rep in range(9):
                        for position, k in enumerate(rng.permutation(list(ops))):
                            t = time.perf_counter_ns()
                            result = run(ops[k])
                            dt = (time.perf_counter_ns() - t) / 1e6

                            def err(estimate, reference):
                                p = estimate.T if south else estimate
                                q = reference.T if south else reference

                                def norm(a):
                                    return np.linalg.norm(a.reshape(4, -1), axis=1)

                                return float(max(norm(p - q) / norm(q)))

                            delta = err(result, warm["full"])
                            repeat = err(result, warm[k])
                            if not (delta < 5e-5 and repeat < 5e-5):
                                raise ArithmeticError((k, delta, repeat))
                            rows.append(
                                dict(
                                    dataset=name,
                                    n=n,
                                    order=order,
                                    method=k,
                                    rep=rep,
                                    position=position,
                                    ms=dt,
                                    vs_full=delta,
                                    repeat_error=repeat,
                                    occupied=len(line.u),
                                    length=line.length,
                                    multiplier=line.multiplier,
                                )
                            )
                    print(
                        name,
                        n,
                        order,
                        line.length,
                        [
                            round(
                                float(
                                    np.median(
                                        [
                                            r["ms"]
                                            for r in rows[-9 * len(ops) :]
                                            if r["method"] == k
                                        ]
                                    )
                                ),
                                3,
                            )
                            for k in ops
                        ],
                        flush=True,
                    )
        with (out / "hybrid.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--seed", type=int, default=230204)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--device", default="npu:0")
    a = p.parse_args()
    if a.prepare:
        prepare(a.data, a.out)
    else:
        hybrid(a.data, a.out, a.device, a.compare, a.seed)
