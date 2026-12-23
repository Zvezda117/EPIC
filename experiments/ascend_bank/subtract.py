"""Compare two placements of the solar subtraction and a per-scale correction policy."""

from contextlib import ExitStack
from pathlib import Path
import argparse
import csv
import json
import numpy as np
from trial import configure, load, imager, SCALES, ScaleBank, output, measure, rel


def compare(root, out, device, seed):
    info = configure(device)
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(json.dumps(dict(info, seed=seed), indent=2) + "\n")
    rng = np.random.default_rng(seed)
    print(info, flush=True)
    with (out / "samples.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames="dataset n method rep position ms repeat_error vs_late".split(),
            lineterminator="\n",
        )
        writer.writeheader()
        for name in ("first", "tail12", "eda23"):
            with ExitStack() as stack:
                ap, x, v, b = load(root, name, 256)
                ops = {
                    k: imager(stack, ap, x, device, k == "cycle")
                    for k in ("full", "cycle")
                }
                products = {}
                for size in [256, 512] if name != "eda23" else [256]:
                    if size == 512:
                        ap, x, v, b = load(root, name, size)
                    common = ScaleBank(ap, size, SCALES, device)
                    mixed = ScaleBank(ap, size, SCALES, device, omit_curvature=[1.25])

                    def run(k, voltage):
                        op = ops["full" if k.startswith("full") else "cycle"]
                        if k.endswith("late"):
                            m = op.accumulate(voltage, 2) - op.accumulate(b[None], 2)
                        else:
                            m = op.accumulate(voltage, 2, subtract=b[None])
                        bank = mixed if k.endswith("mixed") else common
                        return output(bank.read_many(m)[:, :, :2])

                    if size == 256:
                        for kind in ops:
                            for method in ("late", "early", "mixed"):
                                k = kind + "_" + method
                                products[k] = run(k, v)
                        np.savez(out / (name + ".npz"), **products)
                        continue
                    keys = [
                        "full_late",
                        "full_early",
                        "cycle_late",
                        "cycle_early",
                        "cycle_mixed",
                    ]
                    for n in [512, len(v)] if name == "first" else [len(v)]:
                        z = v[:n]
                        for _ in range(2):
                            ref = {k: run(k, z) for k in keys}
                        error = {
                            k: rel(ref[k], ref[k.split("_")[0] + "_late"]) for k in keys
                        }
                        if (
                            not max(error[k] for k in keys if not k.endswith("mixed"))
                            < 0.0003
                        ):
                            raise ArithmeticError(error)
                        values = {k: [] for k in keys}
                        for rep in range(9):
                            for pos, k in enumerate(rng.permutation(keys)):
                                y, ms = measure(lambda: run(k, z))
                                repeat = rel(y, ref[k])
                                if not repeat < 1e-4:
                                    raise ArithmeticError(repeat)
                                values[k].append(ms)
                                writer.writerow(
                                    dict(
                                        dataset=name,
                                        n=n,
                                        method=k,
                                        rep=rep,
                                        position=pos,
                                        ms=ms,
                                        repeat_error=repeat,
                                        vs_late=error[k],
                                    )
                                )
                        print(
                            name,
                            n,
                            {
                                k: round(float(np.median(q)), 3)
                                for k, q in values.items()
                            },
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    compare(a.root, a.out, a.device, a.seed)
