"""Time the optional height correction for all four coherency planes."""

import argparse, time
from pathlib import Path
import numpy as np
from fx_trial import FX
from density import (
    inputs,
    configure,
    Accumulator,
    Reader,
    transferred,
    CAP,
    save_csv,
    compare,
    directions,
    tangent,
)
from north import zenith
from height import HeightBank


def cost(data, out, device):
    configure(device)
    repro = []
    times = []
    rng = np.random.default_rng(69251)
    for name in ["AAVS2", "EDA2", "LWA1"]:
        x, v, r, raw = inputs(data / "archive-search", data / "sky", name)
        for size in [256, 512]:
            lm, idx = directions(size, np.sqrt(0.125) / np.sin(np.deg2rad(r)), r)
            pos, xy, radius = (x, lm, r) if raw is None else tangent(x, lm)
            u = v if raw is None else zenith(raw, pos)
            ap = transferred(pos, radius, budget=CAP)
            acc = Accumulator(ap, device)
            fx = FX(x, lm, device)
            bank = HeightBank(
                acc, Reader(ap, xy, size, idx if raw is None else None, device), xy, [5]
            )
            positive = (1 + 1j * np.pi * pos[:, 2, None]).astype("c8")
            negative = positive.conj()

            def run(mode, n):
                if mode == "fx":
                    z = np.ascontiguousarray(v[:n], dtype="c8")
                    if not np.isfinite(z).all():
                        raise ValueError("input")
                    y = fx(z, "high")
                else:
                    z = u[:n]
                    y = bank(acc(z))
                    if mode == "height":
                        h = acc(z * positive) - acc(z * negative)
                        y += bank.correction(h)
                host = y[0].cpu().numpy()
                if not np.isfinite(host).all():
                    raise ValueError("output")
                return host

            for n in [32, 256, 2048]:
                modes = ["fx", "lag", "height"]
                for _ in range(2):
                    outputs = {k: run(k, n) for k in modes}
                spool = {k: [] for k in modes}
                for i in range(9):
                    for k in rng.permutation(modes):
                        t = time.perf_counter()
                        run(k, n)
                        ms = (time.perf_counter() - t) * 1000
                        spool[k].append(ms)
                        times.append(
                            dict(
                                station=name, size=size, n=n, method=k, repeat=i, ms=ms
                            )
                        )
                for k in modes:
                    avg, worst = compare(outputs[k], outputs["fx"])
                    repro.append(
                        dict(
                            station=name,
                            size=size,
                            n=n,
                            method=k,
                            ms=np.median(spool[k]),
                            mean_error=avg,
                            worst=worst,
                        )
                    )
            print(
                name,
                size,
                [(k, round(np.median(z), 3)) for k, z in spool.items()],
                flush=True,
            )
            del fx
    save_csv(out / "height_cost.csv", repro)
    save_csv(out / "height_samples.csv", times)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    cost(a.root, a.out, a.device)
