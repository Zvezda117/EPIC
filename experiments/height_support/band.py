"""Hold fixed a 9x9, 55-degree station-neutral fit. Compare to archived 5x5 results."""

import csv
import json
import sys
import numpy as np
from support import get_maps
from ablation import (
    ASC,
    DATA,
    R,
    SIG,
    axis,
    direction,
    directions,
    exact_field,
    highpass,
    iterate,
    low,
    moments,
    power,
    save,
    targets,
)
from wide import off_plane
from survey import positions

sys.path.append(str(ASC / "experiments/ascend_lwa"))
from lattice import cyclic
from scipy.signal import fftconvolve


def process(name, x, good, r, lookup):
    for c in r:
        np.fill_diagonal(c, 0)
    step = np.sqrt(0.125) / R
    lm, idx = directions(256, step, 55)
    t0 = json.loads((DATA / "inputs/reference.json").read_text())["start_unix"]
    utc = t0 + (4100 * 32 + (4092 * 32 - 1) / 2) * 1.08e-6
    off = off_plane(lm, positions(lm, utc).galactic.b.deg, targets(utc)[0])
    d = direction(lm)
    D = direction(axis(step)).reshape(128, 128)
    u, f, g = get_maps(x, step, 9, "true", lm)
    a = np.zeros((64, 64))
    a[g[:, :, 1], g[:, :, 0]] = 1
    dy, dx = np.array(np.where(fftconvolve(a, a[::-1, ::-1]) > 0.5)) - 63
    cyc = cyclic(dx, dy)
    gain = (abs(u) ** 2).mean(1)
    m0 = moments(f, r, x[:, 2]) / (abs(f) ** 2).mean(1).reshape(128, 128).clip(min=1e-6)
    del f
    e = exact_field(x, lm)
    raw = np.array([power(u, c) for c in r])
    rows = []
    for s in SIG:
        w = highpass(x, s)
        n = good.sum(0)
        weights = n * (n - 1) / (good * (w @ good)).sum(0) / 2
        c = np.einsum("i,ijk->jk", weights, r)
        target = power(e, c * w)
        matched = power(u, c * w)
        m = np.einsum("i,jikl->jkl", weights, m0)
        top = weights @ raw
        base = top - gain * low(m, step, idx, s, d, D)

        def norm(y, t):
            return np.linalg.norm(y - t) / np.linalg.norm(t)

        old = lookup[name, s, "second"]
        for k, y in zip(["first", "vertical", "second"], base):
            rows.append(
                dict(
                    name=name,
                    sigma=s,
                    mode=k,
                    exact=norm(y, target),
                    kernel=norm(y, matched),
                    aperture=norm(matched, target),
                    off_exact=norm(y[off], target[off]),
                    same_pixel=int(np.argmax(y[off]) == np.argmax(target[off])),
                    old_second=old["exact"],
                    old_off_second=old["off_exact"],
                    old_vertical=lookup[name, s, "vertical"]["exact"],
                    support=len(dx),
                    length=cyc.length,
                    multiplier=cyc.multiplier,
                )
            )
    print(
        name,
        cyc.length,
        *(round(x["exact"] * 1e4, 4) for x in rows if x["mode"] == "second"),
        flush=True,
    )
    return rows


if __name__ == "__main__":
    with (ASC / "experiments/ascend_scale/results/accuracy.csv").open() as file:
        lookup = {
            (r["dataset"], float(r["sigma"]), r["method"]): r
            for r in csv.DictReader(file)
            if r["hand"] == "mean" and r["method"] in ("second", "vertical")
        }
    rows = []
    for xyz in iterate(
        [f"tail{i:02}" for i in [12] + [j for j in range(32) if j != 12]]
    ):
        rows.extend(process(*xyz, lookup))
        save("band.csv", rows)
