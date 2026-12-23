"""Trace two fixed competing directions in the held-out AAVS2 XX channel."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from scale_study import SCALES, geometry, ref, write


def track(root, out):
    with (
        np.load(root / "kit/data/tail12.npz") as kit,
        np.load(root / "scale/oracle/tail12.npz") as z,
    ):
        xyz, voltage = kit["xyz"], kit["v"][:, :, 0].astype(complex)
        beam = kit["model"][:, 0]
        lm, mask, offset = geometry(float(kit["t"]), float(kit["spacing"]), True)
        target = offset < 3
        pair = []
        samples = []
        for s in SCALES:
            exact = z[f"exact_{s}"][mask, 0] * z[f"gain_{s}"][0]
            ij = [np.argmax(np.where(m, exact, -np.inf)) for m in (target, ~target)]
            pair.append(ij)
            samples.append(exact[ij])
        np.testing.assert_array_equal(pair, np.tile(pair[0], (len(pair), 1)))
        points = lm[mask][pair[0]]
        np.savez_compressed(
            out / "tail12.npz",
            east_north=lm[mask],
            points=points,
            scales=SCALES,
            exact=np.stack(
                [z[f"exact_{s}"][mask, 0] * z[f"gain_{s}"][0] for s in SCALES]
            ),
        )

    r = voltage.T @ voltage.conj() / len(voltage) - np.outer(beam, beam.conj())
    valid = np.flatnonzero(np.any(voltage != 0, 0))
    u, v = np.triu_indices(len(valid), 1)
    i, j = valid[u], valid[v]
    d2 = ((xyz[i] - xyz[j]) ** 2).sum(1)
    bins = np.searchsorted([2.5**2, 5**2, 10**2], d2, side="right")
    f = ref.exact_field(xyz, points)
    value = 2 * (f[:, i] * f[:, j].conj() * r[i, j]).real

    def contrast(s):
        w = -np.expm1(-0.5 * d2 / s**2)
        return w @ (value[0] - value[1]) / w.mean()

    grid = np.geomspace(1.25, 10, 193)
    grid[::64] = SCALES
    deltas = np.array([contrast(s) for s in grid])
    crossings = np.flatnonzero(deltas[1:] * deltas[:-1] < 0)
    roots = [brentq(contrast, grid[i], grid[i + 1]) for i in crossings]
    rows = []
    for s in sorted(set(grid) | set(roots) | set(SCALES)):
        w = -np.expm1(-0.5 * d2 / s**2)
        w /= w.mean()
        a, b = value @ w
        parts = np.bincount(bins, (value[0] - value[1]) * w, minlength=4)
        np.testing.assert_allclose(a - b, parts.sum(), atol=1e-9)
        if s in SCALES:
            np.testing.assert_allclose(
                [a, b], samples[SCALES.index(s)], atol=1e-9, rtol=1e-12
            )
        rows.append(
            dict(
                sigma=s,
                anchor=int(s in SCALES),
                crossing=int(s in roots),
                target=a,
                rival=b,
                difference=a - b,
                under2p5=parts[0],
                to5=parts[1],
                to10=parts[2],
                long=parts[3],
            )
        )
    write(out / "pair.csv", rows)
    print("Fixed directions", points, "Crossings", roots)
    for row in rows:
        if row["anchor"]:
            print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    track(args.root, args.out)
