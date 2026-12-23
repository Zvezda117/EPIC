"""Predict off-grid recovery from the solid-angle CDF of a CUDA background image."""

from pathlib import Path
import argparse
import numpy as np
from quad_cuda import Quadrant, configure
from weight_study import input_sets
from injection import MODES, SEED, sources, quadrants, moments, planes
from sky import save_csv, targets, exact_field, separation
from wide import CAP, transferred, off_plane
from survey import positions
from imaging import padded
from voltage_control import beam_scale
from bounded_cuda import CudaImager

LEVELS = np.array(
    [0, 0.004, 0.005, 0.006, 0.007, 0.008, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.04]
)


def forecast(lm, maps):
    keep = np.ones(len(lm), bool)
    for x in maps.values():
        keep &= separation(lm, lm[np.argmax(x)]) >= 3
    weight = 1 / np.sqrt(1 - (lm[keep] ** 2).sum(1))
    return {
        name: np.average((x.max() - x[keep])[:, None] < LEVELS, axis=0, weights=weight)
        for name, x in maps.items()
    }


def gpu(xyz, t, v, a, device):
    alpha, valid = beam_scale(v, a)
    n = valid.sum(0)
    p0 = alpha.mean()
    ap = transferred(xyz, 55, budget=CAP)
    job = CudaImager(padded(ap, 256), device)
    q = Quadrant(ap, xyz, valid, device)
    lm = job.lm
    src = valid * a.conj()[:, None]
    template = (np.sqrt(alpha) * src)[None]
    z = np.einsum("tnp,n->tp", v, a) / n
    y = v - z[:, None, :] * src
    raw = job.image(v)[:, :2]
    maps = dict(
        raw=raw,
        subtract=raw - job.image(template)[:, :2],
        null=job.image(y)[:, :2],
        quadrant=q.image(v) - q.image(template),
    )
    use = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
    scale = p0 * np.mean(n * (n - 1))
    return (
        lm[use],
        forecast(lm[use], {k: x[use].mean(1) / scale for k, x in maps.items()}),
        p0,
    )


def validate(ch, t, v, xyz, a, lm, p0, count):
    def rng(stream):
        return np.random.default_rng([SEED, 2, ch, stream])

    b = sources(t, targets(t)[0], count, rng(0))
    signals = exact_field(xyz, b).conj().T
    field = exact_field(xyz, lm)
    groups = quadrants(xyz)
    streams = []
    for i in range(2):
        c, u, q = moments(v[:, :, i], count, rng(i + 1))
        valid = c.diagonal().real > 0
        streams.append(
            planes(c, u, q, signals * valid[:, None], a, field, p0 * LEVELS, groups)
        )
    eligible = np.ones(count, bool)
    counts = []
    for j, (x, y) in enumerate(zip(*streams, strict=True)):
        hits = {}
        for name in MODES:
            p = (x[name] + y[name]).argmax(0)
            hits[name] = separation(lm[p], b) < 3
            if not j:
                eligible &= ~hits[name]
        counts.append([int(hits[m][eligible].sum()) for m in MODES])
    return np.array(counts), int(eligible.sum())


def run(root, out, device):
    configure(device)
    rows = []
    for name, ch, t, xyz, v, _ in input_sets(root):
        if name != "AAVS2-tail":
            break
        a = exact_field(xyz, targets(t)[0][None])[0]
        lm, expected, p0 = gpu(xyz, t, v, a, device)
        counts, n = validate(ch, t, v, xyz, a, lm, p0, 256)
        for j, f in enumerate(LEVELS):
            choose = np.argmax([expected[k][j] for k in MODES])
            for k, m in enumerate(MODES):
                truth = counts[j, k] / n
                rows.append(
                    dict(
                        ch=ch,
                        fraction=f,
                        method=m,
                        p0=p0,
                        eligible=n,
                        hits=counts[j, k],
                        actual=truth,
                        forecast=expected[m][j],
                        ae=abs(expected[m][j] - truth),
                        chosen=int(k == choose),
                        best=int(counts[j, k] == counts[j].max()),
                    )
                )
        print(
            ch,
            n,
            round(
                np.mean([r["ae"] for r in rows if r["ch"] == ch and r["fraction"]]), 5
            ),
            flush=True,
        )
    save_csv(out / "forecast.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.data, args.out, args.device)
