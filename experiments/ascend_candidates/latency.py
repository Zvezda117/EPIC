"""Candidate-only cost including correlation of the original injected voltages."""

import argparse
import csv
from pathlib import Path
import time

import numpy as np
from scenes import (
    backgrounds,
    highpass,
    covariance,
    residual,
    exact_field,
    SEED,
    WEIGHTS,
)
from search import selected


def inputs(channels, number, levels):
    """Independent time samples, generated before timing."""
    for band, (xyz, v, _, _, sun, _) in enumerate(channels):
        waves = []
        for hand in range(2):
            rng = np.random.default_rng([SEED, number, 3 + 2 * band + hand])
            z = rng.standard_normal((len(v), *levels.shape, 2))
            waves.append((z[:, :8, :, 0] + 1j * z[:, :8, :, 1]) / np.sqrt(2))
        active = np.any(v != 0, axis=0)
        pairs = active.sum(0) * (active.sum(0) - 1)
        w = highpass(xyz, 5)
        weights = [w * p / (h @ w @ h) / pairs.sum() for p, h in zip(pairs, active.T)]
        yield xyz, v, sun, waves, active, weights


def inject(batches, src, powers):
    data = []
    for xyz, v, _, waves, active, _ in batches:
        b = exact_field(xyz, src).conj() * np.sqrt(powers)[:, None]
        y = v.astype(complex)
        for hand in (0, 1):
            y[:, :, hand] += (waves[hand] @ b) * active[:, hand]
        data.append(y)
    return data


def project(batches, voltages, lm):
    matrices = []
    for (xyz, _, sun, _, active, weights), v in zip(batches, voltages):
        m = 0.0
        for h in (0, 1):
            c = covariance(v[:, :, h])
            m += weights[h] * residual(c[None], xyz, sun, active[:, h])[0]
        matrices.append(m)
    return selected([row[0] for row in batches], matrices, lm)


def run(root, folder):
    rows = []
    for number, (name, _, channels) in enumerate(backgrounds(root)):
        if name not in ("A16", "LWA1"):
            continue
        with np.load(folder / (name + ".npz")) as d:
            src, levels = d["src"], d["levels"]
            ix = d["static_ix"][WEIGHTS.index("fit8"), 1:]
            lm = d["static_lm"][WEIGHTS.index("fit8"), 1:]
        with np.load(root / "candidates" / (name + ".npz")) as data:
            scale = data["scale"].item()
            oracle = data["images"][WEIGHTS.index("exact"), 2:]
        batches = list(inputs(channels, number, levels))
        for scene in range(8):
            sliced = [
                (*row[:3], [w[:, scene] for w in row[3]], *row[4:]) for row in batches
            ]
            v = inject(sliced, src[scene], levels[scene] * scale)
            for k in (2, 10) if scene % 2 == 0 else (10, 2):
                pos = lm[scene, :k]
                if scene == 0:
                    project(batches, v, pos)
                start = time.perf_counter_ns()
                scores = project(batches, v, pos)
                usec = (time.perf_counter_ns() - start) / 1e3
                err = np.max(abs(scores - oracle[scene, ix[scene, :k]])) / np.max(
                    abs(oracle[scene])
                )
                if not err < 1e-10:
                    raise ArithmeticError((name, scene, k, err))
                rows.append(
                    dict(
                        background=name,
                        scene=scene,
                        centers=k,
                        us=usec,
                        bytes=sum(x.nbytes for x in v),
                        max_over_peak=err,
                    )
                )
        print(name, "done", flush=True)
    with (folder / "latency.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.root, args.folder)
