"""Blind catalog extraction and physical center checks, no truth inputs to search."""

from pathlib import Path
import argparse
import json
import platform
import time

import numpy as np

from scenes import Field, NAMES, WEIGHTS, SEED, COUNT, FILES, HERE, digest, exact_field


def selected(xyz, matrices, lm):
    """Exact projected centers using preweighted upper triangles in square storage."""
    result = np.zeros(len(lm))
    for x, mat in zip(xyz, matrices):
        a = exact_field(x, lm)
        result += np.einsum("pi,pi->p", a @ mat, a.conj()).real
    return result / len(xyz)


def catalog(grid, images, xyz, pairs):
    """All inputs describe a single observation, including its optional reference."""
    idx = np.empty((len(WEIGHTS), len(images[0]), 10), np.int32)
    scores = np.empty((*idx.shape, 3))
    size = np.zeros((*idx.shape[:2], 2), np.int32)
    usec = np.zeros((*idx.shape[:2], 2))
    n = xyz.shape[1]
    i, j = np.triu_indices(n, 1)
    matrix = np.zeros((len(xyz), n, n), complex)
    max_delta = 0.0
    for scene in range(images.shape[1]):
        matrix[:, i, j] = pairs[:, scene]
        exact = images[WEIGHTS.index("exact"), scene]
        for m, name in enumerate(WEIGHTS):
            peaks = grid.rank(images[m, scene])["local"]
            ix = idx[m, scene] = peaks["ix"]
            if len(ix) != 10:
                raise ValueError("too few peaks")
            scores[m, scene, :, 0] = peaks["score"]
            if name not in ("fit8", "fit16"):
                scores[m, scene, :, 1:] = peaks["score"][:, None]
                continue
            # Run the two independent budgets in alternating order. Scene zero warms up.
            for b in (0, 1) if (scene + m) % 2 else (1, 0):
                k = (2, 10)[b]
                tick = time.perf_counter_ns()
                centers = selected(xyz, matrix, grid.lm[ix[:k]])
                score = (centers - peaks["median"][:k]) / peaks["mad"][:k]
                usec[m, scene, b] = (time.perf_counter_ns() - tick) / 1000
                if k == 10:
                    scores[m, scene, :, 1] = score
                delta = np.max(abs(centers - exact[ix[:k]])) / np.max(abs(exact))
                if not delta < 1e-10:
                    raise ArithmeticError("center verification", delta)
                max_delta = max(max_delta, delta)
                size[m, scene, b] = len(
                    np.unique(
                        np.concatenate([ix[:k]] + [grid.rings[p] for p in ix[:k]])
                    )
                )
            med, dev = grid.background(exact, ix)
            scores[m, scene, :, 2] = (exact[ix] - med) / dev
    if not np.isfinite(scores).all():
        raise ArithmeticError("nonfinite scores")
    return dict(
        ix=idx, lm=grid.lm[idx], scores=scores, union=size, usec=usec
    ), max_delta


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    info = dict(
        seed=SEED,
        scenes=COUNT,
        files=FILES,
        protocol=digest(HERE / "PROTOCOL.md"),
        machine=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        backgrounds={},
    )
    for name in NAMES:
        path = root / "candidates" / (name + ".npz")
        with np.load(path) as data:
            if data["protocol"].item() != info["protocol"]:
                raise ValueError("protocol changed after generating images")
            grid = Field(data["avoid"])
            np.testing.assert_array_equal(grid.lm, data["lm"])
            images = data["images"]
            xyz = data["xyz"]
            pairs = data["pairs"]
            # The zero-injection control is scored as another independent scene.
            result = {}
            delta = 0
            modes = ["static"] if name == "EDA23" else ["static", "diff"]
            keep = np.r_[0, 2 : COUNT + 2]
            for mode in modes:
                current = images[:, keep]
                triangle = pairs[:, keep]
                if mode == "diff":
                    current -= images[:, 1:2]
                    triangle -= pairs[:, 1:2]
                candidates, gap = catalog(grid, current, xyz, triangle)
                print(name, mode, "center error", gap, flush=True)
                delta = max(delta, gap)
                result.update(
                    {mode + "_" + key: value for key, value in candidates.items()}
                )
            saveto = out / (name + ".npz")
            np.savez_compressed(
                saveto, src=data["src"], levels=data["levels"], **result
            )
            info["backgrounds"][name] = dict(
                scale=float(data["scale"]),
                directions=len(grid.lm),
                bands=len(xyz),
                stands=xyz.shape[1],
                modes=modes,
                sha256=digest(saveto),
                center_over_peak=delta,
                stack_relative_max=float(data["check"].max()),
            )
    (out / "checks.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
