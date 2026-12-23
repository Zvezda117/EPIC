"""Post-hoc geometry-only interpolation of full-minus-approximate ring residuals."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def anchors(vectors, index, step):
    """Four-neighbor inverse square interpolation on a fixed masked lattice."""
    y, x = np.divmod(index, 256)
    selected = np.flatnonzero((y % step == 0) & (x % step == 0))
    if len(selected) < 4:
        raise ValueError("too few valid anchors")
    d, j = cKDTree(vectors[selected]).query(vectors, k=4)
    w = 1 / np.maximum(d * d, 1e-30)
    w[d[:, 0] == 0] = [1, 0, 0, 0]
    return selected[j], w / w.sum(1, keepdims=True), len(selected)


def corrected(low, center, exact_anchor, ids, ring, neighbors, weights):
    """Use only the exact centers and a subset of the exact image."""
    residual = exact_anchor - low[ids]
    inner = low[ring] + np.sum(residual[neighbors] * weights, axis=1)
    mid = np.median(inner)
    mad = 1.4826 * np.median(abs(inner - mid))
    if mad <= 0:
        raise ValueError("degenerate annulus")
    return (center - mid) / mad


def measure(grid, ix, low, exact, step):
    nb, weight, count = anchors(grid.vec, grid.idx, step)
    scores = np.empty_like(ix, dtype=float)
    costs = []
    for scene, ids in enumerate(ix):
        occupied = [ids]
        for p, j in enumerate(ids):
            if j not in grid.rings:
                grid.background(low[scene], [j])
            ring = grid.rings[j]
            used, inverse = np.unique(nb[ring].ravel(), return_inverse=True)
            occupied.append(used)
            scores[scene, p] = corrected(
                low[scene],
                exact[scene, j],
                exact[scene, used],
                used,
                ring,
                inverse.reshape(-1, 4),
                weight[ring],
            )
        costs.append(len(np.unique(np.concatenate(occupied))))
    return scores, np.asarray(costs), count


def simulate(root, folder):
    from scenes import Field, NAMES

    results = {}
    for name in NAMES:
        with np.load(root / "candidates" / (name + ".npz")) as data:
            grid = Field(data["avoid"])
            images = data["images"]
            np.testing.assert_array_equal(grid.lm, data["lm"])
        with np.load(folder / (name + ".npz")) as catalog:
            for mode in ["static", "diff"] if name != "EDA23" else ["static"]:
                maps = images[:, 2:]
                if mode == "diff":
                    maps = maps - images[:, 1:2]
                for i in (2, 3):
                    ix = catalog[mode + "_ix"][i, 1:]
                    for step in (4, 8, 12):
                        scores, costs, n = measure(grid, ix, maps[i], maps[1], step)
                        key = f"{name}_{mode}_{i}_{step}"
                        results[key] = scores
                        results[key + "_cost"] = costs
                        results[key + "_lattice"] = n
        print(name, flush=True)
    np.savez_compressed(folder / "sparse.npz", **results)


def report(folder):
    from metrics import near

    table = []
    with (folder / "truth.csv").open() as f:
        truth = list(csv.DictReader(f))
    with np.load(folder / "sparse.npz") as z:
        for key in z:
            if key.endswith(("_cost", "_lattice")):
                continue
            name, mode, index, step = key.split("_")
            i = int(index)
            eligible = np.array(
                [int(r["eligible"]) for r in truth if r["background"] == name], bool
            ).reshape(-1, 5)
            with np.load(folder / (name + ".npz")) as d:
                ix = d[mode + "_ix"]
                lm = d[mode + "_lm"][i, 1:]
                src = d["src"]
                full = ix[1, 1:, :5]
                scores = d[mode + "_scores"][i, 1:]
                dense = d[mode + "_union"][i, 1:, 1]
            picked = np.argsort(-z[key], axis=1, kind="stable")[:, :5]
            sel = np.arange(len(src))[:, None]
            choose = ix[i, 1:][sel, picked]
            ring = np.argsort(-scores[..., 2], axis=1, kind="stable")[:, :5]
            n = np.sum(near(lm[sel, picked], src).any(1) & eligible)
            table.append(
                dict(
                    background=name,
                    mode=mode,
                    method=("fit8" if i == 2 else "fit16"),
                    step=int(step),
                    hits=int(n),
                    eligible=int(eligible.sum()),
                    exact_set=int(
                        (np.sort(choose, axis=1) == np.sort(full, axis=1)).all(1).sum()
                    ),
                    dense_agreement=int(
                        (np.sort(picked, axis=1) == np.sort(ring, axis=1)).all(1).sum()
                    ),
                    lattice=int(z[key + "_lattice"]),
                    points=int(z[key + "_cost"].sum()),
                    ring_points=int(dense.sum()),
                    median_centers=np.median(z[key + "_cost"]),
                )
            )
    with (folder / "sparse.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        w.writeheader()
        w.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path)
    args = p.parse_args()
    if args.root:
        simulate(args.root, args.folder)
    report(args.folder)
