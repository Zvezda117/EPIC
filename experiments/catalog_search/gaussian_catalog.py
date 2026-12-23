"""Compare physical high-pass weights on the fixed five-source scenes, CPU only."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from catalog_study import (
    HERE,
    NAMES,
    SCENES,
    SEED,
    SCORES,
    WEIGHTS,
    BUDGETS,
    Field,
    draw,
    exact_field,
    load,
    moments,
    nearest,
    save_csv,
    separation,
    sha,
    summarize,
)

sys.path.insert(0, str(HERE.parent / "power_domain"))
from physical_weights import geometry_weights

EXTRA = ("gauss5", "gauss5_z4", "gauss5_z8")
METHODS = WEIGHTS + EXTRA


def weighted_scenes(xyz, v, src, powers, sun, rng, ch):
    """Return the weighted strict upper triangles, summed over hands.

    The two hand masks are applied after the geometric decomposition, as in
    physical_study. For each hand keep the same point-source gain as full.
    """
    geom = {k: w for k, _, _, w, _ in geometry_weights(xyz)}
    weights = np.stack([geom[k] for k in ("uniform", "quadrants") + EXTRA])
    i, j = np.triu_indices(len(xyz), 1)
    w = weights[:, i, j]
    incident = exact_field(xyz, src.reshape(-1, 2)).conj().reshape(*powers.shape, -1)
    incident *= np.sqrt(powers)[..., None]
    out = np.zeros((len(weights), len(src) + 1, len(i)), complex)
    total = 0
    for hand in range(2):
        c, u, q = moments(v[:, :, hand], powers.shape, rng(3 + 2 * ch + hand))
        valid = np.diag(c).real > 0
        n = int(valid.sum())
        pairs = n * (n - 1)
        total += pairs
        b = incident * valid
        d = u + 0.5 * q.swapaxes(1, 2) @ b
        corr = np.empty((len(src) + 1, len(xyz), len(xyz)), complex)
        corr[0] = c
        term = b.swapaxes(1, 2) @ d.conj()
        corr[1:] = c + term + term.conj().swapaxes(1, 2)
        upper = corr[:, i, j]
        if sun is not None:
            z = exact_field(xyz, sun[None])[0].conj() * valid
            psf = z[i] * z[j].conj()
            alpha = np.maximum(0.0, 2 * (upper @ psf.conj()).real / pairs)
            upper -= alpha[:, None] * psf
        retained = 2 * w[:, valid[i] & valid[j]].sum(1)
        if np.any(retained <= 0):
            raise ValueError("empty pair weights")
        out += upper[None] * (w * (pairs / retained)[:, None])[:, None]
    return 2 * out / total


def images(grid, src, powers, channels, sun, rng):
    """Dense exact projection for all weights. Reuse one tile across scenes."""
    result = np.zeros((len(METHODS), len(src) + 1, len(grid.lm)))
    for ch, (xyz, v) in enumerate(channels):
        upper = weighted_scenes(xyz, v, src, powers, sun, rng, ch)
        i, j = np.triu_indices(len(xyz), 1)
        # Re(a_i conj(a_j) C_ij) is a real dot product with conj(C_ij).
        pairs = upper.conj().view(np.float64).reshape(-1, 2 * len(i))
        a = exact_field(xyz, grid.lm)
        for start in range(0, len(a), 256):
            part = a[start : start + 256]
            by_antenna = part.T.copy()
            steering = (by_antenna[i] * by_antenna[j].conj()).T.copy()
            block = pairs @ steering.view(np.float64).T
            result[:, :, start : start + len(part)] += block.reshape(
                *result.shape[:2], -1
            )
    return result / len(channels)


def check_example(grid, channel, src, powers, sun, rng, im):
    """Independent direct AAVS2 scene 2 replay, with dense antenna products."""
    xyz, v = channel
    geom = {k: w for k, _, _, w, _ in geometry_weights(xyz)}
    field = exact_field(xyz, grid.lm)
    source = exact_field(xyz, src[2]).conj()
    beam = exact_field(xyz, sun[None])[0]
    check = np.zeros_like(im[:, 3])
    total = 0
    for hand in range(2):
        x = v[:, :, hand].astype(complex)
        used = np.any(x != 0, axis=0)
        n = int(used.sum())
        pairs = n * (n - 1)
        total += pairs
        g = rng(3 + hand).standard_normal((len(v), *powers.shape, 2))
        s = (g[:, 2, :, 0] + 1j * g[:, 2, :, 1]) / np.sqrt(2)
        y = x + ((s * np.sqrt(powers[2])) @ source) * used
        alpha = max(
            0.0, np.mean(abs(y @ beam) ** 2 - np.sum(abs(y) ** 2, axis=1)) / pairs
        )
        z = beam.conj() * used
        c = y.T @ y.conj() / len(v) - alpha * np.outer(z, z.conj())
        for j, label in enumerate(("uniform", "quadrants") + EXTRA):
            w = geom[label]
            mat = (w * c) * (pairs / w[np.ix_(used, used)].sum())
            check[j] += ((field @ mat) * field.conj()).real.sum(1)
    error = np.linalg.norm(check / total - im[:, 3], axis=1) / np.linalg.norm(
        im[:, 3], axis=1
    )
    if not np.all(error < 1e-11):
        raise ValueError("direct voltage mismatch", error)
    print("AAVS2 scene 2 relative L2", error, flush=True)


def compare(name, levels, old, ranks, rng):
    """Compare each new local ranking against the two controls and exact filter."""
    sample = rng.integers(0, len(levels), (4000, len(levels)))
    denom = (~old).sum(1)[sample].sum(1)
    for k in BUDGETS:
        hits = {
            key: ((r > 0) & (r <= k) & ~old).astype(int) for key, r in ranks.items()
        }
        for w in EXTRA:
            for other in WEIGHTS + ("gauss5",):
                if w == other:
                    continue
                diff = hits[w, "local"] - hits[other, "local"]
                boot = diff.sum(1)[sample].sum(1) / denom
                lo, hi = np.quantile(boot, [0.025, 0.975])
                yield dict(
                    snapshot=name,
                    weight=w,
                    reference=other,
                    score="local",
                    k=k,
                    eligible=(~old).sum(),
                    gain=(diff > 0).sum(),
                    loss=(diff < 0).sum(),
                    delta=diff.sum() / (~old).sum(),
                    lo=lo,
                    hi=hi,
                )


def process(name, number, channels, avoid, scale, original):
    def rng(stream):
        return np.random.default_rng([SEED, number, stream])

    grid = Field(avoid)
    src, levels = draw(avoid, SCENES, rng(0))
    sun = avoid[0] if name in ("EDA2", "AAVS2") else None
    im = images(grid, src, levels * scale, channels, sun, rng)
    if not np.isfinite(im).all():
        raise ValueError("non-finite image")
    np.testing.assert_allclose(grid.scale(im[0, 0], rng(1)), scale, rtol=1e-10, atol=0)
    if name == "AAVS2":
        check_example(grid, channels[0], src, levels * scale, sun, rng, im)
    catalogs = {}
    for w, maps in zip(METHODS, im):
        peaks = [grid.rank(img) for img in maps]
        for score in SCORES:
            catalogs[w, score] = [entry[score] for entry in peaks]
    idx = np.array([[p["ix"] for p in series] for series in catalogs.values()])
    if idx.shape != (len(METHODS) * len(SCORES), SCENES + 1, max(BUDGETS)):
        raise ValueError("unexpected candidate count")
    values = np.array([[p["score"] for p in series] for series in catalogs.values()])
    # Compare the entire original ranking including the 10 un-injected positions.
    original = [x for x in original if x["snapshot"] == name]
    shape = (len(WEIGHTS) * len(SCORES), SCENES + 1, max(BUDGETS))
    ref = np.array([int(r["ix"]) for r in original]).reshape(shape)
    np.testing.assert_array_equal(idx[: len(ref)], ref)
    ref_scores = np.array([float(r["value"]) for r in original]).reshape(shape)
    np.testing.assert_allclose(values[: len(ref)], ref_scores, rtol=1e-9, atol=1e-11)

    near = separation(src[:, :, None, :], grid.lm[idx[:, 0].ravel()]) < 1.5
    old = near[:, :, : ref.shape[0] * max(BUDGETS)].any(-1)
    union = near.any(-1)
    ranks, prior = {}, {}
    baseline = []
    for key, loc, vals in zip(catalogs, idx, values):
        w, score = key
        r = ranks[key] = np.zeros(levels.shape, int)
        repeat = prior[key] = np.zeros((SCENES, max(BUDGETS)), int)
        for scene, ix in enumerate(loc[1:]):
            pos = grid.lm[ix]
            ids, _ = nearest(pos, src[scene])
            orig, _ = nearest(pos, grid.lm[loc[0]])
            repeat[scene] = orig + 1
            linked = np.flatnonzero(ids >= 0)
            r[scene, ids[linked]] = linked + 1
        for p, ix in enumerate(loc[0]):
            baseline.append(
                dict(
                    snapshot=name,
                    weight=w,
                    score=score,
                    rank=p + 1,
                    ix=ix,
                    value=vals[0, p],
                    height_over_S=im[METHODS.index(w), 0, ix] / scale,
                )
            )
    truth = []
    for s, j in np.ndindex(levels.shape):
        truth.append(
            dict(
                snapshot=name,
                scene=s,
                source=j,
                l=src[s, j, 0],
                m=src[s, j, 1],
                level=levels[s, j],
                eligible=int(not union[s, j]),
                original=int(not old[s, j]),
                **{f"{w}_{score}": r[s, j] for (w, score), r in ranks.items()},
            )
        )
    summary, levels_table, _ = summarize(name, levels, union, ranks, prior, rng(2))
    controls, _, _ = summarize(name, levels, old, ranks, prior, rng(2))
    for x, y in zip(summary, controls):
        x.update(original_eligible=y["eligible"], original_recovered=y["recovered"])
    tables = dict(
        summary=summary,
        levels=levels_table,
        truth=truth,
        baseline=baseline,
        paired=list(compare(name, levels, union, ranks, rng(2))),
    )
    return tables, idx, values


def run(root, base, out):
    meta = json.loads((base / "catalog.json").read_text())
    if (meta["seed"], meta["scenes"]) != (SEED, SCENES):
        raise ValueError("incompatible catalog")
    source = base / "catalog_peaks.csv"
    if sha(source) != meta["outputs"][source.name]:
        raise ValueError("changed catalog peaks")
    with source.open() as f:
        original = list(csv.DictReader(f))
    totals = {}
    outputs = {}
    for number, name in enumerate(NAMES):
        t, avoid, channels = load(root, name)
        ref = meta["snapshots"][name]
        np.testing.assert_allclose(t, ref["utc"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(avoid, ref["masks"], rtol=0, atol=1e-10)
        tables, idx, values = process(
            name, number, channels, avoid, ref["scale"], original
        )
        for tag, rows in tables.items():
            totals.setdefault(tag, []).extend(rows)
        outputs[name] = (idx, values)
        print(
            name,
            [
                (r["weight"], r["eligible"], r["recovered"], r["original_recovered"])
                for r in tables["summary"]
                if r["score"] == "local" and r["k"] == 5
            ],
            flush=True,
        )
        del channels
    out.mkdir(parents=True, exist_ok=True)
    for tag, rows in totals.items():
        save_csv(out / f"gaussian_{tag}.csv", rows)
    shape = (len(NAMES), len(METHODS), len(SCORES), SCENES + 1, max(BUDGETS))
    ids, values = (np.stack(a).reshape(shape) for a in zip(*outputs.values()))
    np.savez_compressed(
        out / "gaussian_peaks.npz",
        ix=ids,
        value=values,
        snapshots=NAMES,
        weights=METHODS,
        scores=SCORES,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.root, args.base, args.out)
