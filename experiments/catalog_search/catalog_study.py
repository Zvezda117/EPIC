"""Wide-field catalogs with a fixed review budget on three real arrays (CPU)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from peak_search import (
    HERE,
    Field,
    WEIGHTS,
    SCORES,
    BUDGETS,
    LEVELS,
    draw,
    moments,
    dirty,
    project,
    separation,
)

sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from acquire import sha
from eda import recorded
from sky import targets, eda_input, aav_input, exact_field, save_csv

NAMES = ("EDA2", "AAVS2", "LWA1-120", "LWA1-1800", "LWA1-3540")
SCENES = 64
SEED = 20261224


def load(root, name):
    if name == "EDA2":
        xyz, _, t, g = eda_input(root / "sky")
        v, utc = recorded(root / "sky")
        if t != utc:
            raise ValueError("timestamp mismatch")
        np.multiply(v, g, out=v)
        return t, targets(t)[0][None], [(xyz, v)]
    if name == "AAVS2":
        xyz, _, t, v, _ = aav_input(root / "sky")
        return t, targets(t)[0][None], [(xyz, v)]
    import north

    sec = int(name.split("-")[-1])
    info, samples = north.channels(root / "archive-search" / f"lwa_{sec}.tbn", sec)
    channels = []
    for band, x in zip(north.BANDS, samples):
        xyz = north.coords(info["enu"], info["hz"][band])
        channels.append((xyz, north.zenith(x, xyz)))
    return info["utc"], north.targets(info["utc"]), channels


def image_stack(grid, src, levels, channels, sun, rng):
    """Precompute real background units. Reuse every wave in both weights."""
    inputs = []
    bg = np.zeros(len(grid.lm))
    for ch, (xyz, v) in enumerate(channels):
        lm = grid.lm if sun is None else np.vstack([grid.lm, sun])
        a = exact_field(xyz, lm)
        incident = (
            exact_field(xyz, src.reshape(-1, 2)).conj().reshape(*levels.shape, -1)
        )
        east, north = (xyz[:, :2] - xyz[:, :2].mean(0)).T
        tags = (east >= 0).astype(int) + 2 * (north >= 0)
        c0, u0, q0 = moments(v[:, :, 0], levels.shape, rng(3 + 2 * ch))
        c1, u1, q1 = moments(v[:, :, 1], levels.shape, rng(4 + 2 * ch))
        count = np.array([(np.diag(c).real > 0).sum() for c in (c0, c1)])
        denom = int((count * (count - 1)).sum()) * len(channels)
        for c, u, q in [(c0, u0, q0), (c1, u1, q1)]:
            valid = np.diag(c).real > 0
            image = dirty(c, a)
            if sun is not None:
                n = valid.sum()
                alpha = max(0.0, image[-1]) / (n * (n - 1))
                image = image[:-1] - alpha * (
                    abs(a[:-1] @ (valid * a[-1].conj())) ** 2 - n
                )
            bg += image / denom
            inputs.append((c, u, q, incident * valid, a, tags, denom))
    scale = grid.scale(bg, rng(1))
    images = np.zeros((2, len(src) + 1, len(grid.lm)))
    for c, u, q, b, a, tags, denom in inputs:
        b = b * np.sqrt(levels * scale)[:, :, None]
        images += project(c, u, q, b, a, tags, sun is not None) / denom
    np.testing.assert_allclose(images[0, 0], bg, rtol=1e-10, atol=scale * 1.0e-10)
    return images, scale


def nearest(pos, targets):
    """At 3-degree peak spacing and 6-degree truth spacing the match is unique."""
    distance = separation(pos[:, None, :], targets)
    ids = distance.argmin(1)
    offsets = distance.min(1)
    ids[offsets >= 1.5] = -1
    linked = ids[ids >= 0]
    if len(np.unique(linked)) != len(linked):
        raise ValueError("multiple candidates assigned to a single target")
    return ids, offsets


def summarize(name, levels, old, rank, repeated, rng):
    summary = []
    by_level = []
    paired = []
    eligible = ~old
    n = int(eligible.sum())
    scenes = len(levels)
    sample = rng.integers(0, scenes, (4000, scenes))
    denom = eligible.sum(1)[sample].sum(1)
    for k in BUDGETS:
        hits = {key: (r > 0) & (r <= k) for key, r in rank.items()}
        for (weight, score), matched in hits.items():
            tag = dict(snapshot=name, weight=weight, score=score, k=k)
            new = eligible & matched
            recovered = int(new.sum())
            coincident = int((old & matched).sum())
            ref = repeated[weight, score][:, :k]
            preexisting = (ref > 0) & (ref <= k)
            frame, source = np.nonzero(matched)
            preexisting[frame, rank[weight, score][frame, source] - 1] = False
            recurrent = int(preexisting.sum())
            other = scenes * k - recovered - coincident - recurrent
            summary.append(
                dict(
                    **tag,
                    scenes=scenes,
                    eligible=n,
                    recovered=recovered,
                    rate=recovered / n,
                    candidates=scenes * k,
                    new_fraction=recovered / (scenes * k),
                    coincident=coincident,
                    recurrent=recurrent,
                    other=other,
                )
            )
            for level in LEVELS:
                use = eligible & (levels == level)
                h = int((matched & use).sum())
                m = int(use.sum())
                by_level.append(
                    dict(
                        **tag,
                        level=level,
                        eligible=m,
                        recovered=h,
                        rate=h / m if m else None,
                    )
                )

            for ref_key in dict.fromkeys(
                [("full", "height"), (weight, "height"), ("full", score)]
            ):
                if ref_key == (weight, score):
                    continue
                delta = new.astype(int) - (hits[ref_key] & eligible).astype(int)
                values = delta.sum(1)[sample].sum(1) / denom
                lo, hi = np.quantile(values, [0.025, 0.975])
                paired.append(
                    dict(
                        **tag,
                        reference="-".join(ref_key),
                        eligible=n,
                        gain=int((delta > 0).sum()),
                        loss=int((delta < 0).sum()),
                        delta=delta.sum() / n,
                        lo=lo,
                        hi=hi,
                    )
                )
    return summary, by_level, paired


def process(name, number, avoid, channels, scenes=SCENES):
    def rng(stream):
        return np.random.default_rng([SEED, number, stream])

    grid = Field(avoid)
    src, levels = draw(avoid, scenes, rng(0))
    sun = avoid[0] if name in ("EDA2", "AAVS2") else None
    images, scale = image_stack(grid, src, levels, channels, sun, rng)
    if not np.isfinite(images).all():
        raise ValueError("non-finite image")
    catalog = {}
    for i, weight in enumerate(WEIGHTS):
        catalogs = [grid.rank(x) for x in images[i]]
        for score in SCORES:
            catalog[weight, score] = [c[score] for c in catalogs]
    if any(len(c["ix"]) < max(BUDGETS) for series in catalog.values() for c in series):
        raise ValueError("fewer than ten usable peaks")
    base = np.vstack([grid.lm[c[0]["ix"]] for c in catalog.values()])
    old = separation(src[:, :, None, :], base).min(-1) < 1.5
    rank = {}
    repeated = {}
    truth = []
    peaks = []
    for (weight, score), series in catalog.items():
        label = dict(snapshot=name, weight=weight, score=score)
        reference = grid.lm[series[0]["ix"]]
        r = rank[weight, score] = np.zeros(levels.shape, int)
        prior = repeated[weight, score] = np.zeros((scenes, max(BUDGETS)), int)
        for frame, c in enumerate(series):
            j = frame - 1
            pos = grid.lm[c["ix"]]
            image = images[WEIGHTS.index(weight), frame]
            if frame:
                ids, off = nearest(pos, src[j])
                orig, _ = nearest(pos, reference)
                prior[j] = orig + 1
                for p in np.flatnonzero(ids >= 0):
                    r[j, ids[p]] = p + 1
                for m, (l, north) in enumerate(src[j]):
                    k = r[j, m]
                    truth.append(
                        dict(
                            **label,
                            scene=j,
                            source=m,
                            l=l,
                            m=north,
                            level=levels[j, m],
                            power=levels[j, m] * scale,
                            eligible=int(not old[j, m]),
                            rank=k,
                            offset=off[k - 1] if k else None,
                        )
                    )
            for p, ix in enumerate(c["ix"]):
                matched = int(ids[p]) if frame else -1
                peaks.append(
                    dict(
                        **label,
                        scene=j,
                        rank=p + 1,
                        ix=ix,
                        l=pos[p, 0],
                        m=pos[p, 1],
                        height=image[ix],
                        median=c["median"][p],
                        mad=c["mad"][p],
                        value=c["score"][p],
                        source=matched,
                        baseline_rank=int(prior[j, p]) if frame else 0,
                        eligible=int(matched >= 0 and not old[j, matched]),
                    )
                )
    summary, by_level, paired = summarize(name, levels, old, rank, repeated, rng(2))
    tables = dict(
        truth=truth, peaks=peaks, summary=summary, levels=by_level, paired=paired
    )
    meta = dict(
        scale=scale,
        directions=len(grid.lm),
        overlap=int(old.sum()),
        masks=avoid.tolist(),
        voltages=[list(v.shape) for xyz, v in channels],
    )
    example = None
    if name == "AAVS2":
        counts = np.column_stack(
            [((r > 0) & (r <= 5) & ~old).sum(1) for r in rank.values()]
        )
        gap = abs(counts - np.median(counts, axis=0)).sum(1)
        if (~old.any(1)).any():
            gap[old.any(1)] = np.inf
        s = int(gap.argmin())
        peak_ix = np.array(
            [[catalog[w, k][s + 1]["ix"] for k in SCORES] for w in WEIGHTS]
        )
        example = dict(
            scene=s,
            scale=scale,
            weights=WEIGHTS,
            scores=SCORES,
            lm=grid.lm,
            idx=grid.idx,
            avoid=avoid,
            background=images[:, 0],
            image=images[:, s + 1],
            source=src[s],
            levels=levels[s],
            eligible=~old[s],
            peak_ix=peak_ix,
            counts=counts[s].reshape(2, 3),
        )
    return tables, meta, example


def run(root, out):
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    meta = dict(
        seed=SEED,
        scenes=SCENES,
        numpy=np.__version__,
        snapshots={},
        outputs={},
        sources={
            p: sha(HERE / p)
            for p in ("peak_search.py", "catalog_study.py", "PROTOCOL.md")
        },
    )
    for number, name in enumerate(NAMES):
        t, avoid, channels = load(root, name)
        tables, snap, example = process(name, number, avoid, channels)
        meta["snapshots"][name] = dict(utc=t, **snap)
        for table, rows in tables.items():
            totals.setdefault(table, []).extend(rows)
        if example:
            np.savez_compressed(out / "catalog_example.npz", **example)
        print(
            name,
            snap,
            [
                (r["weight"], r["score"], r["recovered"])
                for r in tables["summary"]
                if r["k"] == 5
            ],
            flush=True,
        )
        del channels
    for key, rows in totals.items():
        save_csv(out / f"catalog_{key}.csv", rows)
    for key in [f"catalog_{key}.csv" for key in totals] + ["catalog_example.npz"]:
        meta["outputs"][key] = sha(out / key)
    (out / "catalog.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="data root containing sky, inputs and archive-search"
    )
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.out)
