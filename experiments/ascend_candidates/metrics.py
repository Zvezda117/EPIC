"""Rebuild statistics using only the saved catalogs and NumPy."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


WEIGHTS = ("uniform", "exact", "fit8", "fit16")
REVIEWS = ("raw", "center", "ring")
BUDGETS = (1, 5)
MATCH = np.cos(np.deg2rad(1.5))


def sky(lm):
    lm = np.asarray(lm)
    n2 = 1 - np.sum(lm**2, -1)
    if np.any(n2 < 0) or not np.all(np.isfinite(lm)):
        raise ValueError("directions outside upper hemisphere")
    return np.concatenate((lm, np.sqrt(n2)[..., None]), -1)


def select(scores, review, k):
    """Select k items from the first 2k. No access to injection geometry."""
    if k not in BUDGETS or scores.shape[-2:] != (10, 3):
        raise ValueError("unsupported budget or catalog shape")
    choice = scores[..., : 2 * k, REVIEWS.index(review)]
    # The original ordering breaks ties. Never admit a peak outside the pool.
    return np.argsort(-choice, axis=-1, kind="stable")[..., :k]


def near(peaks, truth):
    """One-to-one matches of 3-degree-separated peaks and 6-degree-separated targets."""
    mask = (sky(peaks) @ sky(truth).swapaxes(-2, -1)) > MATCH
    if mask.sum(-1).max() > 1 or mask.sum(-2).max() > 1:
        raise ValueError("ambiguous match")
    return mask


def score_one(peaks, indices, scores, truth, eligible, full_ids, review, k):
    order = select(scores, review, k)
    rows = np.arange(len(order))[:, None]
    picked = peaks[rows, order]
    ids = indices[rows, order]
    matched = near(picked[1:], truth)
    recovered = matched.any(1)
    repeated = (sky(picked[1:]) @ sky(picked[0]).T > MATCH).any(-1)
    unmatched = ~matched.any(2)
    pool = near(peaks[1:, : 2 * k], truth).any(1)
    available = np.minimum((pool & eligible).sum(1), k)
    hits = recovered & eligible
    if np.any(available < hits.sum(1)):
        raise ValueError("pool upper bound violated")
    shared = (ids[1:, :, None] == full_ids[:, None, :]).any(-1)
    in_pool = (indices[1:, : 2 * k, None] == full_ids[:, None, :]).any(1)
    count = int(hits.sum())
    slots = len(truth) * k
    summary = dict(
        eligible=int(eligible.sum()),
        hits=count,
        recall=count / eligible.sum(),
        slots=slots,
        efficiency=count / slots,
        ceiling=int(available.sum()),
        within_pool=int((pool & eligible).sum()),
        lost_in_sort=int(available.sum() - count),
        all_sources=truth.size // 2,
        all_hits=int(recovered.sum()),
        recurrent=int((repeated & unmatched).sum()),
        unmatched=int(unmatched.sum()),
        exact_overlap=int(shared.sum()),
        exact_in_pool=int(in_pool.sum()),
        exact_set=int(shared.all(1).sum()),
        exact_set_in_pool=int(in_pool.all(1).sum()),
    )
    return summary, hits, np.sum(matched * np.arange(1, k + 1)[None, :, None], axis=1)


def compare(a, b, eligible, draws):
    changes = a.astype(int) - b.astype(int)
    den = eligible.sum(1)[draws].sum(1)
    difference = changes.sum(1)[draws].sum(1) / den
    lo, hi = np.quantile(difference, [0.025, 0.975])
    return dict(
        gain=int((changes > 0).sum()),
        loss=int((changes < 0).sum()),
        delta=changes.sum() / eligible.sum(),
        lo=lo,
        hi=hi,
    )


def trigger(scores, k, threshold):
    """Trigger only when the shortlist boundary is narrow in original scores."""
    raw = scores[..., 0]
    if threshold == "never":
        return np.zeros(raw.shape[:-1], bool)
    if threshold == "always":
        return np.ones(raw.shape[:-1], bool)
    return raw[..., k - 1] - raw[..., k] <= float(threshold) * np.abs(raw[..., 0])


def triggers(peaks, indices, scores, truth, eligible, exact, k):
    raw = select(scores, "raw", k)
    center = select(scores, "center", k)
    sample = np.arange(len(truth))[:, None]
    for threshold in ["never", 0.01, 0.02, 0.05, 0.10, "always"]:
        use = trigger(scores, k, threshold)
        chosen = np.where(use[:, None], center, raw)
        picked = indices[sample, chosen]
        matches = near(peaks[sample, chosen], truth).any(1)
        agree = (np.sort(chosen, axis=1) == np.sort(center, axis=1)).all(1)
        identical = (np.sort(picked, axis=1) == np.sort(exact, axis=1)).all(1)
        yield dict(
            threshold=threshold,
            calls=int(use.sum()),
            scenes=len(truth),
            same_as_center=int(agree.sum()),
            exact_set=int(identical.sum()),
            eligible=int(eligible.sum()),
            hits=int((matches & eligible).sum()),
        )


def raw_tier(peaks, truth):
    """Classify each source as outside, ranks 6–10 or ranks 1–5."""
    matched = near(peaks, truth)
    return matched.any(1).astype(int) + matched[:, :5].any(1)


def transition_counts(before, after, eligible):
    return np.bincount((3 * before + after)[eligible], minlength=9).reshape(3, 3)


def rows(name, number, meta, data, seed):
    source = data["src"]
    levels = data["levels"]
    count = len(source)
    modes = meta["modes"]
    baseline = np.concatenate([data[m + "_lm"][:, 0].reshape(-1, 2) for m in modes])
    eligible = ~((sky(source) @ sky(baseline).T) > MATCH).any(-1)
    draws = np.random.default_rng([seed, number, 2]).integers(0, count, (4000, count))
    summary = []
    paired = []
    powers = []
    timings = []
    gates = []
    ranks = {}
    hits = {}
    for mode in modes:
        lm, ix, scores, union, usec = (
            data[mode + "_" + s] for s in ("lm", "ix", "scores", "union", "usec")
        )
        if (
            lm.shape != (4, count + 1, 10, 2)
            or not np.isfinite(scores).all()
            or np.any(np.diff(scores[..., 0], axis=-1) > 0)
        ):
            raise ValueError("invalid catalog")
        for im, method in enumerate(WEIGHTS):
            costs = method.startswith("fit")
            for ib, k in enumerate(BUDGETS):
                key = dict(background=name, mode=mode, method=method, k=k)
                if costs:
                    gates.extend(
                        dict(**key, **row)
                        for row in triggers(
                            lm[im, 1:],
                            ix[im, 1:],
                            scores[im, 1:],
                            source,
                            eligible,
                            ix[1, 1:, :k],
                            k,
                        )
                    )
                    t = usec[im, 1:, ib]
                    nr = union[im, 1:, ib]
                    timings.append(
                        dict(
                            **key,
                            centers=2 * k,
                            union_median=np.median(nr),
                            union_max=nr.max(),
                            directions=meta["directions"],
                            p50_us=np.median(t),
                            p95_us=np.percentile(t, 95),
                            matrix_bytes=16 * meta["bands"] * meta["stands"] ** 2,
                        )
                    )
                for rev in REVIEWS if costs else ("raw",):
                    metrics, found, order = score_one(
                        lm[im],
                        ix[im],
                        scores[im],
                        source,
                        eligible,
                        ix[1, 1:, :k],
                        rev,
                        k,
                    )
                    summary.append(dict(**key, review=rev, **metrics))
                    hits[mode, method, rev, k] = found
                    ranks[f"{mode}_{method}_{rev}_{k}"] = order
                    if k == 5:
                        for val in [1, 2, 3, 4, 6]:
                            mask = eligible & (levels == val)
                            powers.append(
                                dict(
                                    **key,
                                    review=rev,
                                    level=val,
                                    eligible=int(mask.sum()),
                                    hits=int((mask & found).sum()),
                                )
                            )
                    if rev == "raw" and method != "uniform":
                        paired.append(
                            dict(
                                **key,
                                review=rev,
                                against="uniform",
                                **compare(
                                    found,
                                    hits[mode, "uniform", "raw", k],
                                    eligible,
                                    draws,
                                ),
                            )
                        )
                    if rev != "raw":
                        paired.append(
                            dict(
                                **key,
                                review=rev,
                                against="raw",
                                **compare(
                                    found, hits[mode, method, "raw", k], eligible, draws
                                ),
                            )
                        )
                    if mode == "diff":
                        paired.append(
                            dict(
                                **key,
                                review=rev,
                                against="static",
                                **compare(
                                    found,
                                    hits["static", method, rev, k],
                                    eligible,
                                    draws,
                                ),
                            )
                        )
    transitions = []
    if "diff" in modes:
        for i, method in enumerate(WEIGHTS):
            tiers = [
                raw_tier(data[m + "_lm"][i, 1:], source) for m in ("static", "diff")
            ]
            table = transition_counts(*tiers, eligible)
            for axis, mode in enumerate(("static", "diff")):
                if table.sum(1 - axis)[2] != hits[mode, method, "raw", 5].sum():
                    raise ValueError("unexpected top-five count", name, method, mode)
            transitions.extend(
                dict(
                    background=name, method=method, static=a, diff=b, count=table[a, b]
                )
                for a, b in np.ndindex(3, 3)
            )
    entries = []
    for j, s in np.ndindex(levels.shape):
        entries.append(
            dict(
                background=name,
                scene=j,
                source=s,
                l=source[j, s, 0],
                m=source[j, s, 1],
                level=int(levels[j, s]),
                eligible=int(eligible[j, s]),
                **{key: int(value[j, s]) for key, value in ranks.items()},
            )
        )
    return dict(
        summary=summary,
        paired=paired,
        levels=powers,
        costs=timings,
        trigger=gates,
        truth=entries,
        transitions=transitions,
    )


def run(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    checks = json.loads((folder / "checks.json").read_text())
    all_rows = {}
    for no, (name, meta) in enumerate(checks["backgrounds"].items()):
        path = folder / (name + ".npz")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError("catalog digest mismatch", name)
        with np.load(path) as data:
            if len(data["levels"]) != checks["scenes"]:
                raise ValueError("scene count")
            for tag, entries in rows(name, no, meta, data, checks["seed"]).items():
                all_rows.setdefault(tag, []).extend(entries)
        print(name, flush=True)
    for tag, entries in all_rows.items():
        if not entries:
            continue
        with (out / (tag + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=entries[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogs", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    run(opts.catalogs, opts.output)
