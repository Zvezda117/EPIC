"""Score the blind catalogs without access to the voltage stack (NumPy only)."""

import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np

NAMES = ("A16", "A12", "A31", "LWA1")
METHODS = ("uniform", "fit8", "exact", "fit16")
SCHEDULE = (
    (1, 0, 1),
    (2, 0, 2),
    (3, 0, 3),
    (0, 0, 4),
    (4, 1, 4),
    (5, 2, 4),
    (6, 3, 4),
    (7, 4, 4),
)
MATCH = np.cos(np.deg2rad(1.5))
SPACING = np.cos(np.deg2rad(3))
LEVELS = (1, 2, 3, 4, 6)
STATIC = "static_fit8"
DIFF = "diff_uniform"
MIX = "mixed"
PAIRS = (
    (DIFF, "diff_fit8"),
    (STATIC, "static_uniform"),
    (DIFF, STATIC),
    ("diff_fit8", STATIC),
    (MIX, DIFF),
    (MIX, STATIC),
)


def vectors(p):
    return np.concatenate([p, np.sqrt(1 - (p * p).sum(-1, keepdims=True))], -1)


def mixed(vectors, diff, static):
    """A fixed 3+2 review budget with a common 3-degree suppression radius."""
    out = np.empty((len(diff), 5), int)
    for scene, (d, s) in enumerate(zip(diff, static)):
        keep = []
        for order in ((d, s), (s, d), (d, s), (s, d), (d, s)):
            candidates = np.concatenate(order)
            if keep:
                candidates = candidates[
                    (vectors[candidates] @ vectors[keep].T <= SPACING).all(1)
                ]
            if not len(candidates):
                raise ValueError("mixed ranking cannot be filled")
            keep.append(candidates[0])
        out[scene] = keep
    return out


def match(pos, truth):
    found = pos @ truth.transpose(0, 2, 1) > MATCH
    if found.sum(1).max() > 1 or found.sum(2).max() > 1:
        raise ValueError("non-unique match")
    return (np.arange(1, pos.shape[1] + 1)[None, :, None] * found).sum(1)


def summary(records, draws, key, a, b):
    gain = loss = denom = 0
    diff_boot = np.zeros(len(draws[0]))
    size_boot = np.zeros_like(diff_boot)
    for row, draw in zip(records, draws):
        r1 = row["ranks"][key, a]
        other, bkey = b
        r0 = row["ranks"][other, bkey]
        eligible = row["eligible"]
        delta = ((r1 > 0) & (r1 <= 5)).astype(int) - ((r0 > 0) & (r0 <= 5)).astype(int)
        delta *= eligible
        gain += int((delta > 0).sum())
        loss += int((delta < 0).sum())
        denom += int(eligible.sum())
        diff_boot += delta.sum(1)[draw].sum(1)
        size_boot += eligible.sum(1)[draw].sum(1)
    lo, hi = np.quantile(diff_boot / size_boot, [0.025, 0.975])
    return dict(
        gain=gain, loss=loss, eligible=denom, delta=(gain - loss) / denom, lo=lo, hi=hi
    )


def read_trial(name, out):
    with np.load(out / (name + ".npz")) as z:
        data = dict(z)
    protocol = Path(__file__).with_name("PROTOCOL.md").read_bytes()
    if data["protocol"].item() != hashlib.sha256(protocol).hexdigest():
        raise ValueError("changed protocol")
    truth = vectors(data["src"])
    v = vectors(data["lm"])
    null = {
        f"{m}_{w}": data[f"{m}_{w}_null"] for m in ("diff", "static") for w in METHODS
    }
    all_null = v[np.concatenate(list(null.values())).ravel()]
    eligible = (truth @ all_null.T <= MATCH).all(-1)
    null[MIX] = mixed(v, null[DIFF], null[STATIC])
    ranks, unmatched, repeat = {}, {}, {}
    for gate, ref, test in SCHEDULE:
        ids = {
            k: data[k + "_" + str(0 if ref and k.startswith("static") else gate)]
            for k in null
            if k != MIX and (not gate or k.endswith(("uniform", "fit8")))
        }
        ids[MIX] = mixed(v, ids[DIFF], ids[STATIC])
        for tag, ix in ids.items():
            if tag != MIX:
                order = 0 if ref and tag.startswith("static") else gate
                scores = data[f"{tag}_{order}_score"]
                if not np.isfinite(scores).all() or (np.diff(scores, axis=1) > 0).any():
                    raise ValueError("unexpected order")
            r = match(v[ix], truth)
            ranks[gate, tag] = r
            claimed = (r[:, :, None] == np.arange(1, 6)).any(1)
            original = (v[ix[:, :5]] @ v[null[tag][0, :5]].T > MATCH).any(-1)
            unmatched[gate, tag] = int((~claimed).sum())
            repeat[gate, tag] = int((original & ~claimed).sum())
    return dict(
        data=data, ranks=ranks, eligible=eligible, unmatched=unmatched, repeat=repeat
    )


def rows_for(name, records, draws):
    summaries, levels, paired = [], [], []
    eligible = np.concatenate([r["eligible"] for r in records])
    level = np.concatenate([r["data"]["levels"] for r in records])
    for gate, ref, test in SCHEDULE:
        tag = dict(
            background=name,
            gate=gate,
            ref=ref / 4,
            test=test / 4,
            step=(test - ref) / 4,
        )
        for k, method in records[0]["ranks"]:
            if k != gate:
                continue
            rank = np.concatenate([r["ranks"][gate, method] for r in records])
            hits = (rank > 0) & (rank <= 5)
            new = hits & eligible
            total = int(new.sum())
            unmatched = sum(r["unmatched"][gate, method] for r in records)
            assert unmatched + hits.sum() == 5 * len(rank)
            summaries.append(
                dict(
                    **tag,
                    method=method,
                    eligible=int(eligible.sum()),
                    hits=total,
                    recall=total / eligible.sum(),
                    slots=5 * len(rank),
                    all_hits=int(hits.sum()),
                    unmatched=unmatched,
                    recurrent=sum(r["repeat"][gate, method] for r in records),
                    top10=int(((rank > 0) & eligible).sum()) if method != MIX else "",
                    first=int(((rank == 1) & eligible).sum()),
                )
            )
            for lev in LEVELS:
                mask = eligible & (level == lev)
                levels.append(
                    dict(
                        **tag,
                        method=method,
                        level=lev,
                        eligible=int(mask.sum()),
                        hits=int((hits & mask).sum()),
                    )
                )
        for a, b in PAIRS:
            paired.append(
                dict(
                    **tag,
                    method=a,
                    reference=b,
                    reference_gate=gate,
                    **summary(records, draws, gate, a, (gate, b)),
                )
            )
        if 4 <= gate <= 6:
            # Match the same net signal step with an onset in the later window.
            other = 4 - ref
            for a in (DIFF, "diff_fit8"):
                paired.append(
                    dict(
                        **tag,
                        method=a,
                        reference=a,
                        reference_gate=other,
                        **summary(records, draws, gate, a, (other, a)),
                    )
                )
    return summaries, levels, paired


def comparison(source, summary, levels):
    with (source / "summary.csv").open() as f:
        previous = list(csv.DictReader(f))
    with (source / "levels.csv").open() as f:
        old_levels = list(csv.DictReader(f))

    def lookup(table, name, mode, w):
        return [
            r
            for r in table
            if r["background"] == name
            and r["mode"] == mode
            and r["method"] == w
            and r["review"] == "raw"
            and int(r["k"]) == 5
        ]

    for name in NAMES:
        for mode in ("static", "diff"):
            for w in METHODS:
                (old,) = lookup(previous, name, mode, w)

                def current(r):
                    return (
                        r["background"] == name
                        and r["gate"] == 0
                        and r["method"] == mode + "_" + w
                    )

                (row,) = filter(current, summary)
                lev = list(filter(current, levels))
                difference = {}
                for a, b in (
                    ("hits", "hits"),
                    ("eligible", "eligible"),
                    ("all_hits", "all_hits"),
                    ("top10", "within_pool"),
                    ("first", "first"),
                    ("unmatched", "unmatched"),
                    ("recurrent", "recurrent"),
                ):
                    if a == "first":
                        (ref,) = [
                            r
                            for r in previous
                            if r["background"] == name
                            and r["mode"] == mode
                            and r["method"] == w
                            and r["review"] == "raw"
                            and int(r["k"]) == 1
                        ]
                        earlier = int(ref["hits"])
                    else:
                        earlier = int(old[b])
                    difference["delta_" + a] = row[a] - earlier
                prior = lookup(old_levels, name, mode, w)
                for x in lev:
                    (rec,) = [r for r in prior if int(r["level"]) == x["level"]]
                    difference[f"delta_{x['level']}S"] = x["hits"] - int(rec["hits"])
                yield dict(
                    background=name,
                    mode=mode,
                    weight=w,
                    previous=int(old["hits"]),
                    current=row["hits"],
                    **difference,
                )


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, source):
    records = [read_trial(name, out) for name in NAMES]
    draws = [
        np.random.default_rng([9150731, i, 2]).integers(0, 64, (4000, 64))
        for i in range(len(records))
    ]
    results = [[], [], []]
    scales = []
    ranks = []
    for i, name in enumerate((*NAMES, "all")):
        args = ([records[i]], [draws[i]]) if i < len(records) else (records, draws)
        for tab, partial in zip(results, rows_for(name, *args)):
            tab.extend(partial)
        if name == "all":
            continue
        item = records[i]
        data = item["data"]
        for mode in ("static", "diff"):
            for w in METHODS:
                method = mode + "_" + w
                mad = float(data[method + "_mad"])
                fifth = float(data[method + "_null_score"][0, 4])
                scales.append(
                    dict(
                        background=name,
                        mode=mode,
                        weight=w,
                        scale=data["scale"].item(),
                        ref_frames=data["lengths"][0],
                        test_frames=data["lengths"][1],
                        mad_over_S=mad,
                        fifth_score=fifth,
                        typical_fifth_S=mad * fifth,
                        max_relative_l2=max(data["errors"]),
                    )
                )
        for gate, ref, test in SCHEDULE:
            for scene, source_id in np.ndindex(data["levels"].shape):
                ranks.append(
                    dict(
                        background=name,
                        gate=gate,
                        scene=scene,
                        source=source_id,
                        level=int(data["levels"][scene, source_id]),
                        eligible=int(item["eligible"][scene, source_id]),
                        **{
                            k: rank[scene, source_id]
                            for (g, k), rank in item["ranks"].items()
                            if g == gate
                            and (k.endswith(("uniform", "fit8")) or k == MIX)
                        },
                    )
                )
    check = list(comparison(source, *results[:2]))
    print(
        "Ascend cells with any differences",
        sum(
            any(val for k, val in row.items() if k.startswith("delta_"))
            for row in check
        ),
        "/",
        len(check),
    )
    for s in results[0]:
        if s["background"] == "all" and s["method"] in (
            STATIC,
            "static_uniform",
            DIFF,
            "diff_fit8",
            MIX,
        ):
            print(
                s["gate"],
                s["method"],
                s["hits"],
                "/",
                s["eligible"],
                "old",
                s["recurrent"],
            )
    for name, rows in zip(
        ("summary", "levels", "paired", "scale", "ranks", "replay"),
        [*results, scales, ranks, check],
    ):
        write(out / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("source", type=Path, help="ascend_candidates/results from 42ecc65")
    a = p.parse_args()
    run(a.out, a.source)
