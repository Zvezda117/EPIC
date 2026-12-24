"""Check the published transient tables independently of the imaging code."""

from pathlib import Path
import csv
import argparse

import numpy as np


def read(out, name, n):
    with (out / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n:
        raise ValueError(name, len(rows), n)
    return rows


def verify(out):
    replay = read(out, "replay", 32)
    for r in replay:
        assert all(int(v) == 0 for k, v in r.items() if k.startswith("delta_")), r
    trials = read(out, "ranks", 10240)
    summary = read(out, "summary", 220)
    levels = read(out, "levels", 1100)
    paired = read(out, "paired", 270)
    fields = ("diff_uniform", "diff_fit8", "static_uniform", "static_fit8", "mixed")
    idx = {(r["background"], r["gate"], r["method"]): r for r in summary}
    assert len(idx) == len(summary)
    grouped = {}
    for t in trials:
        grouped.setdefault((t["background"], t["gate"]), []).append(t)
        grouped.setdefault(("all", t["gate"]), []).append(t)
    hits = {}
    for key, items in grouped.items():
        n = len(items)
        assert n == (1280 if key[0] == "all" else 320)
        power = np.array([int(x["level"]) for x in items])
        np.testing.assert_array_equal(
            np.sort(power.reshape(-1, 5), axis=1), np.tile([1, 2, 3, 4, 6], (n // 5, 1))
        )
        eligible = np.array([int(x["eligible"]) for x in items], bool)
        for tag in fields:
            r = idx[(*key, tag)]
            rank = np.array([int(x[tag]) for x in items])
            assert rank.min() >= 0 and rank.max() <= (5 if tag == "mixed" else 10)
            match = (rank > 0) & (rank <= 5)
            valid = hits[(*key, tag)] = match & eligible
            assert int(r["hits"]) == valid.sum()
            assert int(r["eligible"]) == eligible.sum()
            assert int(r["all_hits"]) == match.sum()
            assert int(r["unmatched"]) == n - match.sum()
            assert int(r["recurrent"]) <= int(r["unmatched"])
            if tag != "mixed":
                assert int(r["top10"]) == ((rank > 0) & eligible).sum()
            for lev in (1, 2, 3, 4, 6):
                (row,) = [
                    l
                    for l in levels
                    if (l["background"], l["gate"], l["method"], int(l["level"]))
                    == (*key, tag, lev)
                ]
                assert int(row["hits"]) == (valid & (power == lev)).sum()
                assert int(row["eligible"]) == (eligible & (power == lev)).sum()
    for r in paired:
        first = hits[r["background"], r["gate"], r["method"]]
        second = hits[r["background"], r["reference_gate"], r["reference"]]
        assert int(r["gain"]) == (first & ~second).sum()
        assert int(r["loss"]) == (second & ~first).sum()
        assert (
            abs(float(r["delta"]) - (first.sum() - second.sum()) / int(r["eligible"]))
            < 1e-12
        )
    print("Checked 32 replay rows, 10240 direction records, 270 paired contrasts")
    cal = read(out, "calibration", 400)
    for mode in ("static", "diff"):
        for w in ("uniform", "fit8"):
            sample = [r for r in cal if r["mode"] == mode and r["weight"] == w]
            assert len(sample) == 100
            assert sum(float(x["score"]) > float(x["cut"]) for x in sample) == 20
    lags = read(out, "lags", 14)
    scenes = read(out, "lag_scenes", 896)
    tests = read(out, "lag_paired", 30)

    def rowkey(r):
        return r["second"], r["reference"], r["weight"]

    tab = {}
    for r in lags:
        block = tab[rowkey(r)] = [s for s in scenes if rowkey(s) == rowkey(r)]
        assert [int(s["scene"]) for s in block] == list(range(64))
        for f in ("eligible", "hits", "flagged", "flag_hits", "flag_unmatched"):
            assert int(r[f]) == sum(int(x[f]) for x in block)
        assert int(r["flag_hits"]) <= int(r["hits"])
    for r in tests:
        second, ref = r["second"], r["reference"]
        a, b = r["contrast"].split("-")

        def values(method):
            return [
                int(x[r["field"]])
                for x in tab[
                    second,
                    "0" if method.startswith("static") else ref,
                    method.split("_")[-1],
                ]
            ]

        assert sum(values(a)) - sum(values(b)) == int(r["gain_net"])
    print("Checked 400 calibration candidates, 896 age trials, 30 lag contrasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    verify(p.parse_args().out)
