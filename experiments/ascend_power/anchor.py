"""Replay EDA2-23 with the CUDA weighting study's all-baseline solar convention."""

import argparse
from pathlib import Path

import numpy as np
from oracle import (
    transferred,
    CAP,
    directions,
    exact_field,
    periodic,
    oracle_moments,
    spectral,
    highpass,
    project,
)
from score import rel, records, write, HERE
from physical_study import prepare


def study(root, out):
    with np.load(root / "eda23.npz") as data:
        x, t = data["xyz"], data["utc"].item()
        r, valid, _, model = prepare(x, None, data["cov"], t)
    old = records(HERE.parent / "power_domain/results/height.csv")
    rows = []
    for a in r:
        np.fill_diagonal(a, 0)
    ap = transferred(x, 55, budget=CAP)
    lm, idx = directions(256, ap.spacing, 55)
    f = periodic(ap)
    m = oracle_moments(f, r, x[:, 2])
    matched = ap.response(lm)
    exact = exact_field(x, lm)
    for s in (2.5, 5):
        w = highpass(x, s)
        norm = valid.sum(0) * (valid.sum(0) - 1) / (valid * (w @ valid)).sum(0)
        target = project(matched, r * w).T * norm
        truth = project(exact, r * w).T * norm
        est = spectral(ap, lm, idx, m, f, matched, 256, s)
        for j, hand in enumerate(("XX", "YY", "mean")):
            (legacy,) = [
                v
                for v in old
                if v["station"] == "EDA2-23"
                and float(v["sigma"]) == s
                and v["hand"] == hand
            ]

            def plane(v):
                return v[:, j] if j < 2 else v.mean(1)

            for key in ("window", "first", "second"):
                a = plane(est[key] * norm)
                u, b = rel(a, plane(target)), rel(a, plane(truth))
                rows.append(
                    dict(
                        sigma=s,
                        hand=hand,
                        method=key,
                        alpha_x=abs(model[:, 0]).max() ** 2,
                        alpha_y=abs(model[:, 1]).max() ** 2,
                        cpu_kernel=u,
                        cpu_exact=b,
                        cuda_kernel=legacy["after" if key == "first" else "before"]
                        if key != "second"
                        else "",
                        cuda_exact=legacy["exact1" if key == "first" else "exact0"]
                        if key != "second"
                        else "",
                    )
                )
                if hand == "mean":
                    print(rows[-1])
    write(out, "anchor.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    study(a.root, a.out)
