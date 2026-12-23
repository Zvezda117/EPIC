"""Resolve the effect of the second-order term into filter and kernel errors."""

import argparse
from pathlib import Path

import numpy as np
from score import write


def decompose(first, second, target, exact):
    """Use one denominator throughout so the cross term can be added directly."""
    e = first - target
    k = target - exact
    change = second - first
    denom = exact @ exact
    old = (first - exact) @ (first - exact)
    new = (second - exact) @ (second - exact)
    filter_delta = (2 * e + change) @ change
    interaction = 2 * (k @ change)
    np.testing.assert_allclose(
        new - old, filter_delta + interaction, rtol=1e-8, atol=1e-18 * denom
    )
    return dict(
        first_l2=np.sqrt(old / denom),
        second_l2=np.sqrt(new / denom),
        kernel_l2=np.linalg.norm(k) / np.sqrt(denom),
        step_l2=np.linalg.norm(change) / np.sqrt(denom),
        filter_delta=filter_delta / denom,
        interaction=interaction / denom,
        total_delta=(new - old) / denom,
    )


def study(root, out):
    rows = []
    for name in ["eda23", "first", *[f"tail{i:02}" for i in range(32)]]:
        with np.load(root / "oracle" / (name + ".npz")) as ref:
            for method in ("matrix", "fft", "oracle"):
                with np.load(root / method / (name + ".npz")) as trial:
                    for s in (2.5, 5):
                        gain = ref[f"gain_{s}"]
                        maps = [
                            (z[f"{key}_{s}"] * gain).mean(1)
                            for z, key in [
                                (trial, "first"),
                                (trial, "second"),
                                (ref, "goal"),
                                (ref, "exact"),
                            ]
                        ]
                        rows.append(
                            dict(
                                dataset=name,
                                backend=method,
                                sigma=s,
                                **decompose(*maps),
                            )
                        )
    write(out, "residuals.csv", rows)
    for method in ("matrix", "fft", "oracle"):
        for group in ("eda23", "tail"):
            for s in (2.5, 5):
                q = [
                    r
                    for r in rows
                    if r["dataset"].startswith(group)
                    and r["backend"] == method
                    and r["sigma"] == s
                ]
                print(
                    method,
                    group,
                    s,
                    *[f"{np.median([r[k] for r in q]):.6g}" for k in list(q[0])[3:]],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    study(a.root, a.out)
