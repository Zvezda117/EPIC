"""Check the compact aperture API against the independent diagnostic implementation."""

import csv
import numpy as np
from support import fit
from ablation import ASC, RESULTS, directions, iterate
from support_window import fit_wide


def check():
    with (ASC / "experiments/ascend_scale/results/accuracy.csv").open() as file:
        records = {
            (r["dataset"], float(r["sigma"]), r["method"]): float(r["exact"])
            for r in csv.DictReader(file)
            if r["hand"] == "mean"
        }
    with (RESULTS / "ablation.csv").open() as file:
        errors = [
            abs(records[r["name"], float(r["sigma"]), r["mode"]] - float(r["exact"]))
            for r in csv.DictReader(file)
            if r["mode"] in ("first", "vertical", "second")
        ]
    assert len(errors) == 36 and max(errors) < 1.0e-11
    print("Maximum difference in 36 archived L2 ratios", max(errors))
    for name, x, _, _ in iterate(["first", "eda23", "tail12"]):
        for width in (5, 7, 9):
            ap = fit_wide(x, width)
            g, a, w = fit(x, ap.spacing, width, "true")
            np.testing.assert_allclose(a, ap.weights, atol=2.0e-12, rtol=1.0e-11)
            np.testing.assert_array_equal(ap.cells(), 64 * g[:, :, 1] + g[:, :, 0])
            lm = directions(256, ap.spacing, 55)[0][::64]
            b = ap.response(lm)
            np.testing.assert_allclose(w(lm), 1 / ap.inverse(lm), atol=1e-11)
            lags, t = ap.self_terms()
            p = np.exp(2j * np.pi * ap.spacing * lm @ lags.T) @ t
            direct = abs(b / ap.inverse(lm)[:, None]) ** 2
            print(
                name,
                width,
                "max self term diff",
                np.max(abs(p - direct)),
                "max power compensator",
                max(ap.inverse(lm) ** 2),
            )
            np.testing.assert_allclose(p, direct, atol=1e-12, rtol=1e-11)


if __name__ == "__main__":
    check()
