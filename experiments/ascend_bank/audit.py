"""Validate the returned bench summaries, accuracy tables and optional time series."""

from pathlib import Path
import argparse
import numpy as np
from summary import summary, read, SEEDS


def audit(out, require_raw=False):
    for group, seed in SEEDS.items():
        raw = out / (group + "_samples.csv")
        table = read(out / (group + ".csv"))
        if raw.exists() or require_raw:
            q = summary(read(raw), group, seed)
            assert len(table) == len(q)
            for a, b in zip(table, q, strict=True):
                assert a.keys() == b.keys()
                for key, value in b.items():
                    if isinstance(value, str):
                        assert a[key] == value
                    else:
                        np.testing.assert_allclose(float(a[key]), value, rtol=1e-12)
            print(group, "verified including randomized trials")
        else:
            print(group, "summaries only. Restore the archive for individual timings.")
        for r in table:
            runs = np.array([float(r["run" + str(i)]) for i in range(3)])
            assert np.isfinite(runs).all() and np.all(runs > 0)
            np.testing.assert_allclose(float(r["ms"]), np.median(runs), rtol=1e-12)
        if group == "revisit":
            assert (
                len(table) == 34 and max(float(r["peak_error"]) for r in table) < 1e-4
            )
        else:
            assert len(table) == (110 if group == "times" else 15)
            assert max(float(r["repeat_error"]) for r in table) < 1e-4
    data = read(out / "accuracy.csv")
    a = {
        (r["stage"], r["dataset"], float(r["sigma"]), r["hand"], r["method"]): r
        for r in data
    }
    assert len(data) == len(a) == 468
    gains = []
    for name in ("first", "tail12", "eda23"):
        for s in (1.25, 2.5, 5, 10):
            for hand in ("XX", "YY", "mean"):
                key = name, s, hand

                def get(stage, method, field):
                    return float(a[stage, *key, method][field])

                for label in ("full", "cycle"):
                    for field in ("matched", "exact", "kernel"):
                        np.testing.assert_allclose(
                            get("sky", label + "_second", field),
                            get("subtract", label + "_late", field),
                            rtol=1e-6,
                            atol=1e-10,
                        )
                    if s != 1.25:
                        np.testing.assert_allclose(
                            get("subtract", label + "_mixed", "exact"),
                            get("subtract", label + "_early", "exact"),
                            rtol=1e-5,
                        )
                if hand == "mean":
                    gains.append(
                        get("subtract", "cycle_early", "matched")
                        / get("subtract", "cycle_late", "matched")
                    )
    print(
        "Earlier subtraction lowers same-algorithm L2 in",
        sum(v < 1 for v in gains),
        "of",
        len(gains),
        "mean images, median ratio",
        np.median(gains),
    )
    print(
        "Max deviation vs FP64 by matched operator",
        max(float(r["matched"]) for r in data),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "out", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    p.add_argument("--require-raw", action="store_true")
    opt = p.parse_args()
    audit(opt.out, opt.require_raw)
