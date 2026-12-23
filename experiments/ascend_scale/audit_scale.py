"""Re-evaluate the scientific comparisons from checked-in CSVs alone."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCALES = (1.25, 2.5, 5, 10)
TAIL = tuple(f"tail{i:02}" for i in range(32))
ANCHORS = ("first", "tail12", "eda23")
NAMES = ("first", "eda23", *TAIL)
HANDS = ("XX", "YY", "mean")
METHODS = ("plain", "window", "first", "vertical", "phase", "second")


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def keyed(path, fields, expected):
    data = records(path)
    keys = {tuple(row[k] for k in fields): row for row in data}
    if len(keys) != len(data) or set(keys) != set(expected):
        raise ValueError(f"Missing, extra or duplicate rows in {path}")
    return keys


def selection(a):
    rows = []
    for s in map(str, SCALES):
        for candidates in [("first", "second"), ("first", "vertical", "second")]:

            def errors(name):
                return [float(a[name, s, k, "mean"]["exact"]) for k in candidates]

            choice = np.argmin(errors("first"))
            samples = np.array([errors(n) for n in TAIL])
            best = samples.min(1)
            selected = samples[:, choice]
            rows.append(
                dict(
                    sigma=s,
                    options=len(candidates),
                    choice=candidates[choice],
                    optimal=int(np.sum(selected == best)),
                    better_than_full=int(np.sum(selected < samples[:, -1])),
                    selected_l2=np.median(selected),
                    full_l2=np.median(samples[:, -1]),
                    max_excess=np.max(selected - best),
                )
            )
    return rows


def check_pair(out, g):
    rows = records(out / "pair.csv")
    anchors = [r for r in rows if r["anchor"] == "1"]
    roots = [r for r in rows if r["crossing"] == "1"]
    if len(anchors) != 4 or len(rows) != 193 + len(roots):
        raise ValueError("Invalid swept scale set")
    sigma = np.array([float(r["sigma"]) for r in rows])
    if np.any(np.diff(sigma) <= 0):
        raise ValueError("Scale sequence not increasing")
    for i, r in enumerate(rows):
        delta = float(r["target"]) - float(r["rival"])
        parts = sum(float(r[k]) for k in ("under2p5", "to5", "to10", "long"))
        np.testing.assert_allclose([float(r["difference"]), parts], delta, atol=1e-9)
        if r["crossing"] == "1":
            np.testing.assert_allclose(delta, 0, atol=1e-9)
            if float(rows[i - 1]["difference"]) * float(rows[i + 1]["difference"]) >= 0:
                raise ValueError("Missing sign change")
    with np.load(out / "tail12.npz") as z:
        np.testing.assert_array_equal(z["scales"], SCALES)
        indices = []
        for point in z["points"]:
            idx = np.flatnonzero((z["east_north"] == point).all(1))
            if len(idx) != 1:
                raise ValueError("Missing direction")
            indices.append(idx.item())
        for r, im, s in zip(anchors, z["exact"], SCALES, strict=True):
            np.testing.assert_equal(float(r["sigma"]), s)
            np.testing.assert_allclose(
                [float(r[k]) for k in ("target", "rival")], im[indices], rtol=1e-11
            )
            np.testing.assert_allclose(im.max(), im[indices].max())
            np.testing.assert_allclose(
                float(r["difference"]) / im.max(),
                float(g["tail12", str(s), "XX"]["margin"]),
                atol=1e-11,
            )
    print("Fixed-pair crossings", [float(r["sigma"]) for r in roots])


def audit(out):
    scales = tuple(map(str, SCALES))
    a = keyed(
        out / "accuracy.csv",
        ("dataset", "sigma", "method", "hand"),
        product(NAMES, scales, METHODS, HANDS),
    )
    g = keyed(
        out / "geometry.csv",
        ("dataset", "sigma", "hand"),
        product(NAMES, scales, HANDS),
    )
    c = keyed(
        out / "changes.csv",
        ("dataset", "sigma", "start"),
        product(NAMES, scales, ("first", "vertical")),
    )
    variants = ("original", "fine", "outside", "inside", "all")
    v = keyed(
        out / "readout.csv",
        ("dataset", "sigma", "method", "variant"),
        [
            *product(NAMES, scales, ("first", "second"), variants),
            *product(ANCHORS, scales, ("first", "second"), ("finer",)),
        ],
    )
    base = [
        r
        for r in records(HERE.parent / "ascend_power/results/accuracy.csv")
        if r["backend"] == "cpu64"
    ]
    if len(base) != 34 * 2 * 3 * 6:
        raise ValueError("Unexpected previous result count")
    for r in base:
        y = a[r["dataset"], r["sigma"], r["method"], r["hand"]]
        for k in (
            "same_kernel",
            "exact",
            "off_kernel",
            "off_exact",
            "peak_deg",
            "same_pixel",
        ):
            if r[k] or y[k]:
                np.testing.assert_allclose(
                    float(y[k]), float(r[k]), rtol=1e-8, atol=1e-11
                )
    for (name, s, method, hand), r in a.items():
        for k in ("same_kernel", "exact"):
            if not 0 <= float(r[k]) < np.inf:
                raise ValueError((r, k))
        if name != "eda23":
            for k in ("off_kernel", "off_exact", "peak_deg"):
                if not 0 <= float(r[k]) < np.inf:
                    raise ValueError((r, k))
            if r["same_pixel"] == "1":
                np.testing.assert_allclose(
                    float(r["peak_deg"]), float(g[name, s, hand]["peak_deg"])
                )
    for (name, s, k), r in c.items():
        delta = (
            float(a[name, s, "second", "mean"]["exact"]) ** 2
            - float(a[name, s, k, "mean"]["exact"]) ** 2
        )
        np.testing.assert_allclose(
            [
                float(r["total_delta"]),
                float(r["filter_delta"]) + float(r["interaction"]),
            ],
            delta,
            atol=1e-16,
        )
    for (name, s, method, variant), r in v.items():
        if not all(
            0 <= float(r[k]) < np.inf for k in ("change", "same_kernel", "exact")
        ):
            raise ValueError(r)
        if variant == "original":
            if float(r["change"]) > 1e-10:
                raise ValueError(r)
            for k in ("same_kernel", "exact"):
                np.testing.assert_allclose(
                    float(r[k]), float(a[name, s, method, "mean"][k]), atol=1e-11
                )
    print(
        "Checked",
        len(a),
        "image comparisons,",
        len(base),
        "overlapping records,",
        len(c),
        "residual decompositions,",
        len(v),
        "readouts",
    )
    for s in scales:
        print("σ", s)
        for k in ("first", "vertical", "phase", "second"):
            mat = np.array(
                [
                    [
                        float(a[n, s, k, "mean"][q])
                        for q in ("same_kernel", "exact", "off_kernel", "off_exact")
                    ]
                    for n in TAIL
                ]
            )
            print(
                k,
                "median %",
                np.round(100 * np.median(mat, 0), 7),
                "range exact %",
                np.round(100 * np.array([mat[:, 1].min(), mat[:, 1].max()]), 7),
            )
        for key in ("same_kernel", "exact", "off_kernel", "off_exact"):
            print(
                key,
                "improved by second (96):",
                sum(
                    float(a[n, s, "second", h][key]) < float(a[n, s, "first", h][key])
                    for n, h in product(TAIL, HANDS)
                ),
            )
        for hand in HANDS:
            q = [g[n, s, hand] for n in TAIL]
            print(
                hand,
                "hits",
                sum(float(t["peak_deg"]) < 3 for t in q),
                "median margin",
                np.median([float(t["margin"]) for t in q]),
                "ch12",
                g["tail12", s, hand]["margin"],
                "peak agrees",
                [
                    sum(int(a[n, s, m, hand]["same_pixel"]) for n in TAIL)
                    for m in ("first", "vertical", "second")
                ],
            )
        for key in ("short", "noise"):
            print(
                key, "median XX", np.median([float(g[n, s, "XX"][key]) for n in TAIL])
            )
        for k in variants:
            q = [v[n, s, "second", k] for n in TAIL]
            print(
                k,
                "median exact %",
                100 * np.median([float(t["exact"]) for t in q]),
                "max change %",
                100 * max(float(t["change"]) for t in q),
            )
    check_pair(out, g)
    for row in selection(a):
        print(row)
    return selection(a)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    parser.add_argument(
        "--selection", type=Path, help="Optionally export selection CSV"
    )
    args = parser.parse_args()
    rows = audit(args.out)
    if not args.selection:
        for saved, computed in zip(
            records(args.out / "selection.csv"), rows, strict=True
        ):
            if saved["choice"] != computed["choice"]:
                raise ValueError("Different order selected")
            for key in set(computed) - {"choice"}:
                np.testing.assert_allclose(
                    float(saved[key]), float(computed[key]), atol=1e-12
                )
    if args.selection:
        with args.selection.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
