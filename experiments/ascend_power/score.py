"""Verify all device products against the independent CPU oracle, then aggregate."""

import argparse
import csv
import hashlib
import json
import sys

# ruff: noqa: E402
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "sky_validation"), str(HERE.parent / "ascend_rank")]
from sky import targets, directions, separation
from wide import off_plane, cen
from survey import positions
from rescore import top_two
from power_resample import cardinal


def write(out, name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def records(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def rel(y, x):
    y = np.asarray(y, float)
    n = np.linalg.norm(x)
    if not np.isfinite(y).all() or not np.isfinite(n) or not n > 0:
        raise ArithmeticError("invalid image or null reference")
    return float(np.linalg.norm(y - x) / n)


def read(path):
    with np.load(path) as a:
        return {k: a[k] for k in a.files}


def sky(root, out):
    inputs = json.loads((root / "kit/data/inputs.json").read_text())
    expected = ["eda23", "first"] + [f"tail{i:02}" for i in range(32)]
    assert sorted(inputs) == expected
    checks = []
    rows = []
    rank = []
    mask_cache = {}
    old = records(HERE.parent / "ascend_rank/results/rescore.csv")
    signed = read(root / "kit/data/rank.npz")
    for backend in ("matrix", "fft"):
        files = json.loads((root / backend / "device.json").read_text())["files"]
        assert sorted(files) == expected
        for name in expected:
            path = root / backend / (name + ".npz")
            if hashlib.sha256(path.read_bytes()).hexdigest() != files[name]:
                raise ValueError(path)
            a = read(path)
            b = read(root / "oracle" / (name + ".npz"))
            t = inputs[name]["utc_unix"]
            search = name != "eda23"
            if search and t not in mask_cache:
                lm = directions(256, np.sqrt(0.125) / np.sin(np.deg2rad(55)), 55)[0]
                mask = off_plane(lm, positions(lm, t).galactic.b.deg, targets(t)[0])
                mask_cache[t] = (mask, separation(lm[mask], cen(t)))
            if search:
                mask, offset = mask_cache[t]

            def check(method, q, r):
                errors = [rel(y, x) for y, x in zip(q, r, strict=True)]
                checks.append(
                    dict(
                        backend=backend, dataset=name, method=method, worst=max(errors)
                    )
                )

            check("uniform", a["uniform"].T, b["matched"].T)
            for i in range(3):
                check(f"moment{i}", a["moments"][i], b["moments"][i])
            if name in ("first", "tail12"):
                for i in range(3):
                    check(f"raw4_{i}", a["all4"][i], b["all4"][i])
                check("difference4", a["difference"][1], b["all4"][1])
            for s in (2.5, 5):
                gain = b[f"gain_{s}"]
                target = b[f"goal_{s}"] * gain
                exact = b[f"exact_{s}"] * gain
                methods = ("plain", "window", "first", "second")
                for engine in (backend, "cpu64") if backend == "matrix" else (backend,):
                    fp64 = engine == "cpu64"
                    for key in methods + (("vertical", "phase") if fp64 else ()):
                        label = f"{key}_{s}"
                        im = (b if fp64 else a)[label] * gain
                        if not fp64:
                            check(label, im.T, (b[label] * gain).T)
                        for j, hand in enumerate(["XX", "YY", "mean"]):
                            y, goal, truth = [
                                f[:, j] if j < 2 else f.mean(1)
                                for f in (im, target, exact)
                            ]
                            r = dict(
                                backend=engine,
                                dataset=name,
                                sigma=s,
                                method=key,
                                hand=hand,
                                same_kernel=rel(y, goal),
                                exact=rel(y, truth),
                                off_kernel="",
                                off_exact="",
                                peak_deg="",
                                same_pixel="",
                            )
                            if search:
                                p = int(np.argmax(y[mask]))
                                r.update(
                                    off_kernel=rel(y[mask], goal[mask]),
                                    off_exact=rel(y[mask], truth[mask]),
                                    peak_deg=offset[p],
                                    same_pixel=int(p == np.argmax(truth[mask])),
                                )
                            rows.append(r)
            if backend == "matrix" and name.startswith("tail"):
                ch = int(name[-2:])
                np.testing.assert_array_equal(signed["mask"], mask)
                z = read(root / "rank" / (name + ".npz"))
                ids = top_two(z["image"], signed["lm"])
                np.testing.assert_array_equal(ids, z["ids"])
                np.testing.assert_array_equal(
                    ids, [int(old[ch]["approx_winner"]), int(old[ch]["approx_second"])]
                )
                exact_x = exact[mask, 0]
                final = ids[z["score"].argmax()]
                rank.append(
                    dict(
                        channel=ch,
                        initial=ids[0],
                        second=ids[1],
                        final=final,
                        truth=exact_x.argmax(),
                        first_deg=offset[ids[0]],
                        final_deg=offset[final],
                        xx_l2=rel(z["image"], exact_x),
                        max_score_delta=float(
                            abs(z["score"] - exact_x[ids]).max() / abs(exact_x).max()
                        ),
                        first_over_second=float(
                            z["image"][ids[0]] / z["image"][ids[1]]
                        ),
                        rescored_first_over_second=float(z["score"][0] / z["score"][1]),
                    )
                )
    write(out, "accuracy.csv", rows)
    write(out, "checks.csv", checks)
    write(out, "rank_device.csv", rank)
    for backend in ("matrix", "fft", "cpu64"):
        for s in (2.5, 5):
            for key in ("plain", "window", "first", "vertical", "phase", "second"):
                q = [
                    r
                    for r in rows
                    if r["backend"] == backend
                    and r["method"] == key
                    and r["hand"] == "mean"
                    and r["sigma"] == s
                    and r["dataset"].startswith("tail")
                ]
                if q:
                    assert len(q) == 32
                    print(
                        backend,
                        s,
                        key,
                        "median %",
                        *(
                            round(100 * np.median([r[k] for r in q]), 6)
                            for k in ["same_kernel", "exact", "off_kernel", "off_exact"]
                        ),
                        sum(r["same_pixel"] for r in q),
                    )
    print("Implementation max", max(checks, key=lambda r: r["worst"]))
    print(
        "rank initial, final",
        sum(r["initial"] == r["truth"] for r in rank),
        sum(r["final"] == r["truth"] for r in rank),
    )
    print(rank[12])


def timing(root, out):
    samples = []
    keys = (
        "direct/uniform",
        "fx/uniform",
        "split/uniform",
        "fx/high",
        "split/high",
        "fft/uniform",
        "fft/second",
        "matrix/uniform",
        "matrix/window",
        "matrix/first",
        "matrix/difference",
        "matrix/second",
    )
    summary = []
    for i, d in enumerate(
        [root / "timing", root / "confirm/run1", root / "confirm/run2"]
    ):
        info = json.loads((d / "info.json").read_text())
        assert not info["hf32"] and info["seed"] == 223910 + i and info["repeats"] == 9
        q = records(d / "samples.csv")
        assert len(q) == 1296
        samples.extend(dict(process=i, **r) for r in q)
    write(out, "samples.csv", samples)
    for size in (256, 512):
        for n in (32, 128, 256, 512, 1024, 2048):
            rows = [r for r in samples if int(r["size"]) == size and int(r["n"]) == n]
            for i in range(3):
                for j in range(9):
                    group = [
                        r
                        for r in rows
                        if r["process"] == i and int(r["iteration"]) == j
                    ]
                    assert sorted(r["method"] for r in group) == sorted(keys)
                    assert sorted(int(r["position"]) for r in group) == list(
                        range(len(keys))
                    )
            result = []
            for k in keys:
                q = [r for r in rows if r["method"] == k]
                values = np.array(
                    [[float(r["ms"]) for r in q if r["process"] == i] for i in range(3)]
                )
                assert (
                    values.shape == (3, 9)
                    and np.isfinite(values).all()
                    and values.min() > 0
                )
                m = np.median(values, axis=1)
                result.append(round(np.median(m), 3))
                summary.append(
                    dict(
                        size=size,
                        n=n,
                        method=k,
                        ms=np.median(m),
                        run0=m[0],
                        run1=m[1],
                        run2=m[2],
                        q10=np.quantile(values, 0.1),
                        q90=np.quantile(values, 0.9),
                        worst_vs_fx=max(float(r["worst_vs_fx"]) for r in q),
                        repeat_max=max(float(r["repeat_error"]) for r in q),
                    )
                )
            print(size, n, *result)
    write(out, "timing.csv", summary)


def hybrid(root, out):
    rows = records(root / "hybrid/hybrid.csv")
    stats = []
    for dataset in ("first", "tail12", "lwa8", "lwa24"):
        for n in (
            [128, 512, 2048, 4100]
            if dataset == "first"
            else [4092 if dataset == "tail12" else 3125]
        ):
            for order in [0] if dataset.startswith("lwa") else [0, 2]:
                selected = [
                    r
                    for r in rows
                    if r["dataset"] == dataset
                    and int(r["n"]) == n
                    and int(r["order"]) == order
                ]
                row = dict(dataset=dataset, n=n, order=order)
                for k in ("full", "compact", "full512", "compact512"):
                    q = [r for r in selected if r["method"] == k]
                    assert sorted(int(r["rep"]) for r in q) == list(range(9))
                    row[k] = np.median([float(r["ms"]) for r in q])
                row["speedup"] = min(row["full"], row["full512"]) / min(
                    row["compact"], row["compact512"]
                )
                row["worst"] = max(float(r["vs_full"]) for r in selected)
                stats.append(row)
                print(
                    dataset,
                    n,
                    order,
                    *[
                        round(row[k], 4)
                        for k in ("full", "compact", "full512", "compact512", "speedup")
                    ],
                )
    write(out, "hybrid.csv", rows)
    write(out, "hybrid_summary.csv", stats)
    skyref = read(root / "lwa/product/maps.npz")
    northern = []
    maps = {}
    for i, ch in enumerate([8, 24]):
        a = read(root / "kit/data" / f"lwa{ch}.npz")
        u, v = (a["uv"] * a["spacing"]).T
        x, y = cardinal(u, 128), cardinal(v, 128)
        for method, g in read(root / "hybrid" / f"lwa{ch}.npz").items():
            z = (
                np.column_stack([np.einsum("pi,pi->p", y @ p, x) for p in g])
                * a["inv"][:, None] ** 2
            )
            maps[f"{ch}_{method}"] = z
            exact = skyref["exact"][i]
            northern.append(
                dict(
                    channel=ch,
                    method=method,
                    mean_l2=rel(z[:, :2].mean(1), exact[:, :2].mean(1)),
                    same_kernel_max=max(
                        rel(p, q) for p, q in zip(z.T, skyref["tilt"][i].T)
                    ),
                    exact_max=max(rel(p, q) for p, q in zip(z.T, exact.T)),
                )
            )
    np.savez(root / "hybrid/north.npz", **maps)
    write(out, "north.csv", northern)
    print(northern[-1])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sky(args.root, args.out)
    timing(args.root, args.out)
    hybrid(args.root, args.out)
