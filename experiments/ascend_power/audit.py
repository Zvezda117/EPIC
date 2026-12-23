"""Offline checks using only versioned tables and FITS, independent of the scorer."""

from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def timings(out, decoder):
    table = "decoder" if decoder else "timing"
    raw = rows(out / ("decoder_samples.csv" if decoder else "samples.csv"))
    summary = rows(out / (table + ".csv"))
    assert len(raw) == (1944 if decoder else 3888)
    keys = ("dataset", "n", "order") if decoder else ("size", "n")

    def key(r):
        return tuple(r[k] for k in keys)

    groups = defaultdict(list)
    ordered = defaultdict(list)
    for r in raw:
        proc = int(r["process"])
        rep = int(r["rep" if decoder else "iteration"])
        value = float(r["ms"])
        assert 0 < value < np.inf and float(r["repeat_error"]) < 5e-5
        groups[key(r), r["method"], proc].append((rep, value))
        ordered[key(r), proc, rep].append(int(r["position"]))
    assert all(sorted(t) == list(range(6 if decoder else 12)) for t in ordered.values())
    for r in summary:
        for method in (
            ["full", "full512", "compact", "compact512", "device", "device512"]
            if decoder
            else [r["method"]]
        ):
            med = []
            for i in range(3):
                a = sorted(groups.pop((key(r), method, i)))
                assert [k for k, v in a] == list(range(9))
                med.append(np.median([v for k, v in a]))
            if not decoder:
                np.testing.assert_allclose(
                    med, [float(r[f"run{i}"]) for i in range(3)], rtol=1e-12
                )
            np.testing.assert_allclose(
                float(r[method if decoder else "ms"]), np.median(med), rtol=1e-12
            )
        if decoder:
            ratio = min(float(r["full"]), float(r["full512"])) / min(
                float(r["device"]), float(r["device512"])
            )
            np.testing.assert_allclose(float(r["best_ratio"]), ratio, rtol=1e-12)
    assert not groups
    print(table, len(raw), "samples", len(summary), "summary rows")


def quality(out):
    acc = rows(out / "accuracy.csv")
    a = {
        (r["backend"], r["dataset"], float(r["sigma"]), r["hand"], r["method"]): r
        for r in acc
    }
    assert len(a) == len(acc) == 2856
    old = rows(HERE.parent / "power_domain/results/height.csv")
    assert len(old) == 210 and all(float(r["after"]) < float(r["before"]) for r in old)
    for backend in ("matrix", "fft", "cpu64"):
        diff = []
        for r in old:
            if not r["station"].startswith("AAVS2"):
                continue
            name = "first" if r["station"] == "AAVS2" else f"tail{int(r['ch']):02}"
            k = backend, name, float(r["sigma"]), r["hand"]
            u, v, w = [a[k + (j,)] for j in ("window", "first", "second")]
            assert float(v["same_kernel"]) < float(u["same_kernel"])
            diff.append(
                [
                    abs(float(v[j]) - float(r[t]))
                    for j, t in [
                        ("same_kernel", "after"),
                        ("exact", "exact1"),
                        ("off_kernel", "search1"),
                    ]
                ]
            )
            if name.startswith("tail"):
                for j in ("same_kernel", "exact", "off_kernel", "off_exact"):
                    assert float(w[j]) < float(v[j]), (k, j)
        assert len(diff) == 198
        print(
            backend,
            "maximum absolute first-order metric difference vs CUDA (pp)",
            100 * np.max(diff, axis=0),
        )
    for row in rows(out / "residuals.csv"):
        x, y, z = [
            float(row[k]) for k in ("filter_delta", "interaction", "total_delta")
        ]
        np.testing.assert_allclose(x + y, z, rtol=1e-8)
        np.testing.assert_allclose(
            float(row["second_l2"]) ** 2 - float(row["first_l2"]) ** 2, z, rtol=1e-8
        )
    with np.load(out / "tail12.npz") as data:
        for key in ("first", "second"):
            for metric, ref in [("same_kernel", "goal"), ("exact", "exact")]:
                l2 = np.linalg.norm(data[key] - data[ref]) / np.linalg.norm(data[ref])
                np.testing.assert_allclose(
                    l2, float(a["matrix", "tail12", 5, "mean", key][metric]), rtol=1e-10
                )
    q = rows(out / "rank_device.csv")
    assert len(q) == 32 and all(r["final"] == r["truth"] for r in q)
    assert [int(r["channel"]) for r in q if r["initial"] != r["truth"]] == [12]
    assert max(float(r["max_score_delta"]) for r in q) < 5e-7
    print("rank16 XX median", np.median([float(r["xx_l2"]) for r in q]))
    print(
        "Implementation checks",
        max(float(r["worst"]) for r in rows(out / "checks.csv")),
    )


def sky(out):
    info = json.loads((out / "sky.json").read_text())
    for filename in ("eda23", "LWA1-1800"):
        with fits.open(out / (filename + ".fits"), checksum=True) as h:
            assert all(q.verify_datasum() == q.verify_checksum() == 1 for q in h)
            mask = np.isfinite(h[0].data)
            assert mask.sum() == 25741
            if filename == "LWA1-1800":
                exact = h["EXACT"].data[mask]
                test = h["TILT"].data[mask]
                assert np.argmax(test) == np.argmax(exact)
                print(
                    "LWA TILT / EXACT relative L2 (combined)",
                    np.linalg.norm(test - exact) / np.linalg.norm(exact),
                )
                continue

            def data(k):
                return h[k].data

            obs = data("SUBTRACT")
            np.testing.assert_allclose(
                obs, (data("XX_SUB") + data("YY_SUB")) / 2, atol=1e-5
            )
            np.testing.assert_allclose(
                obs, data("OBSERVED") - data("SUNMODEL"), atol=1e-4
            )
            y, x = np.where(data("SAMPLE64") == 1)
            assert len(y) == 1536
            r = (
                np.hypot(x - 128, y - 128)
                * np.sin(np.deg2rad(55))
                / (256 * np.sqrt(0.125))
            )
            rings = np.floor(np.rad2deg(np.arcsin(r)) / 5)

            def center(k):
                v = data(k)[y, x].astype(float)
                for i in np.unique(rings):
                    v[rings == i] -= v[rings == i].mean()
                return v / np.linalg.norm(v)

            for tag in ["159", "150"]:
                t = center("SURV" + tag)
                for k, col in [("OBSERVED", "PRE" + tag), ("SUBTRACT", "R" + tag)]:
                    scores = data("ROT64")[col]
                    assert len(scores) == 36 and np.argmax(scores) == 0
                    np.testing.assert_allclose(scores[0], center(k) @ t, atol=2e-7)
                    np.testing.assert_allclose(
                        scores[0], info["matrix"][col]["r"], atol=1e-10
                    )
                print("EDA2 post-subtraction", tag, scores[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=HERE / "results")
    out = parser.parse_args().out
    for flag in [False, True]:
        timings(out, flag)
    quality(out)
    sky(out)
