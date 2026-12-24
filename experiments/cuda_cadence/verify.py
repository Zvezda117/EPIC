"""Verify compact products without accelerator libraries. Optionally check a raw archive."""

import argparse, csv, hashlib, json, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    cpu = read(HERE / "ascend/cadence.csv")
    gpu = read(R / "cuda.csv")
    require(len(gpu) == len(cpu) == 20, "cadence cases")
    for a in gpu:
        b = [
            r
            for r in cpu
            if r["window"] == ("main" if a["segment"] == "all-32" else "tail")
            and all(r[k] == a[k] for k in ("ch", "images", "frames"))
        ]
        require(
            len(b) == 1 and int(a["images"]) * int(a["frames"]) == 512,
            "input alignment",
        )
        require(
            0 < float(a["worst_numeric"]) < 2e-5
            and float(a["capped_error"]) < float(a["base_error"]),
            "numerical check",
        )
        for k in ("exact", "sparse"):
            np.testing.assert_allclose(
                float(a["fx_over_" + k]), float(a["fx_ms"]) / float(a[k + "_ms"])
            )
    for file, n in (
        ("delivery", 126),
        ("stream", 48),
        ("rolling", 48),
        ("pace", 6),
        ("sustain", 3),
    ):
        rows = read(R / (file + ".csv"))
        require(len(rows) == n, file)
        for r in rows:
            f, b = int(r["frames"]), int(r.get("batch", 1))
            np.testing.assert_allclose(float(r["period_ms"]), 0.03456 * f * b)
            if "stable" in r:
                worst = float(r.get("worst_mean_ms", r.get("worst_mean")))
                require(int(r["stable"]) == (worst < float(r["period_ms"])), file)
            else:
                np.testing.assert_allclose(
                    float(r["first95_ms"]), float(r["end95_ms"]) + 0.03456 * (f - 1)
                )
    rows = read(R / "pulse.csv")
    by = {
        (r["method"] + "_" + r["stride"], int(r["length"]), int(r["strength"])): r
        for r in rows
    }
    require(len(rows) == len(by) == 144, "incomplete pulse grid")
    for (label, length, level), r in by.items():
        require(
            0 <= int(r["detected"]) <= int(r["top"]) <= int(r["angle"]) <= int(r["n"]),
            "pulse counts",
        )
        require(
            sum(int(r["width" + str(4 << i)]) for i in range(5)) == int(r["n"]),
            "width sum",
        )
        if not length or not level:
            parts = [
                by[label, a, b]
                for a in ([length] if length else [4, 7, 13, 24, 45])
                for b in ([level] if level else [6, 12, 24])
            ]
            for k in ("top", "detected", "angle", "n"):
                require(sum(int(p[k]) for p in parts) == int(r[k]), "pulse margins")
    for r in read(R / "paired.csv"):
        delta = int(r["gain"]) - int(r["lost"])
        old, new = [
            int(by[r[k], int(r["length"]), 0]["detected"]) for k in ("base", "new")
        ]
        require(new - old == delta, "paired gain")
        np.testing.assert_allclose(delta / int(r["n"]), float(r["difference"]))
    for r in read(R / "online.csv"):
        require(
            r["same"] == r["n"]
            and r["top"]
            == r["original"]
            == by["scaled_slide", int(r["length"]), 0]["detected"],
            "stream mismatch",
        )
    quiet = read(R / "quiet.csv")[0]
    threshold = [
        r
        for r in read(R / "thresholds.csv")
        if r["method"] == "scaled" and r["stride"] == "slide"
    ][0]
    require(
        quiet["positive"] == threshold["quiet"]
        and quiet["blocks"] == threshold["total"],
        "quiet control",
    )
    with np.load(R / "event.npz") as a:
        best = [r for r in read(R / "event.csv") if r["best"] == "1"]
        require(len(best) == 3 and a["maps"].shape == (3, 1605), "event shape")
        for i, r in enumerate(best):
            j = a["traces"][i].argmax()
            np.testing.assert_allclose(a["times"][i, j], float(r["end"]))
            np.testing.assert_allclose(
                [a["traces"][i, j], a["maps"][i].max()], float(r["score"]), rtol=2e-5
            )
    print(
        "Matched 20 CPU-audited 910C workloads to CUDA. Verified service times, pulse margins, paired deltas, online replay and three sky maps."
    )


def archive(root):
    d = root / "cuda-cadence"
    paths = ["errors.csv", "pulses.csv", "online.csv", "trials.npz", "event.npz"]
    paths.extend(f"config{i}.json" for i in range(3))
    for stem in ("samples", "delivery", "stream", "rolling", "pace", "sustain"):
        paths.extend(f"{stem}{i}.csv" for i in range(3))
    digest = {s: hashlib.sha256((d / s).read_bytes()).hexdigest() for s in paths}
    dest = d / "EPIC-CUDA-cadence-20261224.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in paths:
            z.write(d / name, name)
    manifest = {
        "zip": dest.name,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "files": digest,
    }
    (R / "archive.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(dest, dest.stat().st_size)


def check_archive(path):
    m = json.loads((R / "archive.json").read_text())
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == m["sha256"], "archive digest"
    )
    with zipfile.ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(m["files"]), "archive contents")
        for k, v in m["files"].items():
            require(hashlib.sha256(z.read(k)).hexdigest() == v, k)
    print(len(m["files"]), "archive entries verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path)
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    verify()
    if a.package:
        archive(a.package)
    if a.check:
        check_archive(a.check)
