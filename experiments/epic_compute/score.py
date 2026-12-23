"""Check all images against the complex128 oracle before exporting timing data."""

import argparse
import csv
import json
from pathlib import Path
import hashlib
import numpy as np

from workloads import ROOT, cases, key, digest, inputs

METHODS = {
    "fft_dense",
    "fft_sparse",
    "project_joint",
    "project_3d",
    "fx_gram",
    "fx_split",
}


def require(ok, note):
    if not ok:
        raise ValueError(note)


def write(out, name, rows):
    with (out / name).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text())


def relative(got, want):
    err = np.linalg.norm(got - want, axis=1)
    ref = np.linalg.norm(want, axis=1)
    require(np.all(err[ref == 0] == 0), "nonzero absent plane")
    return err / np.where(ref == 0, 1.0, ref)


def score(data, out):
    summary = []
    errors = []
    samples = []
    quantiles = []
    provenance = {}
    for run in ("cpu", "run0", "run1", "run2"):
        meta = read(data / run / "meta.json")
        require(meta["check"] == (run == "cpu"), "check/timing mix")
        require(
            (meta["device"] == "cpu")
            if run == "cpu"
            else (meta["rep"] == int(run[-1]) and meta["device"] != "cpu"),
            "device or rep mismatch",
        )
        if run.startswith("run"):
            require(meta.get("hf32") in (None, False), "HF32 enabled")
            if run != "run0":
                require(
                    {**meta, "rep": 0} == provenance["run0"],
                    "different measurement environments",
                )
        for f, h in meta["sources"].items():
            require(
                hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h,
                "source changed " + f,
            )
        provenance[run] = meta
    for name, length, w in cases():
        tag = key(name, length, w)
        v, enu, hz = inputs(data / "inputs", name)
        with np.load(data / "oracle" / (tag + ".npz")) as ref:
            joint, exact = ref["joint"], ref["exact"]
            require(
                ref["voltage"] == digest(v[:length]) and ref["enu"] == digest(enu),
                "oracle inputs " + tag,
            )
        require(joint.shape == exact.shape == (w, 1605, 4), "oracle shape")
        config = dict(case=tag, n=len(enu), frames=length // w, images=w)
        times = {"api": {}, "resident": {}}
        for run in provenance:
            base = data / run / tag
            info = read(base.with_suffix(".json"))
            require(
                info["voltage"] == digest(v[:length])
                and info["enu"] == digest(enu)
                and info["hz"] == hz,
                "input mismatch " + tag,
            )
            expected = METHODS.copy()
            if w == 1:
                expected.add("fx_old")
            if not name.startswith("sim") and length != 512:
                expected.add("fft_old")
                if length > 64:
                    expected.add("fft_64")
                if provenance[run]["device"].startswith("npu"):
                    expected.add("fft_replan")
            with np.load(base.with_suffix(".npz")) as arrays:
                require(
                    set(arrays.files) == set(info["hashes"]) == expected,
                    "incomplete methods " + tag,
                )
                for m in sorted(expected):
                    a = arrays[m]
                    require(
                        digest(a) == info["hashes"][m]
                        and a.dtype == np.float32
                        and a.shape == ((w, 1605, 4) if w > 1 else (1605, 4)),
                        f"output mismatch {run} {tag} {m}",
                    )
                    got = a.reshape(w, 1605, 4).astype(float)
                    target = (
                        joint if m.startswith("fft_") or m == "project_joint" else exact
                    )
                    same = relative(got, target)
                    sky = relative(got, exact)
                    require(
                        np.all(same < 1.0e-4) and np.isfinite(sky).all(),
                        f"accuracy {run} {tag} {m} {same.max()}",
                    )
                    errors.append(
                        dict(
                            **config,
                            run=run,
                            method=m,
                            matching_l2=same.max(),
                            sky_l2=sky.max(),
                            worst_window=int(sky.argmax() // 4),
                            plane=["XX", "YY", "ReXY", "ImXY"][sky.argmax() % 4],
                        )
                    )
            if run == "cpu":
                continue
            if run == "run0":
                hashes = info["hashes"]
            else:
                require(
                    info["hashes"] == hashes, "image changed between processes " + tag
                )
            for mode in times:
                methods = expected if mode == "api" else METHODS
                rows = info[mode]
                require(len(rows) == 12 * len(methods), "sample count")
                for j in range(12):
                    current = [r for r in rows if r["round"] == j]
                    require(
                        {r["method"] for r in current} == methods
                        and {r["slot"] for r in current} == set(range(len(methods))),
                        "round/slot mismatch",
                    )
                for r in rows:
                    require(np.isfinite(r["ms"]) and r["ms"] > 0, "time")
                    samples.append(dict(case=tag, run=run, mode=mode, **r))
                for m in sorted(methods):
                    a = [r["ms"] for r in rows if r["method"] == m]
                    q = np.quantile(a, [0.1, 0.5, 0.9])
                    quantiles.append(
                        dict(
                            **config,
                            run=run,
                            mode=mode,
                            method=m,
                            p10=q[0],
                            p50=q[1],
                            p90=q[2],
                        )
                    )
                    times[mode].setdefault(m, []).append(q[1])
        for mode, values in times.items():
            ms = {k: np.median(a) for k, a in values.items()}
            best = min((k for k in ms if k.startswith("fx_")), key=ms.get)
            row = dict(**config, mode=mode, best_fx=best, fx_ms=ms[best])
            for m in sorted(METHODS | {"fx_old", "fft_old", "fft_64", "fft_replan"}):
                row[m] = ms.get(m, "")
            for m in ("fft_dense", "fft_sparse", "project_joint", "project_3d"):
                row[m + "_vs_fx"] = ms[best] / ms[m]
            summary.append(row)
            if mode == "api":
                print(
                    tag,
                    best,
                    *[
                        round(float(row[k]), 3)
                        for k in (
                            "fx_ms",
                            "fft_dense",
                            "fft_sparse",
                            "project_joint",
                            "project_3d",
                            "fft_dense_vs_fx",
                        )
                    ],
                )
    out.mkdir(exist_ok=True, parents=True)
    for f, rows in [
        ("samples", samples),
        ("quantiles", quantiles),
        ("summary", summary),
        ("errors", errors),
    ]:
        write(out, f + ".csv", rows)
    provenance["inputs"] = {
        k: read(data / "inputs" / (k + ".json")) for k in ("aavs2", "tart")
    }
    (out / "metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        len(samples),
        "samples, maximum same-response relative L2",
        max(r["matching_l2"] for r in errors),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    score(a.data, a.out)
