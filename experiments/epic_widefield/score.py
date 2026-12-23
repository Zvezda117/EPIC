"""Audit calibrated inputs and measure end-to-end and matched-response errors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

from replay import ROOT, sha, sources
from synthetic import covariance
from field_kernel import C, design, directions

FIELD = ROOT / "experiments/ascend/field_study"
sys.path.insert(0, str(FIELD))
from models import PLANES, DIRECTIONS, FIELDS, exact, project, save_csv
from study import records, summarize

FILES = {
    "TART": "tart-all-513",
    "AAVS2": "aavs2-all-32",
    "AAVS2-tail": "aavs2-tail",
    "9178": "9178",
    "LWAPlane": "LWAPlane",
    "LWAZenith": "LWAZenith",
}


def validate(path, source, kind, n):
    meta = json.loads((path / "run.json").read_text())
    if (
        sha(source) != meta["sha256"]
        or meta["source_sha256"] != sources(meta["device"])
        or meta["device"].split(":")[0] != kind
        or meta["shape"][1] != n
        or meta["fft"]
        != {"cpu": "torch.fft-cpu", "npu": "ASDSIP", "cuda": "cuFFT"}[kind]
        or (kind == "npu" and meta["hf32"])
    ):
        raise ValueError(f"input, device or code mismatch {path}")
    if [a["ch"] for a in meta["cases"]] != list(range(n)):
        raise ValueError(f"incomplete band {path}")
    for case in meta["cases"]:
        f = path / f"ch{case['ch']:03d}.npz"
        if case["file"] != f.name or sha(f) != case["sha256"]:
            raise ValueError(f"corrupt output {f}")
    return meta


def tasks(archive, old, base, devices):
    audit = {}
    for station, fn in FILES.items():
        synth = station == fn
        src = (base if synth else old) / "inputs" / (fn + ".npz")
        with np.load(src) as z:
            freq = z["freq_hz"]
            enu = z["enu_m"]
            grid = z["grid"].tolist() if synth else [64, 0.5, 45.0]
            origin = z["origin"] if synth else enu.mean(0)
        for kind in devices:
            meta = validate(base / kind / fn, src, kind, len(freq))
            if meta["grid"] != grid:
                raise ValueError("different grid")
        if station == "AAVS2-tail":
            with np.load(old / "inputs/tail-reference.npz") as z:
                np.testing.assert_array_equal(z["hz"], freq)
                np.testing.assert_array_equal(z["enu"], enu)
                cov = z["R"]
            if len(cov) != 32:
                raise ValueError("tail reference incomplete")
            for ch, hz in enumerate(freq):
                yield station, ch, hz, enu, origin, grid, cov[ch], None, base, devices
        if synth:
            with np.load(src) as z:
                v = z["voltage"][:, 0]
            yield (
                station,
                0,
                freq[0],
                enu,
                origin,
                grid,
                covariance(v),
                None,
                base,
                devices,
            )
    for station, ch, hz, enu, _, cov, ref, *_ in records(archive, audit):
        if station in ("TART", "AAVS2"):
            yield (
                station,
                ch,
                hz,
                enu,
                enu.mean(0),
                [64, 0.5, 45.0],
                cov,
                ref[FIELDS[45]],
                base,
                devices,
            )


def compute(case):
    station, ch, hz, enu, origin, grid, cov, ref, base, devices = case
    grid = (int(grid[0]), *grid[1:])
    lm, _ = directions(*grid)
    xyz = (enu - origin) * (hz / C)
    target = project(exact(xyz, lm), cov)
    if ref is not None:
        np.testing.assert_array_equal(lm, DIRECTIONS[FIELDS[45]])
        np.testing.assert_allclose(target, ref, rtol=1e-10, atol=1e-8)
    else:
        ref = target
    methods = {}
    for name, kw in [
        ("planar", dict(use_w=False)),
        ("flat", dict(taper=0)),
        ("joint", {}),
    ]:
        a = design(xyz, *grid, **kw)
        methods[name] = project(a.response(lm), cov)
    methods["ideal_plane"] = project(exact(xyz * [1, 1, 0], lm), cov)
    cols = ref.shape[1]
    for kind in devices:
        with np.load(base / kind / FILES[station] / f"ch{ch:03d}.npz") as z:
            np.testing.assert_array_equal(z["lm"], lm)
            if (
                z["hz"] != hz
                or z["ch"] != ch
                or z["image"].shape != (len(lm), 4)
                or np.any(z["image"][:, cols:])
            ):
                raise ValueError(f"bad product {station}, {ch}")
            methods[kind] = z["image"][:, :cols].astype(float)
            if kind == "cuda":
                methods["native_fx"] = z["cuda_fx"][:, :cols].astype(float)
    rows = []
    for radius in [25, 45] if grid[-1] == 45 else [grid[-1]]:
        choose = (lm**2).sum(1) <= np.sin(np.deg2rad(radius)) ** 2
        for key, img in methods.items():
            matched = (
                methods["joint"]
                if key in devices
                else ref
                if key == "native_fx"
                else None
            )

            def norm(a):
                return np.linalg.norm(a[choose], axis=0)

            ratios = norm(img - ref) / norm(ref)
            if not np.all(np.isfinite(ratios)):
                raise ValueError("invalid residual")
            gaps = (
                norm(img - matched) / norm(matched)
                if matched is not None
                else [None] * cols
            )
            for i, plane in enumerate(PLANES[:cols]):
                if gaps[i] is not None and not (0 <= gaps[i] < 1e-4):
                    raise ValueError((station, ch, key, plane, gaps[i]))
                rows.append(
                    dict(
                        station=station,
                        ch=ch,
                        hz=hz,
                        radius=radius,
                        pixels=int(choose.sum()),
                        grid=key,
                        plane=plane,
                        total_l2=ratios[i],
                        matched_l2=gaps[i],
                        reference_norm=norm(ref)[i],
                        residual_norm=norm(img - ref)[i],
                    )
                )
    return rows


def run(archive, old, base, out, devices):
    out.mkdir(exist_ok=True, parents=True)
    cases = list(tasks(archive, old, base, devices))
    if len(cases) != 580:
        raise ValueError("missing references")
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = [r for group in pool.map(compute, cases, chunksize=3) for r in group]
    save_csv(out / "channels.csv", rows)
    summary = summarize(rows)
    save_csv(out / "summary.csv", summary)
    # Historical device measurements on these same references and sky pixels.
    with (FIELD / "results/device_summary.csv").open() as f:
        baseline = [
            dict(r)
            for r in csv.DictReader(f)
            if r["grid"] in ("cubic64_corrected", "cubic128")
            and r["radius"] in ("25", "45")
            and r["plane"] == "all"
        ]
    save_csv(
        out / "comparison.csv", baseline + [r for r in summary if r["plane"] == "all"]
    )
    for s in summary:
        if s["plane"] == "all" and s["radius"] != 25:
            print(
                s["station"],
                s["grid"],
                s["passed"],
                s["count"],
                "%.6f%%" % (100 * s["worst"]),
            )
    for key in devices:
        print(
            key, "worst matched", max(r["matched_l2"] for r in rows if r["grid"] == key)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("archive", "old", "base", "out"):
        p.add_argument(a, type=Path)
    p.add_argument(
        "--devices", nargs="+", choices=["cpu", "cuda", "npu"], default=["cpu", "npu"]
    )
    a = p.parse_args()
    run(a.archive, a.old, a.base, a.out, a.devices)
