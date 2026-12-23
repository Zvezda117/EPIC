"""All-channel model and CUDA errors with matched and published references separated."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import scipy
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE.parent / "epic_widefield"),
    str(HERE.parent / "ascend/field_study"),
]
from replay import configure, sha, sources
from field_imager import FieldImager
from field_kernel import C, design, directions, exact_field
from bounded_window import design_window, window_coefficients, BETA, BETA6
from models import PLANES, project, save_csv

FILES = {
    "Ghana-Aug": "tart-all-513",
    "AAVS2": "aavs2-all-32",
    "AAVS2-tail": "aavs2-tail",
    "Ghana-May": "ghana",
    "Bangladesh": "bd-iub",
    "Mauritius": "mu-udm",
}
METHODS = (
    "gaussian",
    "kb",
    "kb6",
    "kb_ls",
    "kb6_ls",
    "radial",
    "square",
    "edge",
    "edge24",
)
DEVICE = ("square", "edge", "edge24")


def fx_library():
    explicit = os.environ.get("EPIC_FX_LIBRARY")
    return Path(explicit).expanduser().resolve() if explicit else ROOT / "src/fx/libepic_fx.so"


def aperture(xyz, method):
    if method == "gaussian":
        return design(xyz)
    if method in ("edge", "edge24"):
        return design_window(xyz, edge=True, budget=6 if method == "edge" else 24)
    return design_window(xyz, method)


def errors(got, ref):
    if (
        got.shape != ref.shape
        or not np.isfinite(got).all()
        or not np.isfinite(ref).all()
    ):
        raise ValueError("invalid or mismatched image")
    norm = np.linalg.norm(ref, axis=0)
    nz = norm > 0
    if not nz.any() or np.any(got[:, ~nz] != 0):
        raise ValueError("null reference or spurious power")
    ratios = np.zeros_like(norm, dtype=float)
    ratios[nz] = np.linalg.norm(got[:, nz] - ref[:, nz], axis=0) / norm[nz]
    return ratios


def summarize(rows):
    grouped = defaultdict(dict)
    for r in rows:
        key = r["dataset"], r["method"]
        idx = r["ch"], r["plane"]
        if idx in grouped[key]:
            raise ValueError("duplicate measurement")
        grouped[key][idx] = r
    out = []
    for (dataset, method), records in grouped.items():
        by_ch = defaultdict(list)
        for (ch, _), row in records.items():
            by_ch[ch].append(row["total"])
        vals = [max(a) for a in by_ch.values()]
        worst = max(records.values(), key=lambda r: r["total"])
        gaps = [r["matched"] for r in records.values() if r["matched"] is not None]
        out.append(
            dict(
                dataset=dataset,
                method=method,
                channels=len(vals),
                median=np.median(vals),
                p95=np.percentile(vals, 95),
                worst=max(vals),
                ch=worst["ch"],
                plane=worst["plane"],
                matched=max(gaps, default=None),
            )
        )
    return out


def covariance(v):
    x, y = v.astype(complex).transpose(2, 0, 1)
    return np.stack([a.T @ b.conj() / len(v) for a, b in ((x, x), (y, y), (x, y))])


def run(data, output, station, device):
    tag = FILES[station]
    path = data / "inputs" / (tag + ".npz")
    base = data / "baseline" / ("tart" if tag == "tart-all-513" else tag)
    meta = json.loads((base / "run.json").read_text())
    cfg = configure(device)
    if (
        meta["sha256"] != sha(path)
        or meta["device"] != device
        or meta["source_sha256"] != sources(device)
        or meta["cuda_library_sha256"] != sha(fx_library())
        or meta["gpu"] != cfg["gpu"]
    ):
        raise ValueError("incompatible baseline")
    with np.load(path) as z:
        voltage, enu, freq = z["voltage"], z["enu_m"], z["freq_hz"]
    dual = station.startswith("AAVS2")
    if (
        voltage.shape[1:] != (len(freq), len(enu), 2)
        or len(freq) != (32 if dual else 513)
        or len(meta["cases"]) != len(freq)
    ):
        raise ValueError("missing channels")
    refpath = data / "inputs/published.npy"
    pub = np.load(refpath, mmap_mode="r") if station == "AAVS2" else None
    lm, _ = directions(64, 0.5, 45.0)
    rows = []
    images = np.empty((len(freq), len(DEVICE), len(lm), 4), dtype="f")
    for ch, hz in enumerate(freq):
        v = np.ascontiguousarray(voltage[:, ch])
        xyz = (enu - enu.mean(0)) * (hz / C)
        cov = covariance(v)
        ideal = exact_field(xyz, lm)
        ref = project(ideal, pub[ch] if pub is not None else cov)
        active = 4 if dual else 1
        np.testing.assert_array_equal(
            np.linalg.norm(ref, axis=0) > 0, np.arange(4) < active
        )

        def collect(method, im, model=None):
            total = errors(im, ref)
            gap = errors(im, model) if model is not None else [None] * 4
            if model is not None and max(gap) >= 1e-4:
                raise ValueError((station, ch, method, gap))
            for p in range(active):
                rows.append(
                    dict(
                        dataset=station,
                        ch=ch,
                        hz=hz,
                        method=method,
                        plane=PLANES[p],
                        total=total[p],
                        matched=gap[p],
                        ref_norm=np.linalg.norm(ref[:, p]),
                    )
                )

        case = meta["cases"][ch]
        old = base / f"ch{ch:03d}.npz"
        if case["ch"] != ch or sha(old) != case["sha256"]:
            raise ValueError("corrupt baseline")
        with np.load(old) as z:
            np.testing.assert_array_equal(z["lm"], lm)
            if z["hz"] != hz or z["ch"] != ch:
                raise ValueError("unexpected channel")
            collect(
                "fx_cuda", z["cuda_fx"], project(ideal, cov) if pub is not None else ref
            )
            previous = z["image"]
        for method in METHODS:
            ap = aperture(xyz, method)
            model = project(ap.response(lm), cov)
            collect(method, model)
            if method == "gaussian":
                collect("gaussian_cuda", previous, model)
            if method in DEVICE:
                im = FieldImager(ap, device).image(v, block=64)
                images[ch, DEVICE.index(method)] = im
                collect(method + "_cuda", im, model)
        if ch % 64 == 0:
            print(station, ch, flush=True)
    dest = data / "images" / (tag + ".npy")
    dest.parent.mkdir(exist_ok=True)
    np.save(dest, images)
    save_csv(output / (tag + ".csv"), rows)
    return rows, dict(
        input_sha256=sha(path),
        baseline_sha256=sha(base / "run.json"),
        images_sha256=sha(dest),
        shape=voltage.shape,
        reference_sha256=sha(refpath) if pub is not None else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    info = configure(args.device)
    info.update(
        device=args.device,
        methods=DEVICE,
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        beta=BETA,
        beta6=BETA6,
        inputs={},
        sources=sources(args.device),
        cuda_library_sha256=sha(fx_library()),
    )
    for f in (
        HERE / "study.py",
        HERE / "tart.py",
        HERE / "prepare.py",
        ROOT / "src/python/bounded_window.py",
        HERE.parent / "ascend/field_study/models.py",
        HERE / "tart_sources.json",
    ):
        info["sources"][str(f.relative_to(ROOT))] = sha(f)
    info["windows"] = {
        k: window_coefficients(
            k == "radial", 24 if k == "edge24" else 6, k.startswith("edge")
        )
        for k in ("radial", "square", "edge", "edge24")
    }
    results = []
    for station in FILES:
        rows, record = run(args.data, args.out, station, args.device)
        info["inputs"][station] = record
        results.extend(rows)
        print(
            [(r["method"], round(100 * r["worst"], 5)) for r in summarize(rows)],
            flush=True,
        )
    save_csv(args.out / "summary.csv", summarize(results))
    save_csv(
        args.out / "nominal.csv",
        summarize([r for r in results if abs(r["hz"] - 1575420000) <= 1250000]),
    )
    (args.out / "run.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
