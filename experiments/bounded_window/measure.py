"""Interleaved, synchronous calibrated host voltage to host image timing."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import triton

from study import (
    C,
    FILES,
    ROOT,
    FieldImager,
    aperture,
    configure,
    covariance,
    directions,
    errors,
    exact_field,
    fx_library,
    project,
    save_csv,
    sha,
)
from bounded_cuda import CudaImager
from lband_fx import FXImager


def orders(keys, rep):
    # Each method occupies every slot three times after four warm-ups.
    return [keys[i:] + keys[:i] for i in [(r + rep) % len(keys) for r in range(16)]]


def quantiles(samples):
    groups = defaultdict(lambda: defaultdict(list))
    for r in samples:
        groups[r["dataset"], r["frames"], r["method"]][r["rep"]].append(r["ms"])
    out = []
    for (station, t, m), by_rep in groups.items():
        if sorted(by_rep) != [0, 1, 2] or any(len(x) != 12 for x in by_rep.values()):
            raise ValueError("need three independent processes of 12 samples")
        times = np.array([by_rep[i] for i in range(3)])
        if not np.isfinite(times).all() or (times < 0).any():
            raise ValueError("invalid timings")
        med = np.median(times, axis=1)
        out.append(
            dict(
                dataset=station,
                frames=t,
                method=m,
                median_ms=np.median(med),
                min_p50=med.min(),
                max_p50=med.max(),
                pooled_p95=np.percentile(times, 95),
            )
        )
    return out


def measure(inputs, rep, device):
    cfg = configure(device)
    rows = []
    for station in ("Ghana-Aug", "AAVS2"):
        path = inputs / (FILES[station] + ".npz")
        with np.load(path) as z:
            hz = z["freq_hz"]
            f = hz[len(hz) // 2]
            enu = z["enu_m"]
            full = np.ascontiguousarray(z["voltage"][:, len(hz) // 2])
        cfg[station] = sha(path)
        xyz = (enu - enu.mean(0)) * (f / C)
        ap = aperture(xyz, "square")
        lm, _ = directions(64, 0.5, 45.0)
        exact = exact_field(xyz, lm)
        approx = ap.response(lm)
        dirs = np.column_stack((lm, np.sqrt(1 - (lm * lm).sum(1))))
        original = FieldImager(ap, device)
        fast = CudaImager(ap, device)
        dft = CudaImager(ap, device, exact_xyz=xyz)
        for frames in sorted({8, 32, 64, 128, 256, 512, 1024, len(full)}):
            v = full[:frames]
            cov = covariance(v)
            ideal, model = project(exact, cov), project(approx, cov)
            with FXImager(
                enu,
                [f],
                dirs,
                [0, 0, 1],
                ntime=frames,
                device=torch.device(device).index,
                remove_autocorr=True,
            ) as fx:
                jobs = {
                    "FX": lambda x: fx.image(x[:, None])[0],
                    "DFT": dft.image,
                    "Torch": original.image,
                    "Triton": fast.image,
                }
                for r, keys in enumerate(orders(list(jobs), rep)):
                    for slot, k in enumerate(keys):
                        torch.cuda.synchronize()
                        start = perf_counter_ns()
                        result = jobs[k](v)
                        torch.cuda.synchronize()
                        ms = (perf_counter_ns() - start) * 1e-6
                        gap = max(
                            errors(result, ideal if k in ("FX", "DFT") else model)
                        )
                        if gap >= 1e-4:
                            raise ValueError((station, frames, k, gap))
                        if r >= 4:
                            rows.append(
                                dict(
                                    dataset=station,
                                    frames=frames,
                                    method=k,
                                    rep=rep,
                                    cycle=r - 4,
                                    slot=slot,
                                    ms=ms,
                                    matched=gap,
                                    total=max(errors(result, ideal)),
                                )
                            )
            print(station, frames, rep, flush=True)
    cfg.update(
        triton=triton.__version__,
        torch=torch.__version__,
        cuda_library_sha256=sha(fx_library()),
        sources={
            str(p.relative_to(ROOT)): sha(p)
            for p in [
                Path(__file__).resolve(),
                ROOT / "src/python/bounded_cuda.py",
                ROOT / "src/python/field_imager.py",
                ROOT / "src/python/bounded_window.py",
            ]
        },
    )
    return dict(config=cfg, samples=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rep", type=int, choices=[0, 1, 2])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.rep is not None:
        record = measure(a.inputs, a.rep, a.device)
        (a.out / f"process{a.rep}.json").write_text(
            json.dumps(record, allow_nan=False) + "\n"
        )
    else:
        records = [
            json.loads((a.out / f"process{i}.json").read_text()) for i in range(3)
        ]
        if not all(x["config"] == records[0]["config"] for x in records):
            raise ValueError("mismatched process configuration")
        samples = sum([x["samples"] for x in records], [])
        save_csv(a.out / "samples.csv", samples)
        save_csv(a.out / "times.csv", quantiles(samples))
        (a.out / "benchmark.json").write_text(
            json.dumps(records[0]["config"], indent=2) + "\n"
        )
