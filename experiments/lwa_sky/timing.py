"""Time repeated host voltage to host 256-grid images, with cached geometry."""

from pathlib import Path
import argparse
import time
import numpy as np
from north import (
    RADIUS,
    SPACING,
    directions,
    channels,
    coords,
    zenith,
    exact_field,
    CAP,
    padded,
    transferred,
    save_csv,
    project,
    raw_covariance,
)
from tilt import tangent, prepare
from bounded_cuda import CudaImager, torch
from field_imager import configure


def run(root, out, device):
    print(configure(device))
    lm, _ = directions(256, SPACING, RADIUS)
    m, b = channels(root / "lwa_120.tbn", 120, [24])
    x = coords(m["enu"], m["hz"][24])
    local, xy, r = tangent(x, lm)
    ap = transferred(x, RADIUS, budget=CAP)
    normal = transferred(local, r, budget=CAP)
    v = zenith(b[0], x)
    u = zenith(b[0], local)
    jobs = {
        "exact": (CudaImager(padded(ap, 256), device, exact_xyz=x).image, v),
        "pad256": (CudaImager(padded(ap, 256), device).image, v),
        "pad128": (prepare(ap, lm, device), v),
        "tilt128": (prepare(normal, xy, device), u),
    }
    rows = []
    for length in (32, 3125):
        ref = project(exact_field(x, lm), raw_covariance(v[:length]))
        results = {}
        for name, (f, s) in jobs.items():
            for _ in range(3):
                results[name] = f(s[:length])
        rng = np.random.default_rng(712)
        # All methods synchronize with the copy to host.
        for i in range(15):
            for name in rng.permutation(list(jobs)):
                f, s = jobs[name]
                t = time.perf_counter()
                im = f(s[:length])
                dt = time.perf_counter() - t
                score = im[:, :2].mean(1)
                truth = ref[:, :2].mean(1)
                rows.append(
                    dict(
                        samples=length,
                        method=name,
                        repetition=i,
                        ms=dt * 1000,
                        error=np.linalg.norm(score - truth) / np.linalg.norm(truth),
                    )
                )
        for name in jobs:
            ms = [
                z["ms"] for z in rows if z["samples"] == length and z["method"] == name
            ]
            print(length, name, np.percentile(ms, [10, 50, 90]), flush=True)
    save_csv(out / "timing.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.raw, args.out, args.device)
