"""Select a cached imaging path from two timings. No data-dependent geometry fitting."""

from pathlib import Path
import argparse, gc, time
import numpy as np
from north import (
    RADIUS,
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
from imaging import data, configure
from bounded_cuda import CudaImager, torch

CAL = (32, 1024)
VALID = (64, 128, 192, 256, 384, 512, 768, 1536, 2048)
METHODS = ("exact", "pad256", "resample")
LIMIT = 0.001


def inputs(raw, sky, name):
    if name == "LWA1":
        m, b = channels(raw / "lwa_1800.tbn", 1800, [24])
        x = coords(m["enu"], m["hz"][24])
        return x, zenith(b[0], x), RADIUS, b[0]
    x, _, _, v, _ = data(sky, name)
    return x, v[:2048].copy(), 55.0, None


def select(cal, n, limit=np.inf):
    a, b = CAL
    predictions = {}
    for method in METHODS:
        lo, hi = [cal[j, method] for j in CAL]
        if max(lo["mean_error"], hi["mean_error"]) <= limit:
            predictions[method] = lo["ms"] + (hi["ms"] - lo["ms"]) * (n - a) / (b - a)
    return min(predictions, key=predictions.get)


def profile(raw, sky, station, device):
    x, v, r, original = inputs(raw, sky, station)
    lm, _ = directions(256, np.sqrt(0.125) / np.sin(np.deg2rad(r)), r)
    jobs = {}
    setup = {}
    for method in METHODS:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        u = v
        if method == "resample":
            pos, xy, angle = (x, lm, r) if original is None else tangent(x, lm)
            f = prepare(transferred(pos, angle, budget=CAP), xy, device)
            if original is not None:
                u = zenith(original, pos)
        else:
            ap = padded(transferred(x, r, budget=CAP), 256)
            f = CudaImager(ap, device, exact_xyz=x if method == "exact" else None).image
        jobs[method] = f, u
        torch.cuda.synchronize()
        setup[method] = dict(
            build_ms=1e3 * (time.perf_counter() - start),
            persistent_mib=(torch.cuda.memory_allocated() - before) / 2**20,
        )
    ref_field = exact_field(x, lm)
    stats = {}
    runs = []
    picks = []
    rng = np.random.default_rng(20261223)
    for n in CAL + VALID:
        ref = project(ref_field, raw_covariance(v[:n]))
        for method, (f, u) in jobs.items():
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            for _ in range(3):
                y = f(u[:n])
            scratch = (torch.cuda.max_memory_allocated() - before) / 2**20
            change = y - ref
            err = np.linalg.norm(change[:, :2].mean(1)) / np.linalg.norm(
                ref[:, :2].mean(1)
            )
            per = max(np.linalg.norm(change, axis=0) / np.linalg.norm(ref, axis=0))
            stats[n, method] = dict(
                station=station,
                method=method,
                samples=n,
                calibration=int(n in CAL),
                mean_error=err,
                max_plane_error=per,
                scratch_mib=scratch,
                **setup[method]
            )
        ms = {key: [] for key in jobs}
        for i in range(11):
            for key in rng.permutation(METHODS):
                f, u = jobs[key]
                start = time.perf_counter()
                f(u[:n])
                elapsed = (time.perf_counter() - start) * 1000
                ms[key].append(elapsed)
                runs.append(
                    dict(
                        station=station, method=key, samples=n, iteration=i, ms=elapsed
                    )
                )
        for key in METHODS:
            low, median, high = np.percentile(ms[key], [10, 50, 90])
            stats[n, key].update(ms=median, p10=low, p90=high)
        if n in VALID:
            for mode, cut in [("time", np.inf), ("accuracy", LIMIT)]:
                choice = select(stats, n, cut)
                best = min(
                    (k for k in METHODS if stats[n, k]["mean_error"] <= cut),
                    key=lambda k: stats[n, k]["ms"],
                )
                row = stats[n, choice]
                picks.append(
                    dict(
                        station=station,
                        samples=n,
                        policy=mode,
                        choice=choice,
                        fastest=best,
                        ratio=row["ms"] / stats[n, best]["ms"],
                        ms=row["ms"],
                        mean_error=row["mean_error"],
                        meets=int(row["mean_error"] <= cut),
                    )
                )
        print(station, n, *(round(stats[n, k]["ms"], 3) for k in METHODS), flush=True)
    return list(stats.values()), runs, picks


def run(raw, sky, out, device):
    configure(device)
    torch.empty(1, device=device)
    stats = []
    runs = []
    picks = []
    for station in ["LWA1", "EDA2", "AAVS2"]:
        a, b, c = profile(raw, sky, station, device)
        stats += a
        runs += b
        picks += c
        gc.collect()
    save_csv(out / "paths.csv", stats)
    save_csv(out / "path_times.csv", runs)
    save_csv(out / "choices.csv", picks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("sky", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.raw, args.sky, args.out, args.device)
