"""Host-to-host timings with the same physical power subtraction on several output grids."""

from pathlib import Path
import argparse, gc, time, sys, json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lwa_sky"))
from north import (
    directions,
    transferred,
    CAP,
    padded,
    raw_covariance,
    save_csv,
    exact_field,
    project,
)
from schedule import inputs
from tilt import tangent, prepare
from lag_power import Accumulator, Reader
from imaging import configure
from bounded_cuda import CudaImager, torch

LENGTHS = (32, 1024, 64, 128, 192, 256, 384, 512, 768, 1536, 2048)
SIZES = (64, 128, 256, 512)


def dev_mib():
    return torch.cuda.memory_allocated() / 2**20


def build(call):
    torch.cuda.synchronize()
    mem = dev_mib()
    t = time.perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, (time.perf_counter() - t) * 1000, dev_mib() - mem


def checked(f):
    def run(v):
        v = np.ascontiguousarray(v, dtype="c8")
        if not np.isfinite(v).all():
            raise ValueError("invalid input")
        y = f(v)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite output")
        return y

    return run


def reader_job(acc, readers):
    def run(v):
        s = acc(v)
        out = [reader(s).cpu().numpy() for reader in readers]
        if not all(np.isfinite(y).all() for y in out):
            raise ValueError("nonfinite output")
        return out

    return run


def compare(y, ref):
    delta = y.astype(float) - ref
    z = np.linalg.norm(delta, axis=0) / np.linalg.norm(ref, axis=0)
    return np.linalg.norm(delta[:, :2].mean(1)) / np.linalg.norm(
        ref[:, :2].mean(1)
    ), max(z)


def reference(field, cv):
    # Same CPU FP64 project() as the previous study, evaluated in strips.
    return np.vstack(
        [project(field[j : j + 8192], cv) for j in range(0, len(field), 8192)]
    )


def experiment(root, name, device, out, reps):
    x, v, r, raw = inputs(root / "archive-search", root / "sky", name)
    step = np.sqrt(0.125) / np.sin(np.deg2rad(r))
    base = transferred(x, r, budget=CAP)
    if raw is None:
        ap, u = base, v
    else:
        from north import zenith

        pos, _, radius = tangent(x, np.zeros((1, 2)))
        ap = transferred(pos, radius, budget=CAP)
        u = zenith(raw, pos)
    acc, abuild, amib = build(lambda: Accumulator(ap, device))
    records = []
    summary = []
    quality = []
    readers = []
    rng = np.random.default_rng(384)
    targets = (32, 1024, 2048)
    cov = {n: raw_covariance(v[:n]) for n in LENGTHS}
    alt_cov = cov if raw is None else {n: raw_covariance(u[:n]) for n in LENGTHS}
    for size in SIZES:
        print(name, size, flush=True)
        lm, idx = directions(size, step, r)
        xy = lm if raw is None else tangent(x, lm)[1]
        reader, cost, mib = build(
            lambda: Reader(ap, xy, size, idx if raw is None else None, device)
        )
        readers.append(reader)
        methods = {"lag": (reader_job(acc, [reader]), u, cost + abuild, mib + amib)}
        direct = padded(base, size)
        for method, setup, samples in [
            ("dft", lambda: CudaImager(direct, device, exact_xyz=x).image, v),
            ("fft", lambda: CudaImager(direct, device).image, v),
            ("dense", lambda: checked(prepare(ap, xy, device)), u),
        ]:
            f, wait, mem = build(setup)
            methods[method] = f, samples, wait, mem
            del f
        field = exact_field(x, lm)
        fit = ap.response(xy)
        planar = fit if raw is None else base.response(lm)
        for n in LENGTHS:
            ref = reference(field, cov[n])
            fitref = reference(fit, alt_cov[n])
            planarref = fitref if raw is None else reference(planar, cov[n])
            computed = {}
            for key, (fun, w, _, _) in methods.items():
                vals = fun(w[:n])
                computed[key] = vals[0] if key == "lag" else vals
            for key, im in computed.items():
                mean, peak = compare(im, ref)
                cross = compare(im, computed["dense"])[1]
                same = ref if key == "dft" else planarref if key == "fft" else fitref
                quality.append(
                    dict(
                        station=name,
                        size=size,
                        n=n,
                        method=key,
                        mean_error=mean,
                        worst=peak,
                        vs_dense=cross,
                        same_kernel=compare(im, same)[1],
                    )
                )
        del field, computed, fit, planar
        for n in LENGTHS:
            sampled = {}
            mems = {}
            for key, (fn, w, _, _) in methods.items():
                torch.cuda.reset_peak_memory_stats()
                before = dev_mib()
                for _ in range(2):
                    fn(w[:n])
                mems[key] = torch.cuda.max_memory_allocated() / 2**20 - before
                sampled[key] = []
            for j in range(reps):
                for key in rng.permutation(list(methods)):
                    f, w, _, _ = methods[key]
                    start = time.perf_counter()
                    got = f(w[:n])
                    elapsed = (time.perf_counter() - start) * 1e3
                    if not np.isfinite(got).all():
                        raise ValueError(key)
                    sampled[key].append(elapsed)
                    records.append(
                        dict(
                            station=name,
                            size=size,
                            n=n,
                            method=key,
                            repeat=j,
                            ms=elapsed,
                        )
                    )
            for key, times in sampled.items():
                low, med, high = np.percentile(times, [10, 50, 90])
                summary.append(
                    dict(
                        station=name,
                        size=size,
                        pixels=len(idx),
                        n=n,
                        method=key,
                        build_ms=methods[key][2],
                        persistent_mib=methods[key][3],
                        scratch_mib=mems[key],
                        p10=low,
                        ms=med,
                        p90=high,
                    )
                )
            if n in (32, 128, 1024, 2048):
                print(
                    n,
                    {k: round(np.median(t).item(), 3) for k, t in sampled.items()},
                    flush=True,
                )
        del methods, f, fn, fun
        gc.collect()
    combined = reader_job(acc, readers)
    multi = []
    samples_multi = []
    for n in targets:
        separate = sum(t["ms"] for t in summary if t["n"] == n and t["method"] == "lag")
        prev = sum(t["ms"] for t in summary if t["n"] == n and t["method"] == "dense")
        both = combined(u[:n])
        cross = max(
            compare(z, reader_job(acc, [reader])(u[:n])[0])[1]
            for z, reader in zip(both, readers)
        )
        times = []
        for _ in range(reps):
            start = time.perf_counter()
            combined(u[:n])
            times.append(1000 * (time.perf_counter() - start))
        samples_multi.extend(
            dict(station=name, n=n, repeat=i, ms=t) for i, t in enumerate(times)
        )
        multi.append(
            dict(
                station=name,
                n=n,
                combined_error=cross,
                combined_ms=np.median(times),
                sum_lag_ms=separate,
                sum_dense_ms=prev,
            )
        )
    return summary, records, quality, multi, samples_multi


def run(root, out, device, reps=9):
    out.mkdir(exist_ok=True, parents=True)
    meta = configure(device)
    meta.update(
        torch=str(torch.__version__), repeats=reps, lengths=LENGTHS, grids=SIZES
    )
    (out / "device.json").write_text(json.dumps(meta, indent=2) + "\n")
    tables = {
        k: [] for k in ["density", "repetitions", "accuracy", "reuse", "reuse_samples"]
    }
    for station in ["AAVS2", "LWA1", "EDA2"]:
        for key, items in zip(
            tables, experiment(root, station, device, out, reps), strict=True
        ):
            tables[key] += items
            save_csv(out / (key + ".csv"), tables[key])
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run(args.data, args.out, args.device)
