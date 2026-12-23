"""Exploratory equal-budget real-data transfer and fixed-aperture density sweep."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from study import (
    C,
    FILES,
    PLANES,
    aperture,
    configure,
    covariance,
    directions,
    errors,
    exact_field,
    project,
    save_csv,
)
from bounded_window import design_window
from bounded_cuda import CudaImager
from resident import capture


def array_case(n, t, seed):
    if not 1 <= n <= 1024 or not 1 <= t <= 256:
        raise ValueError("fixed candidate array has 1024 sites and 256 samples")
    rng = np.random.default_rng(seed)
    u = 0.85 * (np.arange(32) - 15.5)
    xy = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    xy += rng.uniform(-0.15, 0.15, xy.shape)
    xyz = rng.permutation(np.column_stack((xy, rng.uniform(-0.075, 0.075, 1024))))
    v = rng.standard_normal((256, 1024, 2, 2)).astype("f").view("c8")[..., 0]
    return xyz[:n], np.ascontiguousarray(v[:t, :n])


def voltage_oracle(a, v):
    """FP64 direct steering and self removal in the time domain."""
    x, y = v.astype(complex).transpose(2, 0, 1)
    u, w = a @ x.T, a @ y.T

    def power(i, j, l, r):
        return (i * j.conj()).mean(1) - abs(a) ** 2 @ (l * r.conj()).mean(0)

    z = power(u, w, x, y)
    return np.column_stack(
        (power(u, u, x, x).real, power(w, w, y, y).real, z.real, z.imag)
    )


def matched_windows(xyz):
    kb = design_window(xyz, "kb_ls")
    budget = kb.inverse(np.array([[np.sqrt(0.5), 0.0]]))[0] ** 2
    return {
        "KB-LS": kb,
        "Square": design_window(xyz, budget=budget),
        "Edge": design_window(xyz, budget=budget, edge=True),
    }


def transfer(inputs, out, device):
    lm = directions(64, 0.5, 45.0)[0]
    rows = []
    for station in ("AAVS2", "AAVS2-tail"):
        with np.load(inputs / (FILES[station] + ".npz")) as z:
            enu, hz, v = z["enu_m"], z["freq_hz"], z["voltage"]
        pub = (
            np.load(inputs / "published.npy", mmap_mode="r")
            if station == "AAVS2"
            else None
        )
        for ch, f in enumerate(hz):
            xyz = (enu - enu.mean(0)) * (f / C)
            x = np.ascontiguousarray(v[:, ch])
            cov = covariance(x)
            ideal = project(exact_field(xyz, lm), pub[ch] if pub is not None else cov)
            for method, ap in matched_windows(xyz).items():
                got = CudaImager(ap, device).image(x)
                gap = errors(got, project(ap.response(lm), cov))
                total = errors(got, ideal)
                if max(gap) >= 1e-4:
                    raise ValueError("CUDA implementation error")
                for k, plane in enumerate(PLANES):
                    rows.append(
                        dict(
                            dataset=station,
                            ch=ch,
                            method=method,
                            plane=plane,
                            matched=gap[k],
                            total=total[k],
                        )
                    )
        print(station, "matched budget", flush=True)
    save_csv(out / "equal_budget.csv", rows)


def density(rep, out, device):
    seed = 20261223 + rep
    rows = []
    lm = directions(64, 0.5, 45.0)[0]
    for n in (128, 256, 512, 768, 1024):
        for t in (64, 256):
            xyz, v = array_case(n, t, seed)
            x = torch.as_tensor(v, device=device)
            ap = aperture(xyz, "square")
            ideal = voltage_oracle(exact_field(xyz, lm), v)
            approx = voltage_oracle(ap.response(lm), v)
            jobs = {k: capture(k, ap, xyz, x) for k in ("FX", "DFT", "FFT")}
            checks = {}
            for k, fn in jobs.items():
                im = fn().cpu().numpy()
                gap = max(errors(im, approx if k == "FFT" else ideal))
                if gap >= 1e-4:
                    raise ValueError((n, k, gap))
                checks[k] = (gap, max(errors(im, ideal)))
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for r in range(15):
                keys = list(jobs)
                j = (r + rep) % 3
                for slot, k in enumerate(keys[j:] + keys[:j]):
                    events[0].record()
                    for _ in range(10):
                        jobs[k]()
                    events[1].record()
                    events[1].synchronize()
                    ms = events[0].elapsed_time(events[1]) / 10
                    if r >= 3:
                        rows.append(
                            dict(
                                n=n,
                                frames=t,
                                seed=seed,
                                cycle=r - 3,
                                slot=slot,
                                method=k,
                                ms=ms,
                                matched=checks[k][0],
                                total=checks[k][1],
                            )
                        )
            print(n, t, seed, flush=True)
            del jobs, fn
    save_csv(out / f"density-{rep}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rep", choices=[0, 1, 2], type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    configure(a.device)
    if a.rep is not None:
        density(a.rep, a.out, a.device)
    else:
        rows = []
        for rep in range(3):
            with (a.out / f"density-{rep}.csv").open() as f:
                rows.extend(csv.DictReader(f))
        save_csv(a.out / "density.csv", rows)
        transfer(a.inputs, a.out, a.device)
