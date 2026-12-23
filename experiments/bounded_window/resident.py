"""Matched CUDA Graph timing for fixed device input/output and static geometry."""

import argparse
from pathlib import Path

import numpy as np
import torch

from study import (
    C,
    FILES,
    aperture,
    configure,
    covariance,
    directions,
    errors,
    exact_field,
    project,
    save_csv,
)
from bounded_cuda import CudaImager


def capture(method, ap, xyz, x):
    if (
        not x.is_cuda
        or x.dtype != torch.complex64
        or not x.is_contiguous()
        or x.ndim != 3
        or not len(x)
        or x.shape[1:] != (len(xyz), 2)
        or len(ap.weights) != len(xyz)
        or method not in ("FX", "FFT", "DFT")
    ):
        raise ValueError(
            "expected contiguous device complex64[T,N,2] and matching geometry"
        )
    if method == "FX":
        lm, _ = directions(ap.size, ap.spacing, ap.radius_deg)
        a = torch.as_tensor(
            exact_field(xyz, lm), dtype=torch.complex64, device=x.device
        )

        def compute():
            left, right = x.permute(2, 1, 0).contiguous().unbind()
            cov = torch.stack([left @ left.mH, right @ right.mH, left @ right.mH])
            cov.diagonal(dim1=-2, dim2=-1).zero_()
            p = ((a @ cov) * a.conj()).sum(-1) / len(x)
            return torch.stack((p[0].real, p[1].real, p[2].real, p[2].imag), -1)

    else:
        im = CudaImager(ap, x.device, exact_xyz=xyz if method == "DFT" else None)

        def compute():
            power = autos = None
            for b in x.split(1024):
                s, u = im._block(b)
                power = s if power is None else power + s
                autos = u if autos is None else autos + u
            if method == "DFT":
                return (power - autos.sum(0)) / len(x)
            return (power * im.corr - im.auto @ autos) / len(x)

    with torch.cuda.device(x.device):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                compute()
        stream.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            result = compute()

    # Keep all addresses (including closure-captured constants and input) alive.
    def replay(_keepalive=compute):
        with torch.cuda.device(x.device):
            graph.replay()
        return result

    return replay


def run(folder, out, device, rep):
    configure(device)
    rows = []
    for station in ("Ghana-Aug", "AAVS2"):
        with np.load(folder / (FILES[station] + ".npz")) as z:
            ch = len(z["freq_hz"]) // 2
            f, enu = z["freq_hz"][ch], z["enu_m"]
            full = np.ascontiguousarray(z["voltage"][:, ch])
        xyz = (enu - enu.mean(0)) * (f / C)
        ap = aperture(xyz, "square")
        lm = directions(64, 0.5, 45.0)[0]
        a = exact_field(xyz, lm)
        approx = ap.response(lm)
        for t in sorted({8, 32, 64, 128, 256, 512, 1024, len(full)}):
            v = full[:t]
            x = torch.as_tensor(v, device=device)
            jobs = {k: capture(k, ap, xyz, x) for k in ("FX", "DFT", "FFT")}
            cov = covariance(v)
            ref = {"FX": project(a, cov), "FFT": project(approx, cov)}
            ref["DFT"] = ref["FX"]
            events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for r in range(15):
                keys = list(jobs)
                j = (r + rep) % 3
                for slot, key in enumerate(keys[j:] + keys[:j]):
                    events[0].record()
                    for _ in range(20):
                        image = jobs[key]()
                    events[1].record()
                    events[1].synchronize()
                    ms = events[0].elapsed_time(events[1]) / 20
                    gap = max(errors(image.cpu().numpy(), ref[key]))
                    if gap >= 1e-4:
                        raise ValueError((station, t, key, gap))
                    if r >= 3:
                        rows.append(
                            dict(
                                dataset=station,
                                frames=t,
                                method=key,
                                rep=rep,
                                cycle=r - 3,
                                slot=slot,
                                ms=ms,
                                matched=gap,
                            )
                        )
            print(station, t, rep, flush=True)
            del jobs
    save_csv(out / f"resident-{rep}.csv", rows)


if __name__ == "__main__":
    import csv
    from measure import quantiles

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rep", type=int, choices=[0, 1, 2])
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.rep is not None:
        run(a.inputs, a.out, a.device, a.rep)
    else:
        samples = []
        for rep in range(3):
            with (a.out / f"resident-{rep}.csv").open() as f:
                for r in csv.DictReader(f):
                    samples.append(dict(r, rep=int(r["rep"]), ms=float(r["ms"])))
        save_csv(a.out / "resident_samples.csv", samples)
        save_csv(a.out / "resident.csv", quantiles(samples))
