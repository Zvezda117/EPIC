"""45-degree one-channel API times including I/O between host and accelerator."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

from replay import ROOT, sha, sources
from field_kernel import C, design, directions, exact_field
from field_imager import configure, FieldImager


def fx_job(enu, hz, lm, frames, device):
    xyz = (enu - enu.mean(0)) * (hz / C)
    if device.startswith("cuda"):
        from lband_fx import FXImager

        dirs = np.column_stack((lm, np.sqrt(1 - (lm**2).sum(1))))
        fx = FXImager(
            enu,
            [hz],
            dirs,
            [0, 0, 1],
            ntime=frames,
            device=torch.device(device).index,
            remove_autocorr=True,
        )
        return lambda v: fx.image(v[:, None])[0]
    sys.path.insert(0, str(ROOT / "src/ascend"))
    from dual_imager import covariance_sums, fx_image

    def upload(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    a = exact_field(xyz, lm)
    pair = (upload(a.real), upload(a.imag))

    def fx(v):
        if not np.isfinite(v).all():
            raise ValueError("nonfinite voltage")
        cov = covariance_sums(upload(v.real), upload(v.imag)) / len(v)
        image = fx_image(cov, pair, True).cpu().numpy()
        if not np.isfinite(image).all():
            raise ValueError("nonfinite image")
        return image

    return fx


def run(data, out, device, rep):
    meta = configure(device)
    if device.startswith("npu"):
        import torch_npu

        sync = torch_npu.npu.synchronize
    elif device.startswith("cuda"):
        sync = torch.cuda.synchronize
    else:

        def sync():
            pass

    src = sources(device)
    src["experiments/epic_widefield/timing.py"] = sha(__file__)
    if not device.startswith("cuda"):
        src["src/ascend/dual_imager.py"] = sha(ROOT / "src/ascend/dual_imager.py")
    meta.update(device=device, rep=rep, sources=src, torch=torch.__version__, cases=[])
    lm, _ = directions(64, 0.5, 45)
    for name in ("tart-all-513", "aavs2-all-32"):
        path = data / (name + ".npz")
        with np.load(path) as z:
            hz = z["freq_hz"]
            ch = len(hz) // 2
            enu = z["enu_m"]
            full = np.ascontiguousarray(z["voltage"][:, ch])
        freq = hz[ch]
        im = FieldImager(design((enu - enu.mean(0)) * (freq / C)), device)
        np.testing.assert_array_equal(lm, im.lm)
        digest = sha(path)
        for frames in (64, len(full)):
            v = full[:frames]
            jobs = {"fx": fx_job(enu, freq, lm, frames, device), "joint": im.image}
            samples = []
            refs = {key: fn(v) for key, fn in jobs.items()}
            for k in range(16):
                keys = ("fx", "joint") if (k + rep) % 2 == 0 else ("joint", "fx")
                for idx, key in enumerate(keys):
                    sync()
                    begin = perf_counter_ns()
                    result = jobs[key](v)
                    sync()
                    elapsed = (perf_counter_ns() - begin) / 1e6
                    if k >= 4:
                        samples.append(
                            dict(round=k - 4, slot=idx, method=key, ms=elapsed)
                        )
                    if k == 15:
                        np.testing.assert_array_equal(refs[key], result)
            np.savez(out / f"{name}-{frames}-{rep}.npz", **refs)
            meta["cases"].append(
                dict(
                    name=name,
                    source=digest,
                    ch=ch,
                    hz=freq,
                    frames=frames,
                    samples=samples,
                )
            )
            print(name, frames, rep, flush=True)
    (out / f"timing-{rep}.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--rep", type=int, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.data, a.out, a.device, a.rep)
