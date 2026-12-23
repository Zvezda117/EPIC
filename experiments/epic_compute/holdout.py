"""Test cadence on later samples with additional microbatched FX controls."""

from functools import partial
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from workloads import ROOT, responses, digest
from benchmark import sample, configure, sha
from field_compute import FFTImager, ElectricImager, CorrelationImager, SplitFXImager
from timing import fx_job


def tiled(model, v, frames, chunk):
    raw = model.upload(v)
    step = frames * chunk
    images = [
        model.compute(raw[start : start + step], frames=frames)
        for start in range(0, len(v), step)
    ]
    result = torch.cat(images, 0).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("invalid image")
    return result


def bench(folder, out, rep, device):
    meta = configure(device)
    if device.startswith("npu"):
        import torch_npu

        sync = torch_npu.npu.synchronize
    elif device.startswith("cuda"):
        sync = torch.cuda.synchronize
    else:

        def sync():
            pass

    out.mkdir(exist_ok=True, parents=True)
    meta.update(
        device=device,
        torch=torch.__version__,
        rep=rep,
        sources={
            f: sha(ROOT / f)
            for f in [
                "src/python/field_compute.py",
                "src/ascend/fft_plan.py",
                "experiments/epic_compute/holdout.py",
                "experiments/epic_compute/benchmark.py",
                "experiments/epic_compute/workloads.py",
            ]
        },
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    for ch in (0, 16, 31):
        with np.load(folder / f"{ch}.npz") as z:
            v, enu, hz = z["v"], z["enu"], z["hz"].item()
        ap, lm, joint, exact = responses(enu, hz, False)
        with (
            FFTImager(ap, device, grid="dense") as dense,
            FFTImager(ap, device) as sparse,
        ):
            models = dict(
                fft_dense=dense,
                fft_sparse=sparse,
                project_joint=ElectricImager(joint, device),
                project_3d=ElectricImager(exact, device),
                fx_gram=CorrelationImager(exact, device),
                fx_split=SplitFXImager(exact, device),
            )
            for w in (1, 8, 32, 128):
                t = len(v) // w
                tag = f"{ch}-{w}"
                jobs = {
                    k: partial(m.image, v, frames=t if w > 1 else None)
                    for k, m in models.items()
                }
                if w == 1:
                    jobs["fx_old"] = partial(fx_job(enu, hz, lm, t, device), v)
                for chunk in (8, 32):
                    if w > chunk:
                        for k in ("fx_gram", "fx_split"):
                            jobs[f"{k}_{chunk}"] = partial(
                                tiled, models[k], v, t, chunk
                            )
                ref = {}
                series = sample(jobs, sync, rep, ref, False)
                hashes = {k: digest(a) for k, a in ref.items()}
                info = dict(
                    ch=ch,
                    hz=hz,
                    voltage=digest(v),
                    enu=digest(enu),
                    images=w,
                    hashes=hashes,
                    api=series,
                )
                (out / (tag + ".json")).write_text(json.dumps(info, indent=2) + "\n")
                np.savez(out / (tag + ".npz"), **ref)
                print(
                    tag,
                    {
                        k: round(
                            np.median([r["ms"] for r in series if r["method"] == k]), 3
                        )
                        for k in jobs
                    },
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--device", default="npu:0")
    a = p.parse_args()
    bench(a.folder, a.out, a.rep, a.device)
