"""Synchronized end-to-end and device-resident imaging benchmarks."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from workloads import ROOT, cases, inputs, responses, key, digest
from timing import fx_job
from replay import sources, sha
from field_imager import configure, FieldImager
from field_compute import FFTImager, ElectricImager, CorrelationImager, SplitFXImager


def sample(jobs, sync, rep, reference, check):
    series = []
    keys = list(jobs)
    for j in range(1 if check else 16):
        roll = (j + rep) % len(keys)
        order = keys[roll:] + keys[:roll]
        if (j // len(keys) + rep) % 2:
            order.reverse()
        for i, k in enumerate(order):
            sync()
            start = perf_counter_ns()
            got = jobs[k]()
            sync()
            ms = (perf_counter_ns() - start) / 1e6
            if j >= 4:
                series.append(dict(method=k, slot=i, round=j - 4, ms=ms))
            if isinstance(got, torch.Tensor):
                got = got.cpu().numpy()
            if not np.isfinite(got).all():
                raise ValueError("invalid image")
            if k not in reference:
                reference[k] = got.copy()
            else:
                np.testing.assert_array_equal(
                    reference[k], got, err_msg=f"{k} rep={rep} round={j}"
                )
    return series


def bench(folder, out, device, rep, check):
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
    for rel in [
        "src/python/field_compute.py",
        "src/ascend/fft_plan.py",
        "src/ascend/dual_imager.py",
        "experiments/epic_widefield/timing.py",
        "experiments/epic_compute/benchmark.py",
        "experiments/epic_compute/workloads.py",
    ]:
        src[rel] = sha(ROOT / rel)
    meta.update(
        torch=torch.__version__, device=device, check=check, rep=rep, sources=src
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    current = None
    for name, length, w in cases():
        if name != current:
            full, enu, hz = inputs(folder, name)
            ap, lm, joint, exact = responses(enu, hz, name.startswith("sim"))
            current = name
        v = full[:length]
        tag = key(name, length, w)
        previous = not name.startswith("sim") and length != 512
        data = dict(
            name=name,
            length=length,
            windows=w,
            n=len(enu),
            p=len(lm),
            hz=hz,
            voltage=digest(v),
            enu=digest(enu),
        )
        with ExitStack() as stack:
            models = {
                "fft_sparse": stack.enter_context(FFTImager(ap, device)),
                "fft_dense": stack.enter_context(FFTImager(ap, device, grid="dense")),
                "project_joint": ElectricImager(joint, device),
                "project_3d": ElectricImager(exact, device),
                "fx_gram": CorrelationImager(exact, device),
                "fx_split": SplitFXImager(exact, device),
            }
            kwargs = dict(frames=length // w if w > 1 else None)
            api = {k: partial(m.image, v, **kwargs) for k, m in models.items()}
            if w == 1:
                api["fx_old"] = partial(fx_job(enu, hz, lm, length, device), v)
            if previous:
                api["fft_old"] = partial(FieldImager(ap, device).image, v)
                if length > 64:
                    api["fft_64"] = partial(models["fft_dense"].image, v, block=64)
                if device.startswith("npu"):
                    uncached = stack.enter_context(
                        FFTImager(ap, device, grid="dense", reuse=False)
                    )
                    api["fft_replan"] = partial(uncached.image, v)
            ref = {}
            data["api"] = sample(api, sync, rep, ref, check)
            if not check:
                raw = models["fft_dense"].upload(v)
                resident = {
                    k: partial(m.compute, raw, **kwargs) for k, m in models.items()
                }
                data["resident"] = sample(resident, sync, rep, ref, check)
            np.savez(out / (tag + ".npz"), **ref)
            data["hashes"] = {k: digest(val) for k, val in ref.items()}
            (out / (tag + ".json")).write_text(json.dumps(data, indent=2) + "\n")
            med = (
                {
                    k: round(
                        np.median([s["ms"] for s in data["api"] if s["method"] == k]), 3
                    )
                    for k in api
                }
                if not check
                else "checked"
            )
            print(tag, med, flush=True)
            del models, api, ref
            if not check:
                del raw, resident


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    bench(a.inputs, a.out, a.device, a.rep, a.check)
