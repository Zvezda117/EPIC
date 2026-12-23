"""Measure the original 64-frame gridded path, synchronizing at stage boundaries."""

from pathlib import Path
import sys
import argparse
import json
from time import perf_counter_ns
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/python"))
sys.path.insert(0, str(ROOT / "experiments/ascend"))
from field_kernel import C, design
from field_imager import configure, FieldImager, _products


def cann(job):
    import torch_npu
    from torch_npu import profiler as prof
    from profile_device import summarize

    with tempfile.TemporaryDirectory() as scratch:
        handler = prof.tensorboard_trace_handler(
            scratch, worker_name="epic", analyse_flag=True, async_mode=False
        )
        cfg = prof._ExperimentalConfig(
            profiler_level=prof.ProfilerLevel.Level1,
            aic_metrics=prof.AiCMetrics.AiCoreNone,
        )
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=handler,
            experimental_config=cfg,
        ) as capture:
            job()
            torch_npu.npu.synchronize()
            capture.step()
        return summarize(Path(scratch))


def profile(im, v, sync):
    # Mirror the legacy API literally. The uninstrumented output is checked
    # bit-for-bit so the stage split cannot silently change the target.
    def once():
        sync()
        times = {}
        stamp = perf_counter_ns()

        def mark(name):
            nonlocal stamp
            sync()
            now = perf_counter_ns()
            times[name] = (now - stamp) / 1e6
            stamp = now

        if not np.isfinite(v).all():
            raise ValueError("invalid voltage")
        x, y = (
            torch.as_tensor(np.ascontiguousarray(z), device=im.device)
            for z in (v.real, v.imag)
        )
        mark("validate_upload")

        def gather(z):
            return z.index_select(1, im.antenna).reshape(len(v), *im.wr.shape[:2], 2)

        def fill(w):
            out = w.new_zeros((len(v), im.size**2, 2))
            out.index_copy_(1, im.rows, w.sum(2))
            return out.reshape(len(v), im.size, im.size, 2).permute(0, 3, 1, 2)

        a, b = gather(x), gather(y)
        mark("gather")
        r = fill(a * im.wr - b * im.wi)
        i = fill(a * im.wi + b * im.wr)
        mark("weight_fill")
        r, i = im.sip(r, i)
        mark("sip_including_pack_plan")

        def pick(z):
            return z.flatten(2).index_select(2, im.pixels).transpose(1, 2)

        r, i = pick(r), pick(i)
        mark("pick")
        power = _products(r, i).sum(0)
        autos = _products(x, y).sum(0)
        mark("products")
        result = ((power * im.correction - im.auto @ autos) / len(v)).cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("bad image")
        mark("auto_download")
        return result, times

    target = im.image(v)
    stages = []
    for rep in range(15):
        got, t = once()
        np.testing.assert_array_equal(got, target)
        if rep >= 3:
            stages.append(t)
    return stages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--cann", action="store_true")
    args = p.parse_args()
    meta = configure(args.device)
    import torch_npu

    args.out.mkdir(parents=True, exist_ok=True)
    for arr in ("tart", "aavs2"):
        with np.load(args.inputs / (arr + ".npz")) as z:
            v, enu, hz = z["v"][:64], z["enu"], z["hz"].item()
        im = FieldImager(design((enu - enu.mean(0)) * hz / C), args.device)
        info = dict(
            **meta,
            slots=list(im.wr.shape),
            rows=len(im.rows),
            samples=profile(im, v, torch_npu.npu.synchronize),
        )
        path = args.out / (arr + ".json")
        path.write_text(json.dumps(info, indent=2) + "\n")
        print(
            arr,
            info["slots"],
            {
                k: round(np.median([r[k] for r in info["samples"]]), 4)
                for k in info["samples"][0]
            },
            flush=True,
        )
        if args.cann:
            info["cann"] = cann(lambda: im.image(v))
            path.write_text(json.dumps(info, indent=2) + "\n")
