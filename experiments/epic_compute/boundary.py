"""Stress one output pixel per raw transform to expose intermittent batch aliasing.

Diagnostic only. The normal EPIC imager uses bounded ASDSIP invocations.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import torch

from workloads import design
from field_compute import FFTImager
from field_imager import configure


def probe(out, device, guarded):
    meta = configure(device)
    rows = []
    for t in [
        512,
        500,
        501,
        504,
        511,
        513,
        520,
        528,
        532,
        550,
        600,
        1000,
        1001,
        1024,
        2048,
        2050,
        4100,
        64,
        128,
        256,
        384,
        480,
        496,
    ]:
        with FFTImager(design(np.zeros((5, 3))), device) as im:
            cases = []
            reps = 32 if t <= 600 else 10
            plan = None
            try:
                for j in range(reps):
                    data = np.zeros((2, t, 64, 64, 2), np.float32)
                    code = (
                        np.arange(1, 2 * t + 1, dtype=np.float32).reshape(2, t)
                        * (-1) ** j
                    )
                    data[:, :, 0, 0, 0] = code
                    data[:, :, 0, 0, 1] = code * 0.5
                    want = data[:, :, 0, 0].reshape(-1, 2)
                    q = torch.as_tensor(data, device=device)
                    if not guarded and plan is None:
                        plan = im.plan_type(q)
                    got = im._fft(q) if guarded else plan(q)
                    small = got[:, :, 0, 0].contiguous().cpu().numpy().reshape(-1, 2)
                    bad = np.flatnonzero((small != want).any(-1))
                    if len(bad):
                        cases.append(
                            dict(
                                repetition=j,
                                count=len(bad),
                                first=int(bad[0]),
                                last=int(bad[-1]),
                                got=small[bad[0]].tolist(),
                                want=want[bad[0]].tolist(),
                            )
                        )
            finally:
                if plan is not None:
                    plan.close()
            rows.append(dict(t=t, repetitions=reps, failures=cases))
            print(t, len(cases), cases[:1], flush=True)
    out.write_text(
        json.dumps(dict(**meta, raw=not guarded, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--guarded", action="store_true")
    args = p.parse_args()
    probe(args.out, args.device, args.guarded)
