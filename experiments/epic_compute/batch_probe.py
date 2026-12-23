"""Check repeated raw or guarded FFT batches with a different impulse per grid."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))
from field_compute import FFTImager
from field_imager import configure
from field_kernel import design


def trial(fft, t, j, device):
    # Every FFT of an origin impulse has that same value at every pixel.
    # Alternate signs so an overwritten or stale batch cannot appear to pass.
    data = np.zeros((2, t, 64, 64, 2), np.float32)
    code = np.arange(1, 2 * t + 1, dtype=np.float32).reshape(2, t) * (-1) ** j
    data[:, :, 0, 0, 0] = code
    data[:, :, 0, 0, 1] = code * 0.5
    expected = data[:, :, 0, 0].reshape(2 * t, 1, 2)
    buf = torch.as_tensor(data, device=device)
    got = fft(buf).cpu().numpy().reshape(2 * t, -1, 2)
    return np.flatnonzero((got != expected).any(axis=(1, 2)))


def main(args):
    meta = configure(args.device)
    rows = []
    with FFTImager(design(np.zeros((1, 3))), args.device) as im:
        for t in args.frames:
            bad = []
            for j in range(args.repeat):
                if args.raw and j == 0:
                    plan = im.plan_type(
                        torch.empty(2, t, 64, 64, 2, device=args.device)
                    )
                idx = trial(plan if args.raw else im._fft, t, j, args.device)
                if len(idx):
                    bad.append(
                        dict(j=j, count=len(idx), first=int(idx[0]), last=int(idx[-1]))
                    )
            if args.raw:
                plan.close()
            print(t, len(bad), bad[:1], flush=True)
            rows.append(dict(t=t, failures=bad))
    args.out.write_text(
        json.dumps(dict(**meta, raw=args.raw, repeat=args.repeat, rows=rows), indent=2)
        + "\n"
    )
    if any(r["failures"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=[
            64,
            128,
            256,
            384,
            480,
            496,
            500,
            504,
            508,
            511,
            512,
            513,
            520,
            576,
            640,
            768,
            1024,
            2048,
            4100,
        ],
    )
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--raw", action="store_true", help="call the ASDSIP plan directly")
    main(p.parse_args())
