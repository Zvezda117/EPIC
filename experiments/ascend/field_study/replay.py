"""Compare resident voltage pipelines on identical output directions.

Supply calibrated voltage[T,C,N,2] in the dual_imager NPZ format. All timed
calls include the final pixel selection, autocorrelation removal and integration.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

from models import DIRECTIONS, FIELDS, GRIDS

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src/ascend"))
from compact_grid import CompactGrid
from interpolation import power_correction
from dual_imager import (
    butterfly_plan,
    covariance_sums,
    cross_support,
    exact_response,
    fx_image,
    grid_response,
    moff,
)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(device):
    if device == "cpu":
        return lambda: None, {"device": device, "fft": "butterfly"}
    import acl
    import torch_npu

    torch_npu.npu.set_device(device)
    torch_npu.npu.matmul.allow_hf32 = False
    return torch_npu.npu.synchronize, dict(
        device=device,
        soc=acl.get_soc_name(),
        torch_npu=torch_npu.__version__,
        hf32=bool(torch_npu.npu.matmul.allow_hf32),
        fft="asdsip",
    )


def make_jobs(voltage, enu, hz, device, fft, directions, block=64):
    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), dtype=torch.float32, device=device
        )

    def pair(a):
        return tensor(a.real), tensor(a.imag)

    blocks = []
    for start in range(0, len(voltage), block):
        v = voltage[start : start + block]
        blocks.append((*pair(v), tensor(cross_support(v))))

    # FX only projects the requested pixels, not the entire padded FFT.
    ideal = pair(exact_response(enu, hz, *directions.T))

    def fx():
        total = None
        for re, im, _ in blocks:
            c = covariance_sums(re, im)
            total = c if total is None else total + c
        return fx_image(total / len(voltage), ideal, True)

    jobs, shapes = {"fx": fx}, {}
    for key, (n, taps) in GRIDS.items():
        axis = np.arange(-n // 2, n // 2) / 32
        ix, w, a = grid_response(
            enu,
            hz,
            n,
            32 / n,
            *np.meshgrid(axis, axis),
            aperture="bilinear" if taps == 2 else "cubic",
        )
        coord = np.rint(32 * directions).astype(int) + n // 2
        np.testing.assert_array_equal(axis[coord], directions)
        idx = torch.tensor(coord[:, 1] * n + coord[:, 0], device=device)
        compact = CompactGrid.from_footprint(ix, w, n, device)
        shapes[key] = dict(
            occupied=len(compact.rows),
            slots=w.shape[1],
            nonzero=int(np.count_nonzero(w)),
        )
        plan = butterfly_plan(n, device, torch.float32) if fft == "butterfly" else None
        ap = pair(a)

        def run(ap=ap, compact=compact, n=n, idx=idx, plan=plan):
            total = None
            for re, im, mask in blocks:
                x = moff(re, im, None, None, ap, n, True, plan, fft, compact)
                x = x.index_select(0, idx) * mask
                if len(blocks) == 1:
                    return x
                x = x * len(re)
                total = x if total is None else total + x
            return total / len(voltage)

        jobs[key] = run
        if key == "cubic64":
            correction = tensor(
                power_correction(*directions.T, 32 / n, "cubic")[:, None]
            )
            jobs["cubic64_corrected"] = lambda run=run: run() * correction
    return jobs, shapes


def run_case(v, enu, hz, device, fft, sync, directions, warm, repeat, seed):
    sync()
    start = perf_counter_ns()
    jobs, layout = make_jobs(v, enu, hz, device, fft, directions)
    sync()
    setup_ms = (perf_counter_ns() - start) * 1e-6
    reference = {k: f().cpu().numpy() for k, f in jobs.items()}
    if not all(np.isfinite(a).all() for a in reference.values()):
        raise ValueError("non-finite image")
    elapsed = {key: [] for key in jobs}
    orders = []
    keys = list(jobs)
    rng = np.random.default_rng(seed)
    for step in range(warm + repeat):
        # Each method occupies each position once per six-round group.
        if step % len(keys) == 0:
            rng.shuffle(keys)
        order = keys[step % len(keys) :] + keys[: step % len(keys)]
        if step >= warm:
            orders.append(order)
        for name in order:
            sync()
            start = perf_counter_ns()
            result = jobs[name]()
            sync()
            ms = (perf_counter_ns() - start) * 1e-6
            if step >= warm:
                elapsed[name].append(ms)
            if step == warm + repeat - 1:
                np.testing.assert_array_equal(result.cpu().numpy(), reference[name])
            del result
    return reference, dict(
        joint_setup_ms=setup_ms, layout=layout, order=orders, samples_ms=elapsed
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--replicate", type=int, default=0)
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="one channel, 25 degrees, 6+30 rounds per frame count",
    )
    p.add_argument("--frames", nargs="+", type=int, default=[8, 64])
    args = p.parse_args()
    sync, meta = setup(args.device)
    meta.update(
        python=sys.version.split()[0],
        numpy=np.__version__,
        torch=torch.__version__,
        sha256=digest(args.input),
        replicate=args.replicate,
        block=64,
        source_sha256={
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(__file__).with_name("models.py"),
                *sorted((ROOT / "src/ascend").glob("*.py")),
            ]
        },
    )
    with np.load(args.input) as z:
        v, enu, hz = z["voltage"], z["enu_m"], z["freq_hz"]
    if v.shape[1:] != (len(hz), len(enu), 2) or not np.isfinite(v).all():
        p.error("invalid voltages")
    if args.benchmark and (
        len(hz) != 1 or not 1 <= min(args.frames) <= max(args.frames) <= len(v)
    ):
        p.error("expected one channel and valid frame counts")
    args.out.mkdir(parents=True, exist_ok=False)
    directions = DIRECTIONS[FIELDS[25]] if args.benchmark else DIRECTIONS
    warm, repeat = (6, 30) if args.benchmark else (0, 0)
    meta.update(
        shape=v.shape, warm=warm, repeat=repeat, pixels=len(directions), cases=[]
    )
    frames = args.frames if args.benchmark else [len(v)]
    for ch, f in enumerate(hz):
        for t in frames:
            images, case = run_case(
                v[:t, ch],
                enu,
                f,
                args.device,
                meta["fft"],
                sync,
                directions,
                warm,
                repeat,
                args.replicate + 2000,
            )
            path = args.out / f"ch{ch:03d}-t{t}.npz"
            np.savez_compressed(
                path, **images, channel=ch, hz=f, frames=t, lm=directions
            )
            meta["cases"].append(
                dict(
                    ch=ch,
                    hz=f,
                    frames=t,
                    output=path.name,
                    output_sha256=digest(path),
                    **case,
                )
            )
            if ch % 16 == 0:
                print(path, flush=True)
    (args.out / "run.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
