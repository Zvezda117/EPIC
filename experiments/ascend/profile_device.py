"""Capture CANN device tasks for two resident TART images and export aggregate counts/times."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
from collections import defaultdict

import numpy as np
import torch
import torch_npu
from torch_npu import profiler as prof

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/ascend"))
from dual_imager import covariance_sums, exact_response, fx_image, moff
from epic_aperture import epic_grid_response, epic_texture_dim
from asdsip_fft import positive_fft2


def summarize(trace_dir):
    files = list(trace_dir.rglob("kernel_details.csv"))
    if len(files) != 1:
        raise RuntimeError(f"expected one CANN kernel_details.csv, found {len(files)}")
    aggregates = defaultdict(list)
    with files[0].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            op, core = row["Type"].strip(), row["Accelerator Core"].strip()
            # Export only official task type labels and statistics, never raw
            # op names, timestamps, paths, stream IDs, PIDs or machine IDs.
            for field in (op, core):
                if not re.fullmatch(r"[a-zA-Z0-9_ .:+-]{0,160}", field):
                    raise ValueError("unexpected CANN task label format")
            duration = float(row["Duration(us)"].strip())
            if not np.isfinite(duration) or duration < 0:
                raise ValueError("invalid CANN device task duration")
            aggregates[op or "(unspecified)", core or "(unspecified)"].append(duration)
    groups = [
        dict(
            op=op,
            core=core,
            count=len(values),
            total_us=round(sum(values), 3),
            median_us=float(np.median(values)),
        )
        for (op, core), values in aggregates.items()
    ]
    if not groups:
        raise RuntimeError("CANN export contains no device tasks")
    groups.sort(key=lambda r: -r["total_us"])
    return dict(
        kernel_count=sum(r["count"] for r in groups),
        summed_task_us=round(sum(r["total_us"] for r in groups), 3),
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--compare-compact-grid",
        action="store_true",
        help="profile dense and compact gridding in the same full native MOFF path",
    )
    args = parser.parse_args()
    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=args.device, dtype=torch.float32
        )

    with np.load(args.input, allow_pickle=False) as data:
        v = data["voltage"][:8, 0]
        enu, hz = data["enu_m"], float(data["freq_hz"][0])
    if v.shape != (8, 24, 2) or hz != 1575420000.0:
        raise ValueError("this profile is defined for the prepared TART Ghana data")
    size, spacing = 64, 0.5
    axis = np.fft.fftshift(np.fft.fftfreq(size, spacing))
    ix, w, b, corr = epic_grid_response(
        enu, hz, size, spacing, texture_dim=epic_texture_dim(hz)
    )
    compact = None
    if args.compare_compact_grid:
        from compact_grid import CompactGrid

        compact = CompactGrid.from_footprint(ix, w, size, args.device)
    a = exact_response(enu, hz, *np.meshgrid(axis, axis))
    index = torch.as_tensor(ix, device=args.device)
    w, correction = tensor(w), tensor(corr.reshape(-1, 1))
    b_resp = tensor(b.real), tensor(b.imag)
    a_resp = tensor(a.real), tensor(a.imag)
    r, i = tensor(v.real), tensor(v.imag)

    # Use the same voltage grids for the transform-only attribution control.
    def grid(x):
        gathered = x.index_select(1, index.flatten()).reshape(len(x), *index.shape, 2)
        return (
            (gathered * w[None, :, :, None])
            .sum(2)
            .reshape(len(x), size, size, 2)
            .permute(0, 3, 1, 2)
        )

    grid_real, grid_imag = grid(r), grid(i)

    def run_transform():
        return positive_fft2(grid_real, grid_imag)[0]

    def run_moff(grid_plan=None):
        return (
            moff(r, i, index, w, b_resp, size, True, None, "asdsip", grid_plan)
            * correction
        )

    def run_fx():
        return fx_image(covariance_sums(r, i) / len(v), a_resp, True)

    output = dict(
        kind="CANN device tasks, separate resident single-image profiles",
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        rf_hz=hz,
        voltage_shape=list(v.shape),
        grid=size,
        spacing_lambda=spacing,
        device=args.device,
        torch_version=str(torch.__version__),
        torch_npu_version=str(torch_npu.__version__),
        warmup=3,
        profiled_calls_per_path=1,
        remove_auto=True,
        unit="microseconds",
        timing_boundary="summed device task durations; host dispatch/gaps and profile analysis excluded",
        evidence="torch_npu.profiler CANN kernel_details.csv; task type and accelerator core",
        paths={},
    )
    if args.compare_compact_grid:
        runs = (("dense", run_moff), ("compact", lambda: run_moff(compact)))
    else:
        runs = (
            ("moff_epic_asdsip", run_moff),
            ("fx_3d", run_fx),
            ("native_fft_only_control", run_transform),
        )
    for name, run in runs:
        for _ in range(output["warmup"]):
            run()
        torch_npu.npu.synchronize()
        with tempfile.TemporaryDirectory(prefix="epic-prof-") as scratch:
            trace_dir = Path(scratch)
            handle = prof.tensorboard_trace_handler(
                str(trace_dir), worker_name="epic", analyse_flag=True, async_mode=False
            )
            config = prof._ExperimentalConfig(
                profiler_level=prof.ProfilerLevel.Level1,
                aic_metrics=prof.AiCMetrics.AiCoreNone,
            )
            schedule = prof.schedule(wait=0, warmup=0, active=1, repeat=1)
            with prof.profile(
                schedule=schedule,
                activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                on_trace_ready=handle,
                experimental_config=config,
            ) as capture:
                image = run()
                torch_npu.npu.synchronize()
                capture.step()
            if not np.isfinite(image.cpu().numpy()).all():
                raise ValueError("non-finite profiled image")
            output["paths"][name] = summarize(trace_dir)
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
