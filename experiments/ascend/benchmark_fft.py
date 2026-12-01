"""Paired NPU MOFF timings, changing only its 2-D FFT implementation."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "ascend"))
from dual_imager import butterfly_plan, moff
from epic_aperture import epic_grid_response, epic_texture_dim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--block", type=int, default=8)
    parser.add_argument("--warm", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()
    if min(args.block, args.repeat, args.warm) < 1:
        parser.error("block, warm and repeat must be positive")
    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False

    def tensor(x):
        return torch.as_tensor(
            np.ascontiguousarray(x), device=args.device, dtype=torch.float32
        )

    with np.load(args.input, allow_pickle=False) as data:
        sample = data["voltage"][: args.block, 0]
        positions, freq = data["enu_m"], float(data["freq_hz"][0])
    if len(sample) != args.block:
        parser.error("input does not contain the requested time block")
    ix, w, response, corr = epic_grid_response(
        positions, freq, args.size, 0.5, texture_dim=epic_texture_dim(freq)
    )
    real, imag = tensor(sample.real), tensor(sample.imag)
    index, weight = torch.as_tensor(ix, device=args.device), tensor(w)
    steering = tensor(response.real), tensor(response.imag)
    correction = tensor(corr.reshape(-1, 1))
    butterfly = butterfly_plan(args.size, args.device, torch.float32)

    def image(name):
        return (
            moff(real, imag, index, weight, steering, args.size, True, butterfly, name)
            * correction
        )

    names = ("butterfly", "asdsip")
    sync = torch_npu.npu.synchronize
    for _ in range(args.warm):
        for name in names:
            image(name)
            sync()
    records = []
    outputs = {}
    for pair in range(args.repeat):
        for name in names if pair % 2 == 0 else reversed(names):
            sync()
            start = time.perf_counter_ns()
            outputs[name] = image(name)
            sync()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            records.append(dict(pair=pair, fft=name, ms=elapsed_ms))
    a, b = [outputs[name].cpu().numpy() for name in names]
    error = float(np.max(abs(a - b)) / max(np.max(abs(a)), 1e-10))
    if error > 4e-5:
        raise ValueError(f"FFT backend disagreement {error}")
    summaries = {
        name: dict(
            zip(
                ("p10_ms", "p50_ms", "p90_ms"),
                np.percentile(
                    [r["ms"] for r in records if r["fft"] == name], (10, 50, 90)
                ).tolist(),
            )
        )
        for name in names
    }
    print(
        json.dumps(
            dict(
                input_file=args.input.name,
                device=args.device,
                size=args.size,
                sample_shape=list(sample.shape),
                hz=freq,
                spacing_lambda=0.5,
                remove_auto=True,
                support=2,
                oversample=2,
                effective_area_m2=25.0,
                warm_per_backend=args.warm,
                repeats_per_backend=args.repeat,
                scaled_image_difference=error,
                summaries=summaries,
                records=records,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
