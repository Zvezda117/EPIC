"""Test a first-moment-preserving four-cell footprint on the fine TART grid."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch_npu

from run_device import INPUT_SHA, ROOT, sha, stats
from compact_grid import CompactGrid
from dual_imager import (
    covariance_sums,
    cross_support,
    exact_response,
    fx_image,
    grid_response,
    moff,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="npu:0")
    args = parser.parse_args()
    if sha(args.input) != INPUT_SHA:
        parser.error("expected the 64-frame TART NPZ")
    label = "bilinear-n128-s025"
    device_file = args.out / f"device-{label}.npz"
    cmd = [
        sys.executable,
        str(ROOT / "src/ascend/dual_imager.py"),
        "--input",
        str(args.input),
        "--output",
        str(device_file),
        "--metrics",
        str(args.out / f"oracle-{label}.json"),
        "--device",
        args.device,
        "--backend",
        "both",
        "--aperture",
        "bilinear",
        "--fft",
        "asdsip",
        "--compact-grid",
        "--size",
        "128",
        "--spacing",
        "0.25",
        "--time-block",
        "64",
        "--remove-auto",
        "--save-vis",
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False
    with np.load(args.input) as z:
        v, enu, hz = z["voltage"][:, 0], z["enu_m"], float(z["freq_hz"][0])

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), device=args.device, dtype=torch.float32
        )

    n, spacing = 128, 0.25
    axis = np.fft.fftshift(np.fft.fftfreq(n, d=spacing))
    l, m = np.meshgrid(axis, axis)
    ix, w, a = grid_response(enu, hz, n, spacing, l, m)
    exact = exact_response(enu, hz, l, m)
    compact = CompactGrid.from_footprint(ix, w, n, args.device)
    ap = (tensor(a.real), tensor(a.imag))
    ideal = (tensor(exact.real), tensor(exact.imag))
    re, im = tensor(v.real), tensor(v.imag)
    hand_mask = tensor(cross_support(v))

    def run_moff():
        return (
            moff(re, im, None, None, ap, n, True, fft="asdsip", compact=compact)
            * hand_mask
        )

    def run_fx():
        return fx_image(covariance_sums(re, im) / len(v), ideal, True)

    with np.load(device_file) as z:
        np.testing.assert_array_equal(
            z["moff"][0].reshape(-1, 4), run_moff().cpu().numpy()
        )
        np.testing.assert_array_equal(
            z["fx_3d"][0].reshape(-1, 4), run_fx().cpu().numpy()
        )
    funcs = {"moff": run_moff, "fx_3d": run_fx}
    samples = {k: [] for k in funcs}
    for step in range(23):
        for key in ["moff", "fx_3d"] if step % 2 == 0 else ["fx_3d", "moff"]:
            torch_npu.npu.synchronize()
            start = time.perf_counter_ns()
            image = funcs[key]()
            torch_npu.npu.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del image
            if step >= 3:
                samples[key].append(elapsed)
    with np.load(device_file) as z:
        vals = z["moff"][0, ..., 0].astype(float)
        matched = z["fx_matched"][0, ..., 0].astype(float)
        ideal = z["fx_3d"][0, ..., 0].astype(float)
        angles = {}
        for angle in (10, 25, 45, 90):
            sel = (l * l + m * m <= np.sin(np.deg2rad(angle)) ** 2) & z["valid_sky"]
            angles[str(angle)] = {
                "native_geometric_pixels": int(sel.sum()),
                "model_l2_xx": float(
                    np.linalg.norm((vals - ideal)[sel]) / np.linalg.norm(ideal[sel])
                ),
                "matched_l2_xx": float(
                    np.linalg.norm((vals - matched)[sel]) / np.linalg.norm(matched[sel])
                ),
            }
    result = {
        "input_sha256": INPUT_SHA,
        "science_sha256": sha(device_file),
        "size": 128,
        "spacing_lambda": 0.25,
        "aperture": "bilinear",
        "gridding_power_correction": "none (unity)",
        "fft": "asdsip",
        "compact_grid": True,
        "time_block": 64,
        "remove_auto": True,
        "samples_ms": samples,
        "summary_ms": {k: stats(s) for k, s in samples.items()},
        "warmup_rounds": 3,
        "measured_rounds": 20,
        "rounds_separate_from_gcf": True,
        "resident_scope": "Same full native-grid scope as run_device.py, with bilinear footprint and corresponding unity correction. MOFF includes the zero-hand mask, FX includes covariance and the full 3D projection.",
        "native_angles": angles,
    }
    with (args.out / "resident-bilinear.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
