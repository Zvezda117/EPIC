"""TART fixed-aperture-extent comparison using the published offline imager."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src/ascend"))
from compact_grid import CompactGrid
from dual_imager import covariance_sums, cross_support, exact_response, fx_image, moff
from epic_aperture import C, epic_grid_response, epic_texture_dim

CONFIGS = ((32, 1.0, "n32-s1"), (64, 0.5, "n64-s05"), (128, 0.25, "n128-s025"))
INPUT_SHA = "89331260427320e8d4a1b0e5b74f96272a78bed37b40614b28260c2634015632"
AREA = 25.0
SUPPORT = OVERSAMPLE = 2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(times):
    return dict(
        zip(("p10", "median", "p90"), np.percentile(times, [10, 50, 90]).tolist())
    )


def footprint_details(enu, hz, size, spacing, index, weights, correction, sky):
    center = (enu[:, :2].max(0) + enu[:, :2].min(0)) / 2
    xy = ((enu[:, :2] - center) * (hz / (C * spacing)) + size / 2).astype(np.float32)
    distance = np.float32(C) / np.float32(hz) * np.float32(spacing) * np.float32(10)
    padding = {}
    for key, support in (("coarse", SUPPORT), ("fine", SUPPORT * OVERSAMPLE)):
        delta = np.arange(support) - support // 2
        x = np.trunc(xy[:, 0, None] + delta).astype(int)
        y = np.trunc(xy[:, 1, None] - delta).astype(int)
        inside = ((x >= 0) & (x < size))[:, None, :] & ((y >= 0) & (y < size))[
            :, :, None
        ]
        padding[key + "_outside_taps_per_station"] = (~inside).sum((1, 2)).tolist()
    occupied, slot = np.nonzero(weights)
    ants = index[occupied, slot]
    active_weights = weights[occupied, slot]
    per_station = [active_weights[ants == ant] for ant in range(len(enu))]
    return {
        **padding,
        "scale_dm": float(distance),
        "integer_scale_dm": int(distance),
        "fine_scale_dm": float(distance / OVERSAMPLE),
        "fine_integer_scale_dm": int(distance / OVERSAMPLE),
        "nominal_support_width_lambda": SUPPORT * spacing,
        "texels_per_axis": epic_texture_dim(hz, AREA),
        "active_cells": int(len(np.unique(occupied))),
        "nonzero_taps_per_station": [len(w) for w in per_station],
        "exactly_equal_nonzero_weights_per_station": [
            bool(np.all(w == w[0])) for w in per_station
        ],
        "station_weight_sum_minmax": [
            float(f([w.sum(dtype=float) for w in per_station])) for f in (min, max)
        ],
        "minmax_nonzero_weight": [
            float(active_weights.min()),
            float(active_weights.max()),
        ],
        "zenith_correction": float(correction[size // 2, size // 2]),
        "native_sky_pixels": int(sky.sum()),
        "native_correction_zero_in_sky": int((sky & (correction == 0)).sum()),
        "native_correction_zero_all": int((correction == 0).sum()),
        "native_supported_sky_pixels": int(
            (sky & np.isfinite(correction) & (correction > 0)).sum()
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--repeat", type=int, default=20)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if sha(args.input) != INPUT_SHA:
        p.error("expected the published TART 64-frame NPZ")
    if args.warm < 1 or args.repeat < 2:
        p.error("require at least one warmup and two measurement pairs")
    with np.load(args.input, allow_pickle=False) as z:
        v, enu, hz = z["voltage"][:, 0], z["enu_m"], float(z["freq_hz"][0])
    torch_npu.npu.set_device(args.device)
    torch_npu.npu.matmul.allow_hf32 = False
    for size, spacing, label in CONFIGS:
        out = args.out / f"device-{label}.npz"
        cmd = [
            sys.executable,
            str(ROOT / "src/ascend/dual_imager.py"),
            "--input",
            str(args.input),
            "--output",
            str(out),
            "--device",
            args.device,
            "--backend",
            "both",
            "--size",
            str(size),
            "--spacing",
            str(spacing),
            "--time-block",
            "64",
            "--aperture",
            "epic",
            "--support",
            str(SUPPORT),
            "--oversample",
            str(OVERSAMPLE),
            "--effective-area",
            str(AREA),
            "--fft",
            "asdsip",
            "--compact-grid",
            "--remove-auto",
            "--save-vis",
            "--metrics",
            str(args.out / f"oracle-{label}.json"),
        ]
        subprocess.run(cmd, check=True)

    def tensor(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), dtype=torch.float32, device=args.device
        )

    re, im = tensor(v.real), tensor(v.imag)
    hand_mask = tensor(cross_support(v))
    reference_cov = None
    common_axis = np.fft.fftshift(np.fft.fftfreq(32, d=1.0))
    common_correction = np.ones((32, 32), dtype=bool)
    common_ideal = None
    tasks, cases = {}, []
    for size, spacing, label in CONFIGS:
        axis = np.fft.fftshift(np.fft.fftfreq(size, d=spacing))
        l, m = np.meshgrid(axis, axis)
        sky = l * l + m * m <= 1
        ix, w, a, corr = epic_grid_response(
            enu, hz, size, spacing, SUPPORT, epic_texture_dim(hz, AREA), OVERSAMPLE
        )
        compact = CompactGrid.from_footprint(ix, w, size, args.device)
        ap = (tensor(a.real), tensor(a.imag))
        directions = exact_response(enu, hz, l, m)
        response = (tensor(directions.real), tensor(directions.imag))
        correction = tensor(corr.reshape(-1, 1))
        loc = np.searchsorted(axis, common_axis)
        np.testing.assert_array_equal(axis[loc], common_axis)
        common = np.ix_(loc, loc)
        common_correction &= np.isfinite(corr[common]) & (corr[common] > 0)
        if size == 64:
            center_directions = directions.reshape(size, size, -1)[common]
        device_path = args.out / f"device-{label}.npz"
        with np.load(device_path, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["power_correction"][0], corr)
            np.testing.assert_array_equal(z["direction_cosine_axis"], axis)
            np.testing.assert_array_equal(z["valid_sky"], sky)
            visibility = z["R_pre_mask_XX_YY_XY"]
            common_ideal_here = z["fx_3d"][0][common]
            if reference_cov is None:
                reference_cov = visibility
                common_ideal = common_ideal_here
            np.testing.assert_array_equal(visibility, reference_cov)
            np.testing.assert_array_equal(common_ideal_here, common_ideal)
            gold = z["moff"][0].reshape(-1, 4)
            exact_gold = z["fx_3d"][0].reshape(-1, 4)
        case = {
            "size": size,
            "spacing_lambda": spacing,
            "native_pixels": size**2,
            "science_sha256": sha(device_path),
            "footprint": footprint_details(enu, hz, size, spacing, ix, w, corr, sky),
            "common_axis_native_indices": [int(loc[0]), int(loc[-1])],
            "samples_ms": {"moff": [], "fx_3d": []},
        }

        # Freeze the bindings in defaults so all three geometries stay resident.
        def run_moff(ap=ap, size=size, compact=compact, corr=correction):
            return (
                moff(re, im, None, None, ap, size, True, fft="asdsip", compact=compact)
                * hand_mask
                * corr
            )

        def run_fx(response=response):
            return fx_image(covariance_sums(re, im) / len(v), response, True)

        np.testing.assert_array_equal(run_moff().cpu().numpy(), gold)
        np.testing.assert_array_equal(run_fx().cpu().numpy(), exact_gold)
        tasks[label] = {"moff": run_moff, "fx_3d": run_fx}
        cases.append(case)

    l, m = np.meshgrid(common_axis, common_axis)
    radius25 = l * l + m * m <= np.sin(np.deg2rad(25)) ** 2
    target = radius25 & common_correction
    d = center_directions[target]
    target_response = tensor(d.real), tensor(d.imag)

    def direct25():
        return fx_image(covariance_sums(re, im) / len(v), target_response, True)

    small = direct25().cpu().numpy()
    np.testing.assert_allclose(small, common_ideal[target], rtol=4e-5, atol=4e-5)
    control = {
        "size": 64,
        "angular_radius_deg": 25,
        "sky_samples": int(target.sum()),
        "geometric_samples": int(radius25.sum()),
        "samples_ms": [],
        "max_abs_vs_full_image": float(np.abs(small - common_ideal[target]).max()),
    }

    def measure(call):
        torch_npu.npu.synchronize()
        tick = time.perf_counter_ns()
        output = call()
        torch_npu.npu.synchronize()
        took = (time.perf_counter_ns() - tick) / 1e6
        del output
        return took

    order = list(tasks)
    for step in range(args.warm + args.repeat):
        batch = order[step % 3 :] + order[: step % 3]
        if step % 2:
            batch.reverse()

        def measure_control():
            elapsed = measure(direct25)
            if step >= args.warm:
                control["samples_ms"].append(elapsed)

        if step % 2:
            measure_control()
        for key in batch:
            methods = ("fx_3d", "moff") if step % 2 else ("moff", "fx_3d")
            case = cases[order.index(key)]
            for name in methods:
                elapsed = measure(tasks[key][name])
                if step >= args.warm:
                    case["samples_ms"][name].append(elapsed)
        if not step % 2:
            measure_control()
    for case in cases:
        case["summary_ms"] = {name: stats(t) for name, t in case["samples_ms"].items()}
    control["summary_ms"] = stats(control["samples_ms"])
    result = {
        "input_sha256": INPUT_SHA,
        "input_shape_T_C_N_pol": [64, 1, 24, 2],
        "freq_hz": hz,
        "grid_width_lambda": 32,
        "effective_area_m2": AREA,
        "support": SUPPORT,
        "oversample": OVERSAMPLE,
        "common_axis_pitch": 1 / 32,
        "common_axis_limits": [common_axis.min(), common_axis.max()],
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "soc": torch_npu.npu.get_device_name(0),
        "device": args.device,
        "warmup_rounds": args.warm,
        "measured_rounds": args.repeat,
        "resident_scope": "FP32 voltage and geometry already resident; MOFF includes both-feed compact gridding, native FFT plan and transform, self-term, hand mask and correction; FX includes covariance, diagonal removal and exact projection; no H2D, D2H, file I/O or matched-FX diagnostics. Synchronized wall time, rotating grid order and alternating backend order.",
        "covariance_all_grids_exact": True,
        "exact_fx_all_common_pixels_exact": True,
        "cases": cases,
        "control_25deg": control,
    }
    with (args.out / "resident.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
